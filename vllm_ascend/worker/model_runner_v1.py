#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# Copyright 2025 The vLLM team.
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
# Adapted from vllm-project/vllm/vllm/worker/gpu_model_runner.py
#

import logging
import math
import sys
import time
from collections import defaultdict, deque
from collections.abc import Callable
from contextlib import contextmanager, nullcontext
from copy import copy, deepcopy
from dataclasses import dataclass, replace
from functools import partial
from multiprocessing import Manager
from typing import TYPE_CHECKING, Any, NamedTuple, TypeAlias

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from vllm._aiter_ops import rocm_aiter_ops
from vllm.compilation import breakable_cudagraph
from vllm.compilation.cuda_graph import CUDAGraphStat
from vllm.config import CompilationMode, CUDAGraphMode, VllmConfig, get_layers_from_vllm_config
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
)
from vllm.distributed.ec_transfer import get_ec_transfer, has_ec_transfer
from vllm.distributed.kv_transfer import get_kv_transfer_group, has_kv_transfer_group
from vllm.distributed.parallel_state import (
    get_dcp_group,
    get_dp_group,
    get_pp_group,
    get_tp_group,
    model_parallel_is_initialized,
)
from vllm.forward_context import BatchDescriptor, ForwardContext, get_forward_context
from vllm.logger import logger
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.model_executor.layers.mamba.abstract import MambaBase
from vllm.model_executor.model_loader import get_model
from vllm.model_executor.models.extract_hidden_states import CacheOnlyAttentionLayer
from vllm.model_executor.offloader.base import get_offloader, set_offloader
from vllm.sequence import IntermediateTensors
from vllm.triton_utils import HAS_TRITON
from vllm.utils.import_utils import LazyLoader
from vllm.utils.math_utils import cdiv, round_up
from vllm.utils.mem_utils import DeviceMemoryProfiler
from vllm.utils.torch_utils import PIN_MEMORY, get_dtype_size
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionMetadata,
    MultipleOf,
)
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadataBuilder
from vllm.v1.attention.backends.utils import CommonAttentionMetadata
from vllm.v1.attention.selector import get_attn_backend  # type: ignore
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    EncoderOnlyAttentionSpec,
    HiddenStateCacheSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    KVCacheSpec,
    MambaSpec,
    UniformTypeKVCacheSpecs,
)
from vllm.v1.outputs import (
    EMPTY_MODEL_RUNNER_OUTPUT,
    AsyncModelRunnerOutput,
    DraftTokenIds,
    ECConnectorOutput,
    LogprobsLists,
    LogprobsTensors,
    ModelRunnerOutput,
    RoutedExpertsLists,
    RoutedExpertsTensors,
    SamplerOutput,
    make_empty_encoder_model_runner_output,
)
from vllm.v1.sample.logits_processor import build_logitsprocs
from vllm.v1.sample.metadata import SamplingMetadata
from vllm.v1.sample.rejection_sampler import PLACEHOLDER_TOKEN_ID, RejectionSampler
from vllm.v1.spec_decode.metadata import SpecDecodeMetadata
from vllm.v1.spec_decode.ngram_proposer_gpu import copy_num_valid_draft_tokens
from vllm.v1.structured_output.utils import apply_grammar_bitmask
from vllm.v1.utils import record_function_or_nullcontext
from vllm.v1.worker import mamba_utils
from vllm.v1.worker.gpu_model_runner import AsyncGPUModelRunnerOutput, GPUModelRunner
from vllm.v1.worker.ubatch_utils import (
    UBatchSlices,
    maybe_create_ubatch_slices,
)
from vllm.v1.worker.utils import AttentionGroup, select_common_block_size

# yapf: enable
from vllm_ascend import envs
from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.speculative_mode import (
    ENGRAM_SPECULATIVE_MODES,
    SpeculativeMode,
    classify_speculative_mode,
)
from vllm_ascend.attention.attention_v1 import AscendAttentionBackend, AscendAttentionState
from vllm_ascend.attention.context_parallel.dsa_cp import AscendDSACPMetadataBuilder
from vllm_ascend.attention.context_parallel.sfa_cp import AscendSFADCPMetadataBuilder
from vllm_ascend.attention.dsa_v1 import AscendDSAMetadataBuilder
from vllm_ascend.attention.dsa_v41 import (
    DeepseekV41CacheLayer,
    DeepseekV41MetadataBuilder,
)
from vllm_ascend.attention.mla_v1 import AscendMLABackend
from vllm_ascend.attention.utils import (
    AscendCommonAttentionMetadata,
    get_sfa_qsfa_packed_head_dim,
    using_paged_attention,
)

# yapf conflicts with isort for this block
# yapf: disable
from vllm_ascend.compilation.acl_graph import (
    ACLGraphWrapper,
    set_draft_graph_params,
    set_graph_params,
    update_full_graph_params,
)
from vllm_ascend.compilation.breakable_aclgraph import BreakableACLGraphWrapper
from vllm_ascend.core.circular_buffer import is_circular_spec
from vllm_ascend.core.deepseek_v41 import (
    DeepseekV41IndexerFoldedSpec,
    is_v41_draft_swa_spec,
    is_v41_spec,
    plan_cache_slots,
    reshape_cache,
)
from vllm_ascend.core.private_circle_pool import (
    PrivateCircleConfig,
    build_private_circle_step_vectors,
    clear_private_circle_dirty,
    is_private_circle_kv_cache_spec,
    private_circle_step_vector_to_device,
)
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.distributed.dp_moe_policy import DPMoEPolicy, configure_dp_moe_policies
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise_cache_layout import (
    apply_layerwise_kv_cache_plan,
)
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.sparse_kv_offload_manager import (
    allocate_kv_cache_tensors_for_sparse_kv_offload,
    allocate_kv_offload_topk_profile_buffers,
    init_sparse_kv_offload_manager,
    reshape_kv_cache_tensors_for_sparse_kv_offload,
    update_sparse_kv_offload_metadata,
)
from vllm_ascend.eplb.adaptor.vllm_adaptor import VllmEplbAdaptor
from vllm_ascend.eplb.core.eplb_device_transfer_loader import D2DExpertWeightLoader
from vllm_ascend.eplb.core.eplb_worker import EplbProcess
from vllm_ascend.eplb.eplb_updator import EplbUpdator
from vllm_ascend.model_executor.offloader import create_offloader
from vllm_ascend.ops.fused_moe.force_eplb import build_force_eplb_topk
from vllm_ascend.ops.rotary_embedding import set_cos_and_sin, update_cos_sin
from vllm_ascend.ops.triton.spec_decode.ngram import triton_ngram_spec_decode
from vllm_ascend.ops.triton.spec_decode.utils import single_request_draft_results
from vllm_ascend.ops.triton.v41_step_metadata import STEP_TOKENS
from vllm_ascend.quantization.utils import enable_fa_quant
from vllm_ascend.sample.autofuse_sampling import gather_target_inputs, gather_target_inputs_aux
from vllm_ascend.sample.sampler import AscendSampler
from vllm_ascend.spec_decode import get_spec_decode_method
from vllm_ascend.spec_decode.dflash_proposer import AscendDflashProposer
from vllm_ascend.spec_decode.draft_proposer import AscendDraftModelProposer
from vllm_ascend.spec_decode.dspark_proposer import AscendDSparkProposer
from vllm_ascend.spec_decode.eagle_proposer import AscendEagleProposer
from vllm_ascend.spec_decode.extract_hidden_states_proposer import (
    AscendExtractHiddenStatesProposer,
)
from vllm_ascend.spec_decode.medusa_proposer import AscendMedusaProposer
from vllm_ascend.spec_decode.ngram_proposer import AscendNgramProposer
from vllm_ascend.spec_decode.ngram_proposer_npu import AscendNgramProposerNPU
from vllm_ascend.spec_decode.step3p5 import AscendStep3p5MTPProposer
from vllm_ascend.spec_decode.suffix_proposer import AscendSuffixDecodingProposer
from vllm_ascend.spec_decode.utils import (
    correct_optimistic_seq_lens_cpu,
    update_num_computed_tokens_for_batch_change,
)
from vllm_ascend.utils import (
    calc_split_factor,
    check_gdn_layer,
    embedding_tp_enable,
    enable_dsa_cp,
    enable_sfa,
    enable_sfa_dcp_replicated_indexer,
    enable_sp,
    get_c_env,
    global_stream,
    is_hidden_state_cache_spec,
    is_score_encoder_cache_manager,
    kv_cache_spec_uses_sparse_sfa_c8,
    lmhead_tp_enable,
    oproj_tp_enable,
    set_potential_max_tokens,
    should_skip_allreduce_across_dp_group,
    vllm_version_is,
    weak_ref_tensor,
    weak_ref_tensors,
)
from vllm_ascend.worker.dcp_utils import DCPAsyncSpecDecodeRebuildResult, DCPManager
from vllm_ascend.worker.device_metadata import (
    DeviceMetadataExecutor,
    DeviceMetadataTask,
    DeviceMetadataTaskProvider,
)
from vllm_ascend.worker.npu_input_batch import NPUInputBatch
from vllm_ascend.worker.utils import AscendKVBlockZeroer, disable_compilation

from vllm_ascend.ascend_forward_context import (  # isort: skip
    MoECommType,
    get_mc2_tokens_capacity,
    select_moe_comm_method,
    set_ascend_forward_context,
    set_mc2_mask,
    set_mc2_tokens_capacity,
)

from vllm.model_executor.models.interfaces import supports_multimodal_pruning

from vllm_ascend.sample.rejection_sampler import AscendRejectionSampler

if TYPE_CHECKING:
    import xgrammar as xgr  # type: ignore[import-untyped]
    from vllm.v1.core.sched.output import GrammarOutput, SchedulerOutput
else:
    xgr = LazyLoader("xgr", globals(), "xgrammar")


from vllm.model_executor.layers.attention import Attention, MLAAttention

from vllm_ascend.core.kv_cache_interface import (
    AscendMLAAttentionSpec,
    AscendSFAIndexerCacheSpec,
    AscendSlidingWindowMLASpec,
)

# if true, allow tensor initialization and casting with internal format (e.g., NZ)
torch.npu.config.allow_internal_format = True

AttnMetadataDict: TypeAlias = dict[str, AttentionMetadata]
# list when ubatching is enabled
PerLayerAttnMetadata: TypeAlias = list[AttnMetadataDict] | AttnMetadataDict

SEQ_LEN_WITH_MAX_PA_WORKSPACE = 6144
DP_METADATA_NUM_TOKENS = 0
DP_METADATA_CUDAGRAPH_MODE = 1
DP_METADATA_HAS_REAL_WORK = 2
DP_METADATA_FIELD_COUNT = 3


@dataclass
class GraphCaptureContext:
    stream: torch.npu.Stream


@contextmanager
def graph_capture(device: torch.device):
    """
    `graph_capture` is a context manager which should surround the code that
    is capturing the NPU graph. Its main purpose is to ensure that the
    some operations will be run after the graph is captured, before the graph
    is replayed. It returns a `GraphCaptureContext` object which contains the
    necessary data for the graph capture. Currently, it only contains the
    stream that the graph capture is running on. This stream is set to the
    current NPU stream when the context manager is entered and reset to the
    default stream when the context manager is exited. This is to ensure that
    the graph capture is running on a separate stream from the default stream,
    in order to explicitly distinguish the kernels to capture
    from other kernels possibly launched on background in the default stream.
    """
    graph_capture_context = GraphCaptureContext(torch.npu.Stream(device=device))
    stream = graph_capture_context.stream

    # we use nullcontext now
    maybe_ca_context = nullcontext()

    # ensure all initialization operations complete before attempting to
    # capture the graph on another stream
    curr_stream = torch.npu.current_stream()
    if curr_stream != stream:
        stream.wait_stream(curr_stream)

    with torch.npu.stream(stream), maybe_ca_context:
        yield graph_capture_context


def get_tp_context(drafter):
    return getattr(drafter, "tp_group_context", nullcontext())


class ExecuteModelState(NamedTuple):
    """Ephemeral cached state transferred between execute_model() and
    sample_tokens(), after execute_model() returns None."""

    scheduler_output: "SchedulerOutput"
    logits: torch.Tensor
    spec_decode_metadata: SpecDecodeMetadata | None
    spec_decode_common_attn_metadata: AscendCommonAttentionMetadata | None
    hidden_states: torch.Tensor
    sample_hidden_states: torch.Tensor
    aux_hidden_states: list[torch.Tensor] | None
    attn_metadata: "PerLayerAttnMetadata"
    positions: torch.Tensor
    ec_connector_output: "ECConnectorOutput | None"
    cudagraph_stats: CUDAGraphStat | None
    batch_desc: BatchDescriptor


class NPUModelRunner(GPUModelRunner):
    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        hf_model_type = getattr(
            getattr(vllm_config.model_config, "hf_config", None), "model_type", None
        )
        hf_text_model_type = getattr(
            getattr(vllm_config.model_config, "hf_text_config", None), "model_type", None
        )
        is_deepseek_v41 = (
            hf_model_type == "deepseek_v41"
            or hf_text_model_type == "deepseek_v41_text"
        )
        # The pool diverts V4.1 SWA layers only; DSV4 and other models must
        # not pay buffer inflation or eager-prefill side effects.
        self._private_circle_active = (
            envs.VLLM_ASCEND_ENABLE_PRIVATE_CIRCLE_POOL and is_deepseek_v41
        )
        # V4.1-target flag for C2 seq_lens correction scoping: move the
        # correction post-forward for async V4.1 decode. V4.1 kernels use the
        # corrected device seq_lens; its private-circle host planner consumes
        # the runner's CPU mirror for prefill rows. DSV3/V4 (dsa_v1 target)
        # keep the original pre-forward position.
        self._dsv41_target = is_deepseek_v41
        hf_text_config = getattr(vllm_config.model_config, "hf_text_config", None)
        private_circle_window_size = int(
            getattr(hf_text_config, "sliding_window", 0) or 0
        )

        # Must be set before super().__init__() because parent init may call
        # _allocate_kv_cache_tensors which accesses self.use_compress.
        model_config = getattr(vllm_config, "model_config", None)
        hf_config = getattr(model_config, "hf_config", None) if model_config else None
        self.use_compress = (
            hf_config is not None and hasattr(hf_config, "compress_ratios")
        )

        with _torch_cuda_wrapper():
            super().__init__(vllm_config, device)

        # Bounded replay rows are scheduled inside the token budget by the
        # scheduler patch, so every execution buffer stays at the budget size.
        self._private_circle_window_size = private_circle_window_size
        self._private_circle_prefill_workspace = False
        self._private_circle_has_bounded_replay = False

        self.device_metadata_executor: DeviceMetadataExecutor | None = None
        self.device_metadata_providers: dict[int, DeviceMetadataTaskProvider] | None = None
        self.pin_memory = PIN_MEMORY

        set_offloader(create_offloader(self.offload_config))

        # NOTE: For FULL mode we change +1 to +2 to reserve extra space for padding.
        # See _pad_query_start_loc_for_fia.
        self.query_start_loc = self._make_buffer(
            self.max_num_reqs + 2,  # type: ignore[has-type]
            dtype=torch.int32,
        )
        self.group_len = self._make_buffer(
            vllm_config.scheduler_config.max_num_batched_tokens , dtype=torch.int32
        )        
        self.group_key_idx = self._make_buffer(
           vllm_config.scheduler_config.max_num_batched_tokens , dtype=torch.int32
        )        
        self.group_key_cache_idx = self._make_buffer(
            vllm_config.scheduler_config.max_num_batched_tokens, dtype=torch.int32
        )

        # Now, query_start_loc is padded.
        # But gdn needs an unpadded one.
        # gdn_query_start_loc is an unpadded version of query_start_loc.
        # TODO delete it if fia's check is removed.
        self._has_gdn = check_gdn_layer(vllm_config)
        self._has_sinks = False
        if self._has_gdn:
            self.gdn_query_start_loc = self._make_buffer(
                self.max_num_reqs + 1,  # type: ignore[has-type]
                dtype=torch.int32,
            )

        self.max_num_tokens = self.scheduler_config.max_num_batched_tokens
        self.max_num_reqs = self.scheduler_config.max_num_seqs
        # Scheduler-level bounded replay is already included in
        # max_num_batched_tokens. Only graph padding can require more rows.
        self._private_circle_execution_token_capacity = max(
            self.max_num_tokens,
            self.compilation_config.max_cudagraph_capture_size or 0,
        )
        self.dp_size = vllm_config.parallel_config.data_parallel_size
        self.dp_rank = vllm_config.parallel_config.data_parallel_rank

        self.sampler = AscendSampler()
        self.attn_state: AscendAttentionState | None = None

        # Ascend-specific configurations
        self.ascend_config = get_ascend_config()
        self.engram_enabled = self.ascend_config.enable_engram
        self.engram_lookback_depth = 0
        self.engram_lookback_token_ids = None
        self.engram_lookback_dead_mask = None
        self.engram_current_dead_mask = None
        self.engram_history_token_ids = None
        self.engram_history_dead_mask = None
        self._engram_history_end_positions = None
        self._engram_history_end_positions_gpu = None
        self._engram_history_offsets_gpu = None
        self._engram_chunk_starts = None
        self._engram_num_reqs = 0
        self._engram_num_tokens = 0
        self._engram_history_advance_pending = False
        self._engram_history_commit_event = None
        self._engram_history_commit_pending = False
        if self.engram_enabled:
            from vllm_ascend.device.device_config import is_950

            if self.enable_prompt_embeds:
                logger.error(
                    "FOR-ENGRAM runner initialization failed: prompt embeddings "
                    "do not provide authoritative token IDs"
                )
                raise NotImplementedError(
                    "Synchronous Engram does not support --enable-prompt-embeds"
                )
            speculative_mode = classify_speculative_mode(self.speculative_config)
            if (
                self.speculative_config is not None
                and speculative_mode not in ENGRAM_SPECULATIVE_MODES
            ):
                raise NotImplementedError(
                    "Synchronous Engram currently supports only MTP and DSpark speculative decoding"
                )
            if self.use_async_scheduling and self.speculative_config is not None:
                if speculative_mode is not SpeculativeMode.DSPARK:
                    raise NotImplementedError(
                        "Engram async scheduling currently supports only DSpark "
                        "speculative decoding"
                    )
                if vllm_config.parallel_config.pipeline_parallel_size > 1:
                    raise NotImplementedError(
                        "Engram async DSpark does not support pipeline parallelism; "
                        "accepted-prefix history must be committed on every PP rank"
                    )
            if not is_950():
                raise NotImplementedError("ElasticBuffer Engram offload requires Ascend 950")
            self.engram_lookback_depth = int(hf_config.engram_max_ngram_size) - 1
            if self.engram_lookback_depth < 1:
                raise ValueError("Engram max_ngram_size must be at least 2")
            self.engram_lookback_token_ids = self._make_buffer(
                self.max_num_reqs,
                self.engram_lookback_depth,
                dtype=torch.int64,
            )
            self.engram_lookback_dead_mask = self._make_buffer(
                self.max_num_reqs,
                self.engram_lookback_depth,
                dtype=torch.bool,
            )
            self.engram_current_dead_mask = self._make_buffer(
                self._private_circle_execution_token_capacity,
                dtype=torch.bool,
            )
            self.engram_history_token_ids = self._make_buffer(
                self.max_num_reqs,
                self.engram_lookback_depth,
                dtype=torch.int64,
            )
            self.engram_history_dead_mask = self._make_buffer(
                self.max_num_reqs,
                self.engram_lookback_depth,
                dtype=torch.bool,
            )
            self.engram_history_token_ids.gpu.fill_(-1)
            self.engram_history_dead_mask.gpu.fill_(True)
            self._engram_history_end_positions = np.full(
                self.max_num_reqs, -1, dtype=np.int64
            )
            self._engram_history_end_positions_gpu = torch.full(
                (self.max_num_reqs,),
                -1,
                dtype=torch.int64,
                device=self.device,
            )
            self._engram_history_offsets_gpu = torch.arange(
                self.engram_lookback_depth,
                dtype=torch.int64,
                device=self.device,
            )
            self._engram_chunk_starts = np.empty(
                self.max_num_reqs, dtype=np.int64
            )
            logger.debug(
                "FOR-ENGRAM runner initialized: lookback_depth=%d "
                "max_requests=%d max_tokens=%d engram_tp_size=%d",
                self.engram_lookback_depth,
                self.max_num_reqs,
                self.engram_current_dead_mask.gpu.shape[0],
                self.ascend_config.engram_tp_size,
            )
        self.use_score_encoder_cache = is_score_encoder_cache_manager(self.vllm_config)

        # Dump / PrecisionDebugger configuration now comes from AscendConfig
        dump_cfg = self.ascend_config.dump_config_path
        self.debugger = None
        if dump_cfg is not None:
            self._debugger_started = False
            if self.compilation_config.cudagraph_mode == CUDAGraphMode.NONE:
                from msprobe.pytorch import PrecisionDebugger

                self.debugger = PrecisionDebugger(dump_cfg)
            else:
                try:
                    from msprobe.pytorch import AclGraphDumper
                except Exception as exc:
                    raise RuntimeError(
                        "Failed to import AclGraphDumper from msprobe. "
                        "Please install/rebuild msprobe with aclgraph_dump enabled."
                    ) from exc

                self.debugger = AclGraphDumper(dump_cfg)
        # use_hybrid_blocks: if hybrid blocks is used.
        self.use_hybrid_blocks: bool = False
        self.need_accepted_tokens: bool = False

        self.is_multimodal_model = self.model_config.is_multimodal_model
        self.block_size = vllm_config.cache_config.block_size
        # Set up Attention
        self.use_sparse = enable_sfa(vllm_config)
        # dsa c8
        self.enable_sparse_sfa_c8 = self.ascend_config.enable_sparse_sfa_c8
        self.enable_sparse_li_c8 = self.ascend_config.enable_sparse_li_c8
        if self.enable_sparse_sfa_c8 or self.enable_sparse_li_c8:
            if get_current_hardware_profile().supports(HardwareCapability.FP8_ATTENTION):
                self.c8_k_cache_dtype = torch.float8_e4m3fn
                self.c8_k_scale_cache_dtype = torch.float32
            else:
                self.c8_k_cache_dtype = torch.int8
                self.c8_k_scale_cache_dtype = torch.float16

        self.attn_backend = get_attn_backend(
            0,
            self.dtype,
            None,
            use_mla=self.model_config.use_mla,
            use_sparse=self.use_sparse,
            use_mm_prefix=self.model_config is not None
            and self.model_config.is_mm_prefix_lm,
        )

        # reinit valid_sampled_token_count_cpu with torch.int64 dtype
        if self.use_async_scheduling and self.num_spec_tokens:
            self.valid_sampled_token_count_cpu = torch.empty(
                self.max_num_reqs,
                dtype=torch.int64,
                device="cpu",
                pin_memory=self.pin_memory,
            )

        try:
            self.dcp_size = get_dcp_group().world_size
            self.dcp_rank = get_dcp_group().rank_in_group
        except Exception:
            self.dcp_size = 1
            self.dcp_rank = 0
        max_buffer_num_tokens = self.max_num_tokens
        if self.dcp_size > 1:
            self.dcp_manager = DCPManager(
                self.dcp_size,
                self.dcp_rank,
                max_buffer_num_tokens,
                self.max_num_reqs,
                self.device,
                self.vllm_config,
                self.use_async_scheduling,
                self.pin_memory,
                self.use_sparse,
            )
        self.sfa_dcp_replicated_indexer_size = 1
        if enable_sfa_dcp_replicated_indexer():
            self.sfa_dcp_replicated_indexer_size = self.dcp_size

        # Create a CPU numpy buffer for positions computation when
        # self.positions is a plain tensor (non-CpuGpuBuffer case).
        self._positions_cpu_buf = torch.zeros(
            max_buffer_num_tokens, dtype=torch.int64,
            pin_memory=self.pin_memory,
        )
        self._positions_np_buf = self._positions_cpu_buf.numpy()
        # For deepseek-v4 use only
        self._dsa_positions_cpu_buf = torch.zeros(
            max_buffer_num_tokens, dtype=torch.int64,
            pin_memory=self.pin_memory,
        )
        self._dsa_positions_np_buf = self._dsa_positions_cpu_buf.numpy()

        self.use_eagle = (
            vllm_config.speculative_config.use_eagle()
            if vllm_config.speculative_config
            else None
        )
        # When True, run update_full_graph_params before self.model (ENPU / graph capture order).
        # Internal / non-public toggle: read C getenv ``ENPU_ENABLE`` from enpu code (not in envs.py).
        _enpu = get_c_env("ENPU_ENABLE")
        self.enable_enpu = _enpu is not None and _enpu.lower() == "true"

        self._set_up_drafter()

        # Backends that consume CPU seq_lens (AscendAttentionBackend,
        # AscendMLABackend, and DSV4 compressed attention metadata) need
        # ``optimistic_seq_lens_cpu`` to match the corrected GPU seq_lens
        # in async spec decode mode; others (SFA, GDN, etc.) do not.
        self._needs_seq_lens_cpu_sync = self.use_compress or issubclass(
            self.attn_backend, (AscendAttentionBackend, AscendMLABackend)
        )

        # kv role
        self.is_kv_producer = False
        self.is_kv_consumer = False
        if vllm_config.kv_transfer_config is not None:
            self.is_kv_producer = vllm_config.kv_transfer_config.is_kv_producer
            self.is_kv_consumer = vllm_config.kv_transfer_config.is_kv_consumer

        # An async PD Prefill producer may keep connector metadata alive until
        # sample_tokens(), matching the lifecycle already used by speculative
        # Decode.
        self._defer_kv_connector_finalize = False
        self._dp_moe_policies: tuple[DPMoEPolicy, DPMoEPolicy] | None = None

        set_cos_and_sin(vllm_config, self.max_num_reqs, self.uniform_decode_query_len, self.dtype, self.device)
        set_mc2_tokens_capacity(vllm_config, self.max_num_reqs, self.uniform_decode_query_len)
        set_mc2_mask(vllm_config, self.device)
        # Compute potential_max_tokens once here; it is reused by the skip-allreduce
        # decision and the o_proj static-exchange buffer sizing (see get_potential_max_tokens).
        set_potential_max_tokens(vllm_config)
        self.decode_threshold = 1 + (self.speculative_config.num_speculative_tokens if self.speculative_config else 0)

        self.use_aclgraph = self._use_aclgraph()

        eplb_config = self.ascend_config.eplb_config
        self.dynamic_eplb = eplb_config.dynamic_eplb
        self.eplb_enable = self.dynamic_eplb or (eplb_config.expert_map_path is not None)
        if self.dynamic_eplb:
            self.is_eplb_warmuped = False
            self.policy_type = eplb_config.eplb_policy_type
            self.eplb_loader = D2DExpertWeightLoader()
            self.manager = Manager()
            self.shared_dict = self.manager.dict({"expert_map": None, "moe_load": None, "expert_maps": None})
            self.eplb_process = EplbProcess(
                shared_dict=self.shared_dict,
                policy_type=self.policy_type,
                enable_d2d=True,
                tp_size=self.parallel_config.tensor_parallel_size,
            )
            self.process = self.eplb_process._launch_process()
            self.eplb_updator = EplbUpdator(eplb_config, self.eplb_loader, self.eplb_process, self.process)
            # In pd colocation scenarios, we find that prefill/decode requests result in different
            # expert workloads. To reduce expert imbalance more effectively, we can coolect eplb
            # heat exclusively on a single stage rather than both prefill/decode.
            self.eplb_heat_collection_stage = eplb_config.eplb_heat_collection_stage
            # Currently, we set the maximum of tokens in decode stage as the threshold to distinguish
            # prefill with decode.
            self.eplb_pd_thresholds = self.max_num_reqs * self.uniform_decode_query_len
            self.eplb_heat_collection_status = True

        # Input Batch
        # NOTE(Chen): Ideally, we should initialize the input batch inside
        # `initialize_kv_cache` based on the kv cache config. However, as in
        # https://github.com/vllm-project/vllm/pull/18298, due to some unknown
        # reasons, we have to initialize the input batch before `load_model`,
        # quantization + weight offloading will fail otherwise. As a temporary
        # solution, we initialize the input batch here, and re-initialize it
        # in `initialize_kv_cache` if the block_sizes here is different from
        # the block_sizes in the kv cache config.
        self.input_batch = NPUInputBatch(
            max_num_reqs=self.max_num_reqs,
            max_model_len=max(self.model_config.max_model_len, self.max_encoder_len),
            max_num_batched_tokens=self.max_num_tokens,
            device=self.device,
            pin_memory=self.pin_memory,
            vocab_size=self.model_config.get_vocab_size(),
            block_sizes=[self.block_size],
            kernel_block_sizes=[[self.cache_config.block_size]],
            is_spec_decode=bool(self.vllm_config.speculative_config),
            logitsprocs=build_logitsprocs(
                self.vllm_config,
                self.device,
                self.pin_memory,
                self.is_pooling_model,
                self.vllm_config.model_config.logits_processors,
            ),
            logitsprocs_need_output_token_ids=bool(
                self.vllm_config.model_config.logits_processors
            ),
            is_pooling_model=self.is_pooling_model,
            num_speculative_tokens=(
                self.vllm_config.speculative_config.num_speculative_tokens if self.vllm_config.speculative_config else 0
            ),
            cp_kv_cache_interleave_size=self.parallel_config.cp_kv_cache_interleave_size,
            reasoning_config = getattr(self.vllm_config, "reasoning_config", None),
        )
        self.num_draft_tokens = self._make_buffer(self.max_num_reqs, dtype=torch.int32)
        # here we use int32
        self.sampled_token_ids_pinned_cpu = torch.empty(
            (self.max_num_reqs, 1),
            dtype=torch.int32,
            device="cpu",
            pin_memory=self.pin_memory,
        )
        # for cleancode , actually the three attrs is defined in gpu_model_runner
        self.execute_model_state: ExecuteModelState | None = None
        # None in the first PP rank. The rest are set after load_model.
        self.intermediate_tensors: IntermediateTensors | None = None
        self.reorder_batch_threshold: int | None = None
        self.long_seq_metadata = None
        self.query_lens: torch.Tensor | None = None
        self.sampling_done_event: torch.npu.Event | None = None
        self.valid_sampled_token_count_gpu: torch.Tensor | None = None
        # CPU-dependent V4.1 proposers finish their length correction before
        # sampling. Device-count DSpark does not publish an exact CPU mirror.
        self._pending_dsv41_seq_lens_correction = False

        self.update_stream: torch.npu.Stream | None = None

        # self.cudagraph_batch_sizes sorts in ascending order.
        if (
            self.compilation_config.cudagraph_capture_sizes
            and self.compilation_config.cudagraph_mode != CUDAGraphMode.NONE
        ):
            self.cudagraph_batch_sizes = sorted(self.compilation_config.cudagraph_capture_sizes)
        else:
            self.cudagraph_batch_sizes = []
        self.mamba_state_idx: dict[str, int] = {}
        self._mamba_bufs: Any | None = None
        self._mamba_copy_bufs: Any | None = None
        # Score encoder cache state.
        self.tmp_encoder_cache: dict[str, torch.Tensor] = {}
        self.cpu_encoder_cache: dict[str, torch.Tensor] = {}
        self.cached: dict[str, set[str]] = {}
        self._pending_encoder_cache_copies: deque[
            tuple[torch.Tensor, torch.npu.Event]
        ] = deque()
        # Keep the pinned CPU sources for speculative-decode metadata alive
        # until their asynchronous H2D copies have completed.  Creating the
        # sources as temporaries in ``_calc_spec_decode_metadata`` lets the
        # pinned allocator reuse their storage while DMA is still reading it.
        self._pending_spec_decode_metadata_copies: deque[
            tuple[tuple[torch.Tensor, ...], torch.npu.Event]
        ] = deque()
        # Steady single-request decode has T=K+1. Its index tensors depend
        # only on K, not on the request or the accepted-token count.
        self._single_req_spec_metadata: dict[int, tuple[torch.Tensor, ...]] = {}
        # With one request these indices are constants for every step,
        # including prefill. Keep separate read-only tensors: Engram and dummy
        # runs can overwrite the normal req_indices/query_pos buffers.
        self._single_req_input_indices: tuple[torch.Tensor, torch.Tensor] | None = None
        self._low_latency_tp_host_opt = (
            self._dsv41_target
            and self.ascend_config.low_latency_tp
            and self.max_num_reqs == 1
            and not self.engram_enabled
            and self.dp_size == 1
            and self.parallel_config.pipeline_parallel_size == 1
            and self.dcp_size == 1
            and self.parallel_config.prefill_context_parallel_size == 1
        )
        self._valid_sampled_token_count_cpu_ready = False
        self._v41_step_metadata_enabled = (
            self._low_latency_tp_host_opt and envs.VLLM_ASCEND_FUSE_V41_STEP_METADATA
        )
        self._v41_step_metadata = None
        self._v41_fused_input_ready = False
        if self._low_latency_tp_host_opt:
            self._single_req_input_indices = (
                torch.zeros_like(self.req_indices.gpu),
                torch.arange(self.query_pos.gpu.numel(), dtype=torch.int64, device=self.device),
            )
        # Same retention for pinned host sources handed to non_blocking H2D
        # copies outside the spec-decode metadata path (private-circle
        # bounded-replay start offsets).
        self._pending_pinned_h2d_copies: deque[
            tuple[torch.Tensor, torch.npu.Event]
        ] = deque()

        self.sparse_kv_offload_config = self.ascend_config.sparse_kv_offload_config
        self.sparse_kv_offload_enabled = self.sparse_kv_offload_config.enabled
        self.sparse_kv_offload_manager = None
        self.tp_rank = get_tensor_model_parallel_rank() if model_parallel_is_initialized() else 0

        # Per-request metadata consumed by the Sparse KV offload resident LRU.
        self._offload_req_ids_tensor = None
        self._offload_token_to_req = None
        if self.sparse_kv_offload_enabled:
            self._offload_req_ids_tensor = self._make_buffer(self.max_num_reqs, dtype=torch.int64)
            self._offload_token_to_req = self._make_buffer(self.max_num_tokens, dtype=torch.int32)

    @property
    def use_dcp(self) -> bool:
        return self.dcp_size > 1

    def _init_device_properties(self) -> None:
        self.num_sms = None

    def _sync_device(self) -> None:
        torch.npu.synchronize()

    def reset_encoder_cache(self) -> None:
        """Clear device and score-based encoder cache state."""
        if (
            self.tmp_encoder_cache
            or self.cpu_encoder_cache
            or self._pending_encoder_cache_copies
        ):
            self._sync_device()

        super().reset_encoder_cache()
        self.tmp_encoder_cache.clear()
        self.cpu_encoder_cache.clear()
        self.cached.clear()
        self._pending_encoder_cache_copies.clear()

    def _set_up_drafter(self):
        # Set up speculative decoding.
        self.drafter: (
            AscendNgramProposer
            | AscendNgramProposerNPU
            | AscendEagleProposer
            | AscendStep3p5MTPProposer
            | AscendDraftModelProposer
            | AscendDflashProposer
            | AscendDSparkProposer
            | AscendSuffixDecodingProposer
            | AscendMedusaProposer
            | AscendExtractHiddenStatesProposer
            | None
        ) = None
        self.actual_seq_lengths_q: list[int] = []
        self.decode_token_per_req = 1
        if self.speculative_config:
            speculative_mode = classify_speculative_mode(self.speculative_config)
            spec_token_num = self.speculative_config.num_speculative_tokens
            assert spec_token_num > 0
            self.decode_token_per_req = 1 + spec_token_num
            if get_pp_group().is_last_rank:
                self.drafter = self._get_drafter()
                if self.speculative_config.method == "eagle3":
                    assert isinstance(self.drafter, AscendEagleProposer)
                    self.use_aux_hidden_state_outputs = self.drafter.eagle3_use_aux_hidden_state
                elif self.speculative_config.method == "extract_hidden_states":
                    assert isinstance(self.drafter, AscendExtractHiddenStatesProposer)
                    self.use_aux_hidden_state_outputs = True
                elif speculative_mode is SpeculativeMode.DSPARK:
                    assert isinstance(self.drafter, AscendDSparkProposer)
                    self.use_aux_hidden_state_outputs = True
                    logger.info_once(
                        "DSpark proposer initialized: proposer=%s, speculative_tokens=%d, "
                        "dynamic=%s, engram=%s",
                        type(self.drafter).__name__,
                        spec_token_num,
                        self.drafter.dynamic_spec is not None,
                        self.engram_enabled,
                    )
                elif speculative_mode is SpeculativeMode.MTP:
                    assert isinstance(
                        self.drafter,
                        (AscendEagleProposer, AscendStep3p5MTPProposer),
                    )
                    logger.info_once(
                        "MTP proposer initialized: proposer=%s, speculative_tokens=%d, engram=%s",
                        type(self.drafter).__name__,
                        spec_token_num,
                        self.engram_enabled,
                    )
                self.rejection_sampler = AscendRejectionSampler(
                    self.sampler, self.speculative_config, self.device
                )
        self.discard_request_indices = self._make_buffer(self.max_num_reqs, dtype=torch.int64)
        self.num_discarded_requests = 0

    def _get_drafter(self):
        return get_spec_decode_method(self.speculative_config.method, self.vllm_config, self.device, self)

    def _eagle3_uses_aux_hidden_state(self) -> bool:
        if self.speculative_config is None or self.speculative_config.method != "eagle3":
            return False

        draft_model_config = self.speculative_config.draft_model_config
        if draft_model_config is None:
            return True

        eagle_config = getattr(draft_model_config.hf_config, "eagle_config", None)
        if eagle_config is None:
            return True
        return eagle_config.get("use_aux_hidden_state", True)

    def _get_eagle3_aux_layers_from_config(self) -> tuple[int, ...] | None:
        layer_ids = super()._get_eagle3_aux_layers_from_config()
        if layer_ids:
            return layer_ids
        if self.speculative_config.use_dspark():
            hf_config = self.speculative_config.draft_model_config.hf_config
            hf_config = getattr(hf_config, "text_config", hf_config)
            # deepseek v4 dspark
            dspark_layer_ids = getattr(hf_config, "dspark_target_layer_ids", None)
            if dspark_layer_ids:
                return tuple(i + 1 for i in dspark_layer_ids)
            # gqa backend dspark
            dspark_layer_ids = getattr(hf_config, "target_layer_ids", None)
            if dspark_layer_ids:
                return tuple(i + 1 for i in dspark_layer_ids)
        return None

    def _draft_uses_qwen3_gqa_dspark(self) -> bool:
        """Return whether the draft expects Kimi's materialized residual."""
        if self.speculative_config is None or not self.speculative_config.use_dspark():
            return False
        draft_model_config = self.speculative_config.draft_model_config
        if draft_model_config is None:
            return False
        hf_config = draft_model_config.hf_config
        architectures = getattr(hf_config, "architectures", ()) or ()
        return getattr(hf_config, "model_type", None) == "qwen3" and "Qwen3DSparkModel" in architectures

    def _use_aclgraph(self) -> bool:
        return (
            self.compilation_config.cudagraph_mode != CUDAGraphMode.NONE
            and (
                self.compilation_config.mode == CompilationMode.VLLM_COMPILE
                or breakable_cudagraph.is_breakable_cudagraph_enabled()
            )
            and not self.model_config.enforce_eager
        )

    def get_dp_moe_policy(
        self, is_draft_model: bool = False, *, use_runtime_dp_policy: bool = True
    ) -> DPMoEPolicy | None:
        """Offline profiling/warmup can exclude D bounds; capture and live dummy use them."""
        if self._dp_moe_policies is None:
            return None
        policy = self._dp_moe_policies[int(is_draft_model)]
        return None if not use_runtime_dp_policy and policy.runtime_only else policy

    def _sync_metadata_across_dp(
        self,
        num_tokens: int,
        is_draft_model: bool = False,
        cudagraph_mode: CUDAGraphMode = CUDAGraphMode.NONE,
        allow_dp_padding: bool = False,
        is_dummy_run: bool = False,
        use_runtime_dp_policy: bool = True,
    ) -> tuple[int, torch.Tensor | None, CUDAGraphMode]:
        # Eager mode alone does not permit skipping: token-dependent algorithms
        # can differ between active and dummy ranks. A fixed communication
        # policy makes metadata coordination unnecessary. Uniform fixed-shape
        # policies additionally pad every rank to the same graph size so MC2
        # can consume its active-token mask.
        # All other paths retain their existing token/graph/active-rank reduction.
        if self.dp_size == 1:
            return num_tokens, None, cudagraph_mode

        policy = self.get_dp_moe_policy(is_draft_model, use_runtime_dp_policy=use_runtime_dp_policy)
        if policy is not None:
            policy.check_num_tokens(num_tokens)
            if policy.uniform_padded_tokens is not None:
                padded_tokens = policy.uniform_padded_tokens
                num_tokens_after_padding = torch.full(
                    (self.dp_size,), padded_tokens, device="cpu", dtype=torch.int32
                )
                return padded_tokens, num_tokens_after_padding, cudagraph_mode
        if should_skip_allreduce_across_dp_group(
            self.vllm_config, is_draft_model, dp_moe_policy=policy
        ):
            num_tokens_after_padding = torch.tensor([num_tokens] * self.dp_size, device="cpu", dtype=torch.int32)
            return num_tokens, num_tokens_after_padding, cudagraph_mode

        packed_tensor = torch.zeros(DP_METADATA_FIELD_COUNT, self.dp_size, device="cpu", dtype=torch.int32)
        packed_tensor[DP_METADATA_NUM_TOKENS][self.dp_rank] = num_tokens
        packed_tensor[DP_METADATA_CUDAGRAPH_MODE][self.dp_rank] = cudagraph_mode.value
        packed_tensor[DP_METADATA_HAS_REAL_WORK][self.dp_rank] = not is_dummy_run
        packed_tensor = dist._functional_collectives.all_reduce(
            packed_tensor, reduceOp="sum", group=get_dp_group().cpu_group)

        # Unpack the results
        num_tokens_across_dp = packed_tensor[DP_METADATA_NUM_TOKENS, :]
        active_dp_mask = packed_tensor[DP_METADATA_HAS_REAL_WORK, :].bool()
        if not active_dp_mask.any():
            active_dp_mask = torch.ones_like(active_dp_mask)

        max_tokens_across_dp = int(num_tokens_across_dp[active_dp_mask].max().item())
        synced_cudagraph_mode = CUDAGraphMode(_post_process_cudagraph_mode(packed_tensor, active_dp_mask))

        # Dummy ranks enter the same collective shape and graph chosen by ranks
        # with real work without inflating the real ranks' batch size.
        num_tokens_across_dp[~active_dp_mask] = max_tokens_across_dp
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "DP metadata synchronized: rank=%d role=%s local_tokens=%d "
                "active_mask=%s synced_tokens=%s aclgraph_mode=%s",
                self.dp_rank,
                "dummy" if is_dummy_run else "active",
                num_tokens,
                active_dp_mask.tolist(),
                num_tokens_across_dp.tolist(),
                synced_cudagraph_mode.name,
            )

        # Create a tensor for num_tokens_after_padding
        if allow_dp_padding or is_draft_model:
            num_tokens_after_padding = torch.tensor(
                [max_tokens_across_dp] * self.dp_size, device="cpu", dtype=torch.int32
            )
        else:
            num_tokens_after_padding = num_tokens_across_dp.cpu()

        return max_tokens_across_dp, num_tokens_after_padding, synced_cudagraph_mode

    def get_model(self) -> nn.Module:
        # get raw model out of the aclgraph wrapper.
        if isinstance(self.model, (ACLGraphWrapper, BreakableACLGraphWrapper)):
            return self.model.unwrap()
        return self.model

    def get_step_private_circle_plan(self) -> dict[str, Any] | None:
        """V4.1 private-circle plan of the current step (None if none)."""
        return getattr(self, "_step_private_circle_plan", None)

    def _is_pd_prefill_worker(self) -> bool:
        return self.is_kv_producer and not self.is_kv_consumer

    def _should_defer_kv_connector_finalize(self) -> bool:
        """Return whether this step finalizes the KV connector later."""
        if not has_kv_transfer_group():
            return False

        pp = get_pp_group()
        if not (pp.is_last_rank or self.broadcast_pp_output):
            return False

        return self.speculative_config is not None or (
            self.use_async_scheduling and self._is_pd_prefill_worker()
        )

    def _finalize_deferred_kv_connector(self) -> None:
        """Finalize connector metadata deferred by execute_model()."""
        if not self._defer_kv_connector_finalize:
            return

        try:
            self.finalize_kv_connector()
        finally:
            self._defer_kv_connector_finalize = False

    @contextmanager
    def _kv_connector_context_with_error_cleanup(
        self,
        scheduler_output: "SchedulerOutput",
        defer_finalize: bool,
    ):
        """Clear deferred connector metadata when forward fails."""
        try:
            with self.maybe_get_kv_connector_output(
                scheduler_output,
                defer_finalize=defer_finalize,
            ) as kv_connector_output:
                yield kv_connector_output
        except BaseException:
            self._finalize_deferred_kv_connector()
            raise

    def _apply_pp_sampled_tokens_from_scheduler_output(
        self,
        scheduler_output: "SchedulerOutput",
    ) -> None:
        pp = get_pp_group()
        if (
            not self.use_async_scheduling
            or pp.is_last_rank
            or self._is_pd_prefill_worker()
        ):
            return

        self.input_batch.prev_sampled_token_ids = None
        self.input_batch.prev_req_id_to_index = {}

        req_data = scheduler_output.scheduled_cached_reqs
        new_token_ids = req_data.new_token_ids
        if not new_token_ids:
            return

        num_prev_reqs = self.input_batch.num_reqs
        if num_prev_reqs == 0:
            return

        discard_req_indices = np.nonzero(
            self.discard_request_mask.np[:num_prev_reqs]
        )[0]
        discarded = set(discard_req_indices)
        prev_req_indices = {
            req_id: req_index
            for req_index, req_id in enumerate(
                self.input_batch.req_ids[:num_prev_reqs]
            )
            if req_index not in discarded
        }
        prev_req_id_to_index: dict[str, int] = {}
        prev_sampled_token_ids = [PLACEHOLDER_TOKEN_ID] * num_prev_reqs

        for req_index, req_id in enumerate(req_data.req_ids):
            if req_index >= len(new_token_ids):
                break
            token_ids = new_token_ids[req_index]
            if not token_ids or req_data.num_output_tokens[req_index] <= 0:
                continue
            prev_req_index = prev_req_indices.get(req_id)
            if prev_req_index is None:
                continue
            prev_req_id_to_index[req_id] = prev_req_index
            prev_sampled_token_ids[prev_req_index] = token_ids[-1]
            if (req_state := self.requests.get(req_id)) is not None:
                req_state.output_token_ids.append(PLACEHOLDER_TOKEN_ID)
            pos = self.input_batch.num_tokens_no_spec[prev_req_index]
            self.input_batch.is_token_ids[prev_req_index, pos] = True
            self.input_batch.num_tokens_no_spec[prev_req_index] = pos + 1

        if not prev_req_id_to_index:
            return

        self.input_batch.prev_req_id_to_index = prev_req_id_to_index
        self.input_batch.prev_sampled_token_ids = torch.tensor(
            prev_sampled_token_ids,
            dtype=torch.int32,
            device=self.device,
        ).unsqueeze(1)

    def _uses_device_accepted_counts(self) -> bool:
        # Exact execution lengths stay on device. EngineCore obtains real
        # accepted tokens through AsyncGPUModelRunnerOutput, independently of
        # the worker's scheduler-provided (optimistic) CPU input counters.
        # CPU-dependent backends retain the upstream correction protocol.
        return (
            self.use_async_spec_decode
            and self._dsv41_target
            and self._private_circle_active
            and self.speculative_config.method == "dspark"
            and not self.speculative_config.disable_padded_drafter_batch
            and self.parallel_config.pipeline_parallel_size == 1
            and self.parallel_config.prefill_context_parallel_size == 1
            and self.dcp_size == 1
            and not self.kv_cache_config.has_mamba_layers
            and isinstance(self.drafter, AscendDSparkProposer)
            and not self.drafter.supports_mm_inputs
            and self.drafter.sliding_window is None
            and bool(self.drafter.draft_attn_groups)
            and all(
                isinstance(group.get_metadata_builder(), DeepseekV41MetadataBuilder)
                for group in self.drafter.draft_attn_groups
            )
        )

    def _update_states(self, scheduler_output: "SchedulerOutput") -> Callable | None:
        device_counts = self._uses_device_accepted_counts()
        # Temporary rewind guard for KV-load-failure recompute.
        # This can be removed after the upstream fix is merged.
        req_data = scheduler_output.scheduled_cached_reqs

        if self.use_async_scheduling and not device_counts:
            for i, req_id in enumerate(req_data.req_ids):
                req_state = self.requests.get(req_id)
                if req_state is None:
                    continue

                num_computed_tokens = req_data.num_computed_tokens[i]
                if num_computed_tokens < req_state.num_computed_tokens:
                    req_state.prev_num_draft_len = 0

        self._apply_pp_sampled_tokens_from_scheduler_output(scheduler_output)
        callback = super()._update_states(scheduler_output)
        if device_counts:
            # The parent still prepares previous-row/draft-count mappings and
            # installs the current scheduler's CPU counters. Device input
            # correction consumes those mappings. Do not run its host mirror
            # callback or compare an optimistic CPU prefix as a rewind: true
            # preemption is handled by the parent's remove/re-add protocol.
            # Private-circle KV load failures are terminal, not local rewinds.
            callback = None
        self._track_tmp_encoder_cache_refs(scheduler_output)

        private_metadata = getattr(scheduler_output, "private_circle_metadata", None)
        if not self._private_circle_active:
            private_metadata = None
        if private_metadata is not None:
            if not hasattr(self, "_private_circle_metadata_by_req"):
                self._private_circle_metadata_by_req: dict[str, dict[str, Any]] = {}
            self._private_circle_metadata_by_req.update(private_metadata)
            for req_id in getattr(scheduler_output, "finished_req_ids", ()):
                self._private_circle_metadata_by_req.pop(req_id, None)

            num_reqs = self.input_batch.num_reqs
            # Every live input-batch row is scheduled every step. A row that
            # was not scheduled is a leftover (e.g. a request the scheduler
            # dropped without a finished event) whose stale metadata would
            # otherwise feed the ring table silently.
            scheduled_ids = set(scheduler_output.num_scheduled_tokens.keys())
            unscheduled_rows = [
                req_id
                for req_id in self.input_batch.req_ids[:num_reqs]
                if req_id not in scheduled_ids
            ]
            if unscheduled_rows:
                logger.warning(
                    "PRIVATE_CIRCLE_POOL unscheduled_batch_rows count=%d "
                    "request_ids=%s",
                    len(unscheduled_rows),
                    unscheduled_rows[:8],
                )
            allocations = np.full(num_reqs, -1, dtype=np.int64)
            blocks_per_allocation = 0
            num_allocations = 0
            private_num_blocks = 0
            ring_window_size = 0
            ring_in_flight_tokens = 0
            dirty_allocations: list[int] = []
            for row, req_id in enumerate(self.input_batch.req_ids):
                metadata = self._private_circle_metadata_by_req.get(req_id)
                if metadata is None:
                    continue
                allocations[row] = metadata["allocation_handle"]
                ring_window_size = int(metadata["window_size"])
                ring_in_flight_tokens = int(metadata.get("in_flight_tokens", 1))
                if metadata.get("draft_ring_dirty"):
                    dirty_allocations.append(int(metadata["allocation_handle"]))
                current_blocks = metadata["blocks_per_allocation"]
                if blocks_per_allocation not in (0, current_blocks):
                    raise RuntimeError("mixed private circle layouts in one batch")
                blocks_per_allocation = current_blocks
                current_allocations = metadata["num_allocations"]
                current_num_blocks = metadata["private_num_blocks"]
                if num_allocations not in (0, current_allocations):
                    raise RuntimeError("mixed private circle pool sizes in one batch")
                if private_num_blocks not in (0, current_num_blocks):
                    raise RuntimeError("mixed private circle block counts in one batch")
                num_allocations = current_allocations
                private_num_blocks = current_num_blocks
                self._private_circle_blocks_per_allocation = blocks_per_allocation
            if blocks_per_allocation:
                if np.any(allocations < 0):
                    missing = [
                        self.input_batch.req_ids[i]
                        for i in np.flatnonzero(allocations < 0)
                    ]
                    raise RuntimeError(
                        f"missing private circle allocation metadata for {missing}"
                    )
                # Device-side ring table: only set allocation metadata + H2D
                # the GPU mirror. The ring table itself is built on-device
                # by build_private_circle_ring_table in _prepare_inputs.
                # The table's visible span is the ring capacity
                # (``window + in_flight - 1``): the oldest position any
                # reader references is the target causal window front and
                # the DSpark proposal block front (worst case: all drafts
                # rejected), both at ``seq_len - window - in_flight + 1``.
                # The right end is extended separately via
                # ``ring_in_flight_tokens`` (logical_count) to cover the
                # draft block drafted in this step, whose positions reach
                # ``seq_len + in_flight - 1`` under full acceptance.
                self.input_batch.block_table.set_private_circle_allocations(
                    allocations,
                    blocks_per_allocation,
                    num_allocations,
                    private_num_blocks,
                    window_size=ring_window_size,
                    ring_window_tokens=ring_window_size + ring_in_flight_tokens - 1,
                    ring_in_flight_tokens=ring_in_flight_tokens,
                )
                # Zero the draft-plane ring pages of recycled allocations
                # before this step's forward (same stream, so ordered before
                # the request's first draft write). Consume-on-zero: an async
                # step discarded before this callback leaves the dirty mark
                # set for the next attempt. Target planes are never zeroed:
                # Mooncake imports write them and zeroing would race the
                # transfer engine.
                for allocation in dirty_allocations:
                    first = 1 + allocation * blocks_per_allocation
                    for tensor in getattr(self, "_draft_plane_cache_tensors", ()):
                        tensor[first : first + blocks_per_allocation].zero_()
                    clear_private_circle_dirty(allocation)
        return callback

    def _update_states_after_model_execute(
        self, output_token_ids: torch.Tensor, scheduler_output: "SchedulerOutput"
    ) -> None:
        if not self.use_async_scheduling:
            return super()._update_states_after_model_execute(output_token_ids, scheduler_output)

        engram_enabled = getattr(self, "engram_enabled", False)
        if engram_enabled and self.speculative_config is not None:
            self._commit_engram_speculative_history(
                output_token_ids,
                scheduler_output,
            )
        if engram_enabled and not getattr(
            getattr(self, "kv_cache_config", None),
            "has_mamba_layers",
            False,
        ):
            return
        if not self.speculative_config or not self.model_config.is_hybrid:
            return

        # InputBatch can be condensed/reordered before the next input preparation.
        # Keep the asynchronous D2H result in the previous iteration's row order,
        # independently of InputBatch, until the existing event is synchronized.
        num_reqs = output_token_ids.size(0)
        self.num_accepted_tokens.gpu[:num_reqs] = (output_token_ids != -1).sum(dim=1)
        if self.cache_config.mamba_cache_mode == "align":
            mamba_utils.postprocess_mamba_align_gpu(
                bufs=self._get_mamba_bufs(),
                num_reqs=num_reqs,
                num_accepted_tokens_gpu=self.num_accepted_tokens.gpu,
                num_accepted_tokens_cpu_tensor=self.num_accepted_tokens.cpu,
                input_batch=self.input_batch,
                kv_cache_config=self.kv_cache_config,
                forward_context=self.compilation_config.static_forward_context,
                mamba_state_copy_funcs=self.model.get_mamba_state_copy_func(),
            )
        else:
            self.num_accepted_tokens.copy_to_cpu(num_reqs)
            if self.cache_config.mamba_cache_mode == "all":
                mamba_utils.postprocess_mamba_all(
                    scheduler_output,
                    self.kv_cache_config,
                    self.input_batch,
                    self.requests,
                    self.mamba_state_idx,
                    self.num_spec_tokens,
                    num_reqs,
                )
        assert self.num_accepted_tokens_event is not None
        self.num_accepted_tokens_event.record()

    def _wait_for_engram_history_commit(self) -> None:
        """Order the next input refresh after the async accepted-prefix commit."""
        if not getattr(self, "_engram_history_commit_pending", False):
            return
        event = self._engram_history_commit_event
        if event is None:
            raise RuntimeError("Engram history commit is pending without an event")
        torch.npu.current_stream().wait_event(event)
        self._engram_history_commit_pending = False

    def _sync_num_accepted_tokens(self, num_reqs: int, has_prev_mapping: bool) -> None:
        """Publish accepted counts in current request order after the D2H event."""
        accepted = self.num_accepted_tokens.np
        if not self.use_async_scheduling:
            # Synchronous scheduling already updates counts in current batch order.
            accepted[:num_reqs] = self.input_batch.num_accepted_tokens_cpu[:num_reqs]
            return

        if has_prev_mapping:
            prev_idx = self.prev_positions.np[:num_reqs]
            new_mask = prev_idx < 0
            # Advanced indexing reads the snapshot before overwriting its rows.
            accepted[:num_reqs] = accepted[np.where(new_mask, 0, prev_idx)]
            accepted[:num_reqs][new_mask] = 1
        else:
            accepted[:num_reqs].fill(1)
        self.input_batch.num_accepted_tokens_cpu[:num_reqs] = accepted[:num_reqs]

    def _draft_rows_needing_device_correction(
        self,
        num_reqs: int,
        prev_req_id_to_index: dict[str, int],
    ) -> list[str]:
        """Return requests whose device ``num_computed_tokens`` must be
        corrected from the previous step's verified-token count.

        This mirrors the participation predicate of
        ``update_num_computed_tokens_for_batch_change``
        (``(prev_positions >= 0) & (prev_num_draft_tokens > 0)``): exactly the
        rows the device kernel rewrites.  For every other row the kernel
        copies the host value through unchanged, so skipping the kernel is
        harmless; for these rows the host value is the optimistic "all drafts
        accepted" prefix rather than the true ``prev_computed + valid_count``.

        The mapping is pure host state (``prev_positions`` /
        ``prev_num_draft_tokens`` are already materialized here), so this
        costs no device synchronization.
        """
        if not prev_req_id_to_index:
            return []
        prev_positions = self.prev_positions.np[:num_reqs]
        prev_num_draft_tokens = self.prev_num_draft_tokens.np
        needing: list[str] = []
        for row, req_id in enumerate(self.input_batch.req_ids[:num_reqs]):
            if row >= prev_positions.shape[0]:
                break
            prev_row = int(prev_positions[row])
            if prev_row < 0:
                continue
            if prev_row >= prev_num_draft_tokens.shape[0]:
                continue
            if int(prev_num_draft_tokens[prev_row]) > 0:
                needing.append(req_id)
        return needing

    def _require_device_correction_stash(
        self,
        num_reqs: int,
        prev_req_id_to_index: dict[str, int],
        valid_sampled_token_count_gpu: torch.Tensor | None,
    ) -> None:
        """Fail fast when the device correction is required but unavailable.

        Async speculative decoding has no correct fallback for the
        ``num_computed_tokens`` update: the CPU ``compute_starts`` is the
        optimistic "all drafts accepted" value, so a request that carried
        drafts in the previous step can only be made correct by the device
        kernel. Substituting the optimistic value silently advances
        ``num_computed_tokens`` past the true prefix and desynchronizes every
        downstream consumer (positions/seq_lens -> win/cmp top-k lengths ->
        the FA scheduling metadata -> the fused attention op's index bounds),
        which surfaces later as an async-only failure inside the attention
        kernel. A well-formed step always has the stash when such rows exist,
        so reaching the fallback is a logic error, not a recoverable state.
        """
        if not self.use_async_spec_decode or valid_sampled_token_count_gpu is not None:
            return
        needing_correction = self._draft_rows_needing_device_correction(
            num_reqs, prev_req_id_to_index
        )
        if needing_correction:
            raise RuntimeError(
                "Async speculative decoding requires the device correction "
                "of num_computed_tokens, but the previous step's "
                "valid_sampled_token_count_gpu is unavailable. These requests "
                "carried drafts in the previous step and would otherwise be "
                "advanced by the optimistic compute_start, corrupting "
                "positions/seq_lens and the sparse-attention index bounds: "
                f"{sorted(needing_correction)}"
            )

    def _pad_query_start_loc_for_fia(
        self,
        query_start_loc: torch.Tensor,
        num_tokens_padded: int,
        num_reqs_padded: int,
        num_reqs: int,
        cudagraph_runtime_mode: CUDAGraphMode | None = None,
        batch_desc_num_reqs: int | None = None,
    ) -> int:
        """
        This function is only designed to satisfied the constraint that when the layout is TND,
        the first dimension of `hidden_states` must equal the last element of `actual_seq_lengths_q`.
        """
        # TODO: need refactor later, related to vllm PR #34043 this pr delete func
        # relax_for_mixed_batch_cudagraphs, num_reqs no longer equals the actual number of requests.
        if cudagraph_runtime_mode == CUDAGraphMode.FULL and \
            self.compilation_config.cudagraph_mode == CUDAGraphMode.FULL:
            num_reqs_padded = num_reqs
        else:
            num_reqs_padded = batch_desc_num_reqs if batch_desc_num_reqs is not None else num_reqs

        # avoid corner case of cudagraph config mode FULL to enter the first padding logic
        # e.g. 1 request with 1 token when num_spec > 1 (num_spec = 3 and cudagraph_batch_size = 4 for example)
        # will cause tokens are padded but requests are not
        if (
            num_tokens_padded == num_reqs_padded * self.uniform_decode_query_len
            and self.compilation_config.cudagraph_mode != CUDAGraphMode.FULL
        ):
            # Uniform-batch case: num_reqs must be no greater than num_reqs_padded
            assert num_reqs <= num_reqs_padded

            last_loc = query_start_loc.np[num_reqs]
            query_start_loc.np[num_reqs + 1 : num_reqs_padded + 1] = (
                self.arange_np[1 : num_reqs_padded + 1 - num_reqs] * self.uniform_decode_query_len + last_loc
            )
        else:
            # Mixed-batch case: num_reqs must equal num_reqs_padded
            assert num_reqs == num_reqs_padded

            # Do not insert if the last value already equals the num_tokens
            if query_start_loc.np[num_reqs_padded] < num_tokens_padded:
                # Insert a dummy request instead of change the last value directly
                query_start_loc.np[num_reqs_padded + 1] = num_tokens_padded
                num_reqs_padded = num_reqs_padded + 1

        query_start_loc.copy_to_gpu()

        return num_reqs_padded

    def _track_tmp_encoder_cache_refs(
        self,
        scheduler_output: "SchedulerOutput",
    ) -> None:
        if not self.use_score_encoder_cache:
            return

        for new_req_data in scheduler_output.scheduled_new_reqs:
            for mm_feature in new_req_data.mm_features:
                cur_hash = mm_feature.identifier
                self.cached.setdefault(cur_hash, set()).add(new_req_data.req_id)

    def _on_request_state_removed(self, req_id: str, req_state: Any | None) -> None:
        if req_state is None:
            return
        if not self.use_score_encoder_cache:
            self.cached.clear()
            return
        free_mm_hashes = set()
        if req_state.mm_features is None:
            return
        for mm_feature in req_state.mm_features:
            free_mm_hashes.add(mm_feature.identifier)

        for mm_hash in free_mm_hashes:
            if mm_hash not in self.cached:
                continue
            self.cached[mm_hash].discard(req_id)
            if not self.cached.get(mm_hash):
                del self.cached[mm_hash]
                if mm_hash in self.tmp_encoder_cache:
                    del self.tmp_encoder_cache[mm_hash]

    def _process_encoder_cache_scheduler_output(
        self,
        scheduler_output: "SchedulerOutput",
    ) -> None:
        self._clear_finished_encoder_cache_copies()
        if not self.use_score_encoder_cache:
            super()._process_encoder_cache_scheduler_output(scheduler_output)
            return

        ec_manager_metadata = scheduler_output.ec_manager_metadata
        if ec_manager_metadata is None:
            super()._process_encoder_cache_scheduler_output(scheduler_output)
            return

        # Free the cached encoder outputs.
        promoting_mm_hashes = ec_manager_metadata.promoting_mm_hashes
        cpu_get_encoder_mm_hashes = ec_manager_metadata.cpu_get_encoder_mm_hashes

        for mm_hash in ec_manager_metadata.npu_freed:
            self.encoder_cache.pop(mm_hash, None)

        for mm_hash in ec_manager_metadata.cpu_freed:
            self.cpu_encoder_cache.pop(mm_hash, None)

        for mm_hash in promoting_mm_hashes:
            cpu_value = self.cpu_encoder_cache.get(mm_hash, None)
            if cpu_value is None:
                continue

            self.encoder_cache[mm_hash] = self._copy_cpu_encoder_cache_to_device(
                cpu_value
            )

        for mm_hash in cpu_get_encoder_mm_hashes:
            if mm_hash in self.encoder_cache or mm_hash in self.tmp_encoder_cache:
                continue
            cpu_value = self.cpu_encoder_cache.get(mm_hash, None)
            if cpu_value is None:
                continue
            self.tmp_encoder_cache[mm_hash] = self._copy_cpu_encoder_cache_to_device(
                cpu_value
            )

    def _get_encoder_output_from_cache(self, mm_hash: str) -> torch.Tensor | None:
        encoder_output = self.encoder_cache.get(mm_hash, None)
        if encoder_output is not None:
            return encoder_output

        encoder_output = self.tmp_encoder_cache.get(mm_hash, None)
        if encoder_output is not None:
            return encoder_output

        if not self.use_score_encoder_cache:
            return None

        cpu_value = self.cpu_encoder_cache.get(mm_hash, None)
        if cpu_value is None:
            return None

        # The score encoder cache scheduler asks the worker to stage CPU cache
        # hits into a device cache before gather.  Keep a defensive synchronous
        # fallback here so a stale worker-side temporary entry cannot turn a
        # scheduler CPU-cache hit into an engine-fatal cache miss.
        encoder_output = self._copy_cpu_encoder_cache_to_device(
            cpu_value, non_blocking=False
        )
        self.tmp_encoder_cache[mm_hash] = encoder_output
        return encoder_output

    def _clear_finished_encoder_cache_copies(self) -> None:
        while (
            self._pending_encoder_cache_copies
            and self._pending_encoder_cache_copies[0][1].query()
        ):
            self._pending_encoder_cache_copies.popleft()

    def _copy_cpu_encoder_cache_to_device(
        self,
        cpu_value: torch.Tensor,
        *,
        non_blocking: bool = True,
    ) -> torch.Tensor:
        if not non_blocking:
            return cpu_value.to(self.device, non_blocking=False)

        self._clear_finished_encoder_cache_copies()
        source = cpu_value if cpu_value.is_pinned() else cpu_value.pin_memory()
        npu_value = torch.empty_like(source, device=self.device)
        npu_value.copy_(source, non_blocking=True)

        copy_done = torch.npu.Event()
        copy_done.record(torch.npu.current_stream())
        self._pending_encoder_cache_copies.append((source, copy_done))
        npu_value.record_stream(torch.npu.current_stream())
        return npu_value

    def _cache_encoder_output(
        self,
        mm_hash: str,
        output: torch.Tensor,
        ec_manager_metadata: Any | None,
        free_encoder_mm_hashes: list[str],
    ) -> None:
        if not self.use_score_encoder_cache:
            super()._cache_encoder_output(
                mm_hash,
                output,
                ec_manager_metadata,
                free_encoder_mm_hashes,
            )
            return

        promoting_mm_hashes = (
            ec_manager_metadata.promoting_mm_hashes
            if ec_manager_metadata is not None
            else []
        )
        npu_freed = (
            ec_manager_metadata.npu_freed
            if ec_manager_metadata is not None
            else []
        )

        staging = torch.empty_like(output, device="cpu", pin_memory=True)
        staging.copy_(output.detach(), non_blocking=True)
        self.cpu_encoder_cache[mm_hash] = staging

        if (
            mm_hash in promoting_mm_hashes
            and mm_hash not in npu_freed
        ):
            self.encoder_cache[mm_hash] = output
        else:
            self.tmp_encoder_cache[mm_hash] = output

        self.maybe_save_ec_to_connector({mm_hash: output}, mm_hash)

    def _prepare_input_ids(
        self,
        scheduler_output: "SchedulerOutput",
        num_reqs: int,
        total_num_scheduled_tokens: int,
        cu_num_tokens: np.ndarray,
    ) -> None:
        # With one continuing speculative request, token 0 is the previous
        # sample and the remaining tokens are a contiguous prefix of its
        # previous draft. Avoid four tiny H2D index copies and two scatters.
        if num_reqs == 1 and not self.enable_prompt_embeds:
            req_id = self.input_batch.req_ids[0]
            draft_ids = scheduler_output.scheduled_spec_decode_tokens.get(req_id)
            prev_sampled = self.input_batch.prev_sampled_token_ids
            prev_drafts = self._draft_token_ids
            if (
                draft_ids
                and len(draft_ids) + 1 == total_num_scheduled_tokens
                and self.input_batch.prev_req_id_to_index.get(req_id) == 0
                and prev_sampled is not None
                and isinstance(prev_drafts, torch.Tensor)
                and prev_drafts.shape[0] == 1
                and prev_drafts.shape[1] >= len(draft_ids)
            ):
                self.input_ids.gpu[:1].copy_(prev_sampled[0, :1])
                self.input_ids.gpu[1:total_num_scheduled_tokens].copy_(
                    prev_drafts[0, :len(draft_ids)].to(dtype=torch.int32)
                )
                return

        super()._prepare_input_ids(
            scheduler_output, num_reqs, total_num_scheduled_tokens, cu_num_tokens
        )

    def _can_advance_single_request_lengths(
        self,
        scheduler_output: "SchedulerOutput",
        num_reqs: int,
        num_tokens: int,
        with_prefill: bool,
        bounded_replay: bool,
    ) -> bool:
        """Prove continuation using host state before uploading row mappings."""
        if not (
            getattr(self, "_low_latency_tp_host_opt", False)
            and self.use_async_spec_decode
            and num_reqs == 1
            and not with_prefill
            and not bounded_replay
            and not self.enable_prompt_embeds
            and not self.uses_mrope
            and self.uses_xdrope_dim == 0
            and self.valid_sampled_token_count_gpu is not None
            and self.valid_sampled_token_count_gpu.numel() == 1
        ):
            return False
        req_id = self.input_batch.req_ids[0]
        draft_ids = scheduler_output.scheduled_spec_decode_tokens.get(req_id)
        previous_drafts = self._draft_token_ids
        return bool(
            self.input_batch.prev_req_id_to_index.get(req_id) == 0
            and self.prev_positions.np[0] == 0
            and self.prev_num_draft_tokens.np[0] > 0
            and not scheduler_output.scheduled_new_reqs
            and req_id not in scheduler_output.scheduled_cached_reqs.resumed_req_ids
            and draft_ids
            and len(draft_ids) + 1 == num_tokens
            and self.input_batch.prev_sampled_token_ids is not None
            and isinstance(previous_drafts, torch.Tensor)
            and previous_drafts.shape[0] == 1
            and previous_drafts.shape[1] >= len(draft_ids)
        )

    def _prepare_inputs(
        self,
        scheduler_output: "SchedulerOutput",
        num_scheduled_tokens: np.ndarray,
    ) -> tuple[
        torch.Tensor,
        SpecDecodeMetadata | None,
        int,
    ]:
        """
        :return: tuple[
            logits_indices,
            spec_decode_metadata,
            total_num_scheduled_tokens,
        ]
        """
        total_num_scheduled_tokens = scheduler_output.total_num_scheduled_tokens
        self._v41_fused_input_ready = False
        assert total_num_scheduled_tokens > 0
        num_reqs = self.input_batch.num_reqs
        assert num_reqs > 0

        # The accepted-prefix commit runs on global_stream after sampling. Wait
        # before this iteration can overwrite input_ids/query_start_loc or read
        # the persistent Engram history from the default stream.
        if self.engram_enabled:
            self._wait_for_engram_history_commit()

        # Bounded replay rows are scheduled by the scheduler inside the token
        # budget; the runner only consumes the one-shot hit boundary to mask
        # shared-plane writes on the warm-up rows.
        # Pinned staging so the non_blocking H2D copies of ``compute_starts``
        # below stay asynchronous (a pageable source silently degrades to a
        # synchronous copy). ``synchronize_input_prep`` guarantees the previous
        # step's DMA has drained before this buffer is overwritten.
        compute_starts_buf = torch.empty(
            num_reqs, dtype=torch.int32, pin_memory=self.pin_memory
        )
        compute_starts = compute_starts_buf.numpy()
        compute_starts[:] = self.input_batch.num_computed_tokens_cpu[:num_reqs]
        persistent_starts = None
        has_private_circle_bounded_replay = False
        if self._private_circle_active:
            persistent_starts = np.full(num_reqs, -1, dtype=np.int64)
            metadata_by_req = getattr(self, "_private_circle_metadata_by_req", {})
            for row, req_id in enumerate(self.input_batch.req_ids[:num_reqs]):
                item = metadata_by_req.get(req_id)
                if item is None:
                    continue
                shared_cache_length = int(
                    item.get("shared_cache_length", compute_starts[row])
                )
                if shared_cache_length != int(compute_starts[row]):
                    raise RuntimeError(
                        "private circle shared-cache length is inconsistent with "
                        f"runner state for {req_id}: {shared_cache_length} != "
                        f"{int(compute_starts[row])}"
                    )
                original_hit = item.get("original_prefix_hit_length")
                if original_hit is None or int(original_hit) <= shared_cache_length:
                    continue
                replay_tokens = int(original_hit) - shared_cache_length
                metadata_window_size = int(
                    item.get("window_size", self._private_circle_window_size)
                )
                metadata_block_size = int(
                    item.get("physical_block_size", metadata_window_size)
                )
                if replay_tokens > metadata_window_size + metadata_block_size:
                    raise ValueError(
                        f"private circle bounded replay for {req_id} exceeds configured "
                        f"window: {replay_tokens} > {metadata_window_size} + "
                        f"{metadata_block_size}"
                    )
                persistent_starts[row] = int(original_hit)
                has_private_circle_bounded_replay = True

        total_num_scheduled_tokens = int(num_scheduled_tokens.sum())
        self._private_circle_has_bounded_replay = has_private_circle_bounded_replay
        if self._private_circle_active:
            compute_starts_cpu = getattr(self, "_private_circle_compute_starts_cpu", None)
            if compute_starts_cpu is None:
                compute_starts_cpu = torch.zeros(
                    self.max_num_reqs, dtype=torch.int32, device="cpu"
                )
                self._private_circle_compute_starts_cpu = compute_starts_cpu
            compute_starts_cpu[:num_reqs].copy_(torch.from_numpy(compute_starts))
            compute_starts_cpu[num_reqs:].fill_(0)

        # OPTIMIZATION: Start copying the block table first.
        # This way, we can overlap the copy with the following CPU operations.
        self.input_batch.block_table.commit_block_table(num_reqs)

        if num_reqs == 1:
            # A single request owns every token in this step. Reuse the pinned
            # staging buffer that is uploaded below instead of building a
            # repeat array solely to copy it into that buffer.
            req_indices = self.req_indices.np[:total_num_scheduled_tokens]
            req_indices.fill(0)
        else:
            req_indices = np.repeat(self.arange_np[:num_reqs], num_scheduled_tokens)

        # Get the attention state.
        if not scheduler_output.scheduled_spec_decode_tokens:
            num_valid_tokens = num_scheduled_tokens
        else:
            num_valid_tokens = np.array(
                [
                    scheduler_output.num_scheduled_tokens[i]
                    - len(scheduler_output.scheduled_spec_decode_tokens.get(i, []))
                    for i in self.input_batch.req_ids
                ],
                dtype=np.int32,
            )
        attn_state = self._build_attn_state(num_reqs, num_scheduled_tokens, num_valid_tokens)

        # Determine if it's a splitfuse batch
        with_prefill = attn_state not in [AscendAttentionState.DecodeOnly, AscendAttentionState.SpecDecoding]
        self.with_prefill = with_prefill
        # The prefill workspace runs data-dependent host logic; capture would
        # bake stale indices. Only a multi-token prefill row triggers the
        # plan: rows whose scheduled range stays inside the prompt. A PD
        # request's last-token recompute starts at prompt_len - 1 and may be
        # padded to the speculative width by pad_spec_decode, extending past
        # the prompt boundary -- it runs as a decode on the imported ring and
        # stays graph-capturable either way.
        has_real_prefill_row = False
        if self._private_circle_active and num_reqs:
            starts = compute_starts
            has_real_prefill_row = bool(
                np.any(
                    (starts[:num_reqs] < self.input_batch.num_prompt_tokens[:num_reqs])
                    & (num_scheduled_tokens[:num_reqs] > 1)
                    & (
                        starts[:num_reqs] + num_scheduled_tokens[:num_reqs]
                        <= self.input_batch.num_prompt_tokens[:num_reqs]
                    )
                )
            )
        self._private_circle_prefill_workspace = (
            self._private_circle_active
            and (with_prefill or has_real_prefill_row)
        )

        # Get positions.
        if num_reqs == 1:
            cu_num_tokens = num_scheduled_tokens[:1]
            self.query_pos.np[:total_num_scheduled_tokens] = self.arange_np[
                :total_num_scheduled_tokens
            ]
        else:
            cu_num_tokens = self._get_cumsum_and_arange(
                num_scheduled_tokens, self.query_pos.np
            )
        positions_np = self._positions_np_buf[:total_num_scheduled_tokens]
        np.add(
            compute_starts[req_indices],
            self.query_pos.np[: cu_num_tokens[-1]],
            out=positions_np,
        )

        if self.use_dcp:
            self.dcp_manager.init_batch_info(
                num_scheduled_tokens,
                self.input_batch.num_reqs,
                compute_starts,
                self.input_batch.num_prompt_tokens,
            )

        # Build previous positions before DCP prepares speculative inputs.
        prev_req_id_to_index = self.input_batch.prev_req_id_to_index
        self._compute_prev_positions(num_reqs)
        advance_single_request = self._can_advance_single_request_lengths(
            scheduler_output, num_reqs, total_num_scheduled_tokens,
            with_prefill, has_private_circle_bounded_replay,
        )
        prev_positions_gpu = None
        if (
            self.use_async_scheduling
            and prev_req_id_to_index
            and not advance_single_request
            and (
                self.input_batch.prev_sampled_token_ids is not None
                or self.engram_enabled
            )
        ):
            self.prev_positions.copy_to_gpu(num_reqs)
            prev_positions_gpu = self.prev_positions.gpu[:num_reqs]

        if self.speculative_config and self.use_dcp:
            self.dcp_manager.generate_dcp_mtp_input(
                total_num_scheduled_tokens,
                scheduler_output.num_scheduled_tokens,
                with_prefill,
                self.input_batch,
                self.arange_np,
                req_indices,
                positions_np,
                cu_num_tokens,
                self._draft_token_ids,  # type: ignore[has-type]
                scheduler_output,
                self.num_spec_tokens,
                prev_positions=prev_positions_gpu,
            )

        self.query_lens = torch.from_numpy(num_scheduled_tokens)

        # Get token indices.
        # E.g., [0, 1, 0, 1, 2, 3, 4, 0, 1, 2]
        # -> [0, 1, M, M + 1, M + 2, M + 3, M + 4, 2 * M, 2 * M + 1, 2 * M + 2]
        # where M is the max_model_len.
        if num_reqs == 1:
            # positions_np is a contiguous range in the only request row.
            # A slice copy avoids the index tensor and CPU index_select while
            # leaving the async device-side position correction unchanged.
            start = int(compute_starts[0])
            end = start + total_num_scheduled_tokens
            self.input_ids.cpu[:total_num_scheduled_tokens].copy_(
                self.input_batch.token_ids_cpu_tensor[0, start:end]
            )
            if self.enable_prompt_embeds:
                self.is_token_ids.cpu[:total_num_scheduled_tokens].copy_(
                    self.input_batch.is_token_ids_tensor[0, start:end]
                )
        else:
            token_indices = positions_np + req_indices * self.input_batch.token_ids_cpu.shape[1]
            token_indices_tensor = torch.from_numpy(token_indices)
            # Prepare input_ids. index_select is faster than np.take for large
            # batches and handles the noncontiguous multi-request layout.
            torch.index_select(
                self.input_batch.token_ids_cpu_tensor.flatten(),
                0,
                token_indices_tensor,
                out=self.input_ids.cpu[:total_num_scheduled_tokens],
            )
            if self.enable_prompt_embeds:
                torch.index_select(
                    self.input_batch.is_token_ids_tensor.flatten(),
                    0,
                    token_indices_tensor,
                    out=self.is_token_ids.cpu[:total_num_scheduled_tokens],
                )

        # Because we did not pre-allocate a massive prompt_embeds CPU tensor on
        # the InputBatch, we need to fill in the prompt embeds into the expected
        # spots in the GpuModelRunner's pre-allocated prompt_embeds tensor.
        if self.input_batch.req_prompt_embeds and (self.is_multimodal_model or self.enable_prompt_embeds):
            output_idx = 0
            for req_idx in range(num_reqs):
                num_sched = num_scheduled_tokens[req_idx]

                # Skip if this request doesn't have embeddings
                if req_idx not in self.input_batch.req_prompt_embeds:
                    output_idx += num_sched
                    continue

                # Skip if no tokens scheduled
                if num_sched <= 0:
                    output_idx += num_sched
                    continue

                req_embeds = self.input_batch.req_prompt_embeds[req_idx]
                start_pos = compute_starts[req_idx]

                # Skip if trying to read beyond available embeddings
                if start_pos >= req_embeds.shape[0]:
                    output_idx += num_sched
                    continue

                # Copy available embeddings
                end_pos = start_pos + num_sched
                actual_end = min(end_pos, req_embeds.shape[0])
                actual_num_sched = actual_end - start_pos

                if actual_num_sched > 0:
                    self.inputs_embeds.cpu[output_idx : output_idx + actual_num_sched].copy_(
                        req_embeds[start_pos:actual_end]
                    )

                output_idx += num_sched

        self.query_start_loc.np[0] = 0
        self.query_start_loc.np[1 : num_reqs + 1] = cu_num_tokens
        self.query_start_loc.copy_to_gpu()

        # Now, query_start_loc is padded.
        # But gdn needs an unpadded one.
        # gdn_query_start_loc is an unpadded version of query_start_loc.
        # TODO delete it if fia's check is removed.
        if self._has_gdn:
            self.gdn_query_start_loc.np[0] = 0
            self.gdn_query_start_loc.np[1 : num_reqs + 1] = cu_num_tokens
            self.gdn_query_start_loc.np[num_reqs + 1 :].fill(cu_num_tokens[-1])
            self.gdn_query_start_loc.copy_to_gpu()


        # Compute optimistic seq_lens (assumes all draft tokens from previous
        # iteration accepted). Store in optimistic_seq_lens_cpu for use by
        # _build_attention_metadata (max_seq_len) and discard_request_mask.
        # seq_lens (GPU) will be computed later using the same optimistic values.
        torch.add(
            torch.from_numpy(compute_starts),
            torch.from_numpy(num_scheduled_tokens),
            out=self.optimistic_seq_lens_cpu[:num_reqs],
        )
        self.optimistic_seq_lens_cpu[num_reqs:].fill_(0)

        # Fill unused with -1. Needed for reshape_and_cache in attention_cp
        self.query_start_loc.gpu[num_reqs + 1 :].fill_(-1)

        # Copy the tensors to the NPU.
        self._prepare_input_ids(scheduler_output, num_reqs, total_num_scheduled_tokens, cu_num_tokens)
        # Calculate M-RoPE positions.
        # Only relevant for models using M-RoPE (e.g, Qwen2-VL)
        if self.uses_mrope:
            # Only relevant for models using M-RoPE (e.g, Qwen2-VL)
            self._calc_mrope_positions(scheduler_output)
            self.mrope_positions.gpu.copy_(
                self.mrope_positions.cpu,
                non_blocking=True,
            )
        elif self.uses_xdrope_dim > 0:
            self._calc_xdrope_positions(scheduler_output)
            # Only relevant for models using XD-RoPE (e.g, HunYuan-VL)
            self.xdrope_positions.gpu[:, :total_num_scheduled_tokens].copy_(
                self.xdrope_positions.cpu[:, :total_num_scheduled_tokens],
                non_blocking=True,
            )

        # Record the index of requests that should not be sampled,
        # so that we could clear the sampled tokens before returning
        num_tokens = [self.requests[r].num_tokens for r in self.input_batch.req_ids]
        num_tokens_np = np.array(num_tokens, dtype=np.int32)
        discard_requests_mask = self.optimistic_seq_lens_cpu[:num_reqs].numpy() < num_tokens_np

        discard_request_indices = np.nonzero(discard_requests_mask)[0]
        self.num_discarded_requests = len(discard_request_indices)
        self.discard_request_indices.np[: self.num_discarded_requests] = discard_request_indices
        self.discard_request_indices.copy_to_gpu(self.num_discarded_requests)

        self.discard_request_mask.np[:num_reqs] = discard_requests_mask
        self.discard_request_mask.copy_to_gpu(num_reqs)

        # Sync num_accepted_tokens from CPU (set by
        # _update_states_after_model_execute for hybrid models). In async
        # non-align mode the D2H copy may still be in flight while the input
        # batch is being reordered. The device-side optimistic correction
        # below is the authoritative path, matching the upstream runner.
        # Decode's async queue can consume the device-side optimistic
        # correction while the accepted-token D2H copy is in flight. A PD
        # Prefill producer has a different lifecycle (and is synchronous in
        # the current launch), so only its real Mamba state path keeps the
        # host mirror barrier when async scheduling is enabled experimentally.
        is_async_decode_worker = self.use_async_scheduling and not (
            self.is_kv_producer and not self.is_kv_consumer
        )
        # The accepted-token CPU mirror is consumed by hybrid/Mamba state
        # updates. Async Engram without Mamba commits its history through a
        # separate device event and must not wait on the speculative event
        # created merely because DSpark has draft tokens.
        needs_cpu_accepted_counts = (
            self.num_accepted_tokens_event is not None
            and self.need_accepted_tokens
            and self.kv_cache_config.has_mamba_layers
            and not (
                is_async_decode_worker and self.cache_config.mamba_cache_mode != "align"
            )
        )
        if needs_cpu_accepted_counts:
            self.num_accepted_tokens_event.synchronize()
            self._sync_num_accepted_tokens(num_reqs, has_prev_mapping=bool(prev_req_id_to_index))
            self.num_accepted_tokens.np[num_reqs:].fill(1)
            self.num_accepted_tokens.copy_to_gpu()
        else:
            self.num_accepted_tokens.np.fill(1)
            self.num_accepted_tokens.gpu.fill_(1)

        # Update num_computed_tokens on GPU. In async spec decode,
        # CPU values are optimistic (all drafts accepted). The kernel
        # corrects on GPU using the previous step's
        # valid_sampled_token_count_gpu. Otherwise, just copy from CPU.
        valid_sampled_token_count_gpu = self.valid_sampled_token_count_gpu
        if self.use_async_spec_decode and not advance_single_request:
            computed_token_tensor_cpu = torch.from_numpy(compute_starts).to(
                device=self.device, non_blocking=True
            )
        self._require_device_correction_stash(
            num_reqs, prev_req_id_to_index, valid_sampled_token_count_gpu
        )
        if (
            advance_single_request
            and getattr(self, "_v41_step_metadata_enabled", False)
            and (HAS_TRITON or self.device.type == "cpu")
        ):
            if self._v41_step_metadata is None:
                # Lazy worker import avoids attention/cache registration cycles.
                from vllm_ascend.worker.v41_step_metadata import V41StepMetadata

                self._v41_step_metadata = V41StepMetadata()
            self._v41_fused_input_ready = self._v41_step_metadata.inputs(
                self, total_num_scheduled_tokens
            )
        if self._v41_fused_input_ready:
            pass
        elif advance_single_request:
            # The only row is the same request as last step. The device count
            # already includes the replacement/bonus token; no host correction
            # or batch permutation is needed to advance its true prefix.
            torch.add(
                self.num_computed_tokens[:1], valid_sampled_token_count_gpu,
                out=self.num_computed_tokens[:1],
            )
            self.num_accepted_tokens.gpu[:1].copy_(valid_sampled_token_count_gpu)
        elif (
            self.use_async_spec_decode
            and valid_sampled_token_count_gpu is not None
            and prev_req_id_to_index
        ):
            if prev_positions_gpu is None:
                self.prev_positions.copy_to_gpu(num_reqs)
            self.prev_num_draft_tokens.copy_to_gpu()
            update_num_computed_tokens_for_batch_change(
                self.num_computed_tokens,
                self.num_accepted_tokens.gpu[:num_reqs],
                self.prev_positions.gpu[:num_reqs],
                valid_sampled_token_count_gpu,
                self.prev_num_draft_tokens.gpu,
                computed_token_tensor_cpu,
            )
        else:
            self.num_computed_tokens[:num_reqs].copy_(
                torch.from_numpy(compute_starts),
                non_blocking=True,
            )

        single_req_indices = self._single_req_input_indices if num_reqs == 1 else None
        self.num_scheduled_tokens.np[:num_reqs] = num_scheduled_tokens
        if single_req_indices is not None:
            req_indices_gpu = single_req_indices[0][:total_num_scheduled_tokens]
            query_pos_gpu = single_req_indices[1]
            # The only request owns the complete token range. A scalar add
            # below replaces the upload of this one-element count tensor.
            num_scheduled_tokens_gpu = total_num_scheduled_tokens
        else:
            if num_reqs != 1:
                self.req_indices.np[:total_num_scheduled_tokens] = req_indices
            self.req_indices.copy_to_gpu(total_num_scheduled_tokens)
            req_indices_gpu = self.req_indices.gpu[:total_num_scheduled_tokens]
            self.query_pos.copy_to_gpu(total_num_scheduled_tokens)
            query_pos_gpu = self.query_pos.gpu
            self.num_scheduled_tokens.copy_to_gpu(num_reqs)
            num_scheduled_tokens_gpu = self.num_scheduled_tokens.gpu[:num_reqs]

        dcp_manager = getattr(self, "dcp_manager", None)
        if dcp_manager is not None:
            cp_async_rebuild = dcp_manager.rebuild_async_spec_decode_inputs(
                use_async_spec_decode=self.use_async_spec_decode,
                valid_sampled_token_count_gpu=valid_sampled_token_count_gpu,
                prev_req_id_to_index=prev_req_id_to_index,
                prev_positions_gpu=prev_positions_gpu,
                with_prefill=with_prefill,
                enable_prompt_embeds=self.enable_prompt_embeds,
                has_req_prompt_embeds=bool(self.input_batch.req_prompt_embeds),
                supports_mm_inputs=self.supports_mm_inputs,
                num_reqs=num_reqs,
                total_num_scheduled_tokens=total_num_scheduled_tokens,
                req_indices=req_indices,
                req_indices_gpu=req_indices_gpu,
                query_pos_gpu=query_pos_gpu,
                query_pos_np=self.query_pos.np,
                positions=self.positions,
                positions_np=positions_np,
                num_computed_tokens=self.num_computed_tokens,
                num_computed_tokens_cpu=self.input_batch.num_computed_tokens_cpu,
                prev_positions_np=self.prev_positions.np,
                prev_num_draft_tokens_np=self.prev_num_draft_tokens.np,
                valid_sampled_token_count_event=self.valid_sampled_token_count_event,
                valid_sampled_token_count_cpu=self.valid_sampled_token_count_cpu,
                input_batch=self.input_batch,
                input_ids=self.input_ids,
                scheduler_output=scheduler_output,
                arange_np=self.arange_np,
                cu_num_tokens=cu_num_tokens,
                draft_token_ids=self._draft_token_ids,  # type: ignore[has-type]
                num_spec_tokens=self.num_spec_tokens,
                prepare_input_ids=self._prepare_input_ids,
            )
        else:
            cp_async_rebuild = DCPAsyncSpecDecodeRebuildResult(
                rebuilt=False,
                positions_ready_on_device=False,
            )

        if self._v41_fused_input_ready or cp_async_rebuild.positions_ready_on_device:
            pass
        elif cp_async_rebuild.rebuilt:
            # The async rebuild computed corrected positions on CPU.
            # Copy positions_np to GPU so input_ids and positions stay aligned.

            self.positions[:total_num_scheduled_tokens].copy_(
                torch.from_numpy(
                    positions_np[:total_num_scheduled_tokens]
                ).to(self.device),
                non_blocking=True,
            )
        elif single_req_indices is not None:
            # Every request index is zero; broadcasting the corrected device
            # length is equivalent to gathering it once for every token.
            self.positions[:total_num_scheduled_tokens] = (
                self.num_computed_tokens[:1].to(torch.int64)
                + query_pos_gpu[:total_num_scheduled_tokens]
            )
        else:
            self.positions[:total_num_scheduled_tokens] = (
                self.num_computed_tokens[req_indices_gpu].to(torch.int64)
                + query_pos_gpu[:total_num_scheduled_tokens]
            )

        if not self._v41_fused_input_ready:
            self.seq_lens[:num_reqs] = (
                self.num_computed_tokens[:num_reqs] + num_scheduled_tokens_gpu
            )
        self.seq_lens[num_reqs:].fill_(0)

        # C2 pre-forward correction for non-V4.1 targets (dsa_v1/attention_v1/
        # mla_v1/sfa_v1/dsa_cp read _seq_lens_cpu before forward). V4.1's
        # device ring table uses device seq_lens directly; its private-circle
        # host planner reads the CPU mirror only for prefill rows, whose
        # scheduler seq_lens are already authoritative. Decode correction can
        # therefore remain deferred to post-forward (see :2990 region).
        if (
            self._needs_seq_lens_cpu_sync
            and not self._dsv41_target
            and self.use_async_spec_decode
            and valid_sampled_token_count_gpu is not None
            and prev_req_id_to_index
        ):
            self._correct_optimistic_seq_lens_cpu(num_reqs)

        # Device-side private-circle ring table build: reads the
        # already-corrected device seq_lens, no pre-forward host sync.
        if self._private_circle_active and not self._v41_fused_input_ready:
            self.input_batch.block_table.build_private_circle_ring_table_device(
                self.seq_lens, num_reqs
            )

        if not self._v41_fused_input_ready:
            self.input_batch.block_table.compute_slot_mapping(
                num_reqs,
                self.query_start_loc.gpu[: num_reqs + 1],
                self.positions[:total_num_scheduled_tokens],
            )
        if has_private_circle_bounded_replay:
            assert persistent_starts is not None
            self.input_batch.block_table.mask_shared_slots_for_private_circle_bounded_replay(
                self.positions[:total_num_scheduled_tokens],
                req_indices_gpu,
                self._copy_pinned_np_to_device(persistent_starts, dtype=torch.long),
            )

        if self.use_async_spec_decode and (self.uses_mrope or self.uses_xdrope_dim > 0):
            drift = self.num_computed_tokens[req_indices_gpu].to(
                torch.int64
            ) - computed_token_tensor_cpu[req_indices_gpu]
            target = self.mrope_positions if self.uses_mrope else self.xdrope_positions
            target.gpu[:, :total_num_scheduled_tokens] += drift

        use_spec_decode = len(scheduler_output.scheduled_spec_decode_tokens) > 0
        if not use_spec_decode:
            # NOTE(woosuk): Due to chunked prefills, the batch may contain
            # partial requests. While we should not sample any token
            # from these partial requests, we do so for simplicity.
            # We will ignore the sampled tokens from the partial requests.
            # TODO: Support prompt logprobs.
            spec_decode_metadata = None
            num_draft_tokens = None
            num_sampled_tokens = np.ones(num_reqs, dtype=np.int32)
            logits_indices = self.query_start_loc.gpu[1 : num_reqs + 1] - 1
            if (
                self.engram_enabled
                and self.use_async_scheduling
                and self.speculative_config is not None
            ):
                self.num_decode_draft_tokens.gpu[:num_reqs].fill_(-1)
        else:
            # Get the number of draft tokens for each request.
            # Iterate over the dictionary rather than all requests since not all
            # requests have draft tokens.
            num_draft_tokens = np.zeros(num_reqs, dtype=np.int32)
            # For chunked prefills, use -1 as mask rather than 0, as guided
            # decoding may rollback speculative tokens.
            new_schedule_reqs = [x.req_id for x in scheduler_output.scheduled_new_reqs]
            num_decode_draft_tokens = np.full(num_reqs, -1, dtype=np.int32)
            for (
                req_id,
                draft_token_ids,
            ) in scheduler_output.scheduled_spec_decode_tokens.items():
                req_idx = self.input_batch.req_id_to_index[req_id]
                draft_len = len(draft_token_ids)
                num_draft_tokens[req_idx] = draft_len
                if (self.is_kv_consumer and req_id in new_schedule_reqs) or \
                   (self.input_batch.num_computed_tokens_cpu[req_idx] >= \
                    self.input_batch.num_prompt_tokens[req_idx]):
                    num_decode_draft_tokens[req_idx] = draft_len
                else:
                    num_decode_draft_tokens[req_idx] = -1

            spec_decode_metadata = self._calc_spec_decode_metadata(
                num_draft_tokens,
                cu_num_tokens,
            )
            logits_indices = spec_decode_metadata.logits_indices
            num_sampled_tokens = num_draft_tokens + 1

            # For DECODE only cuda graph of some attention backends (e.g., GDN).
            self.num_decode_draft_tokens.np[:num_reqs] = num_decode_draft_tokens
            self.num_decode_draft_tokens.np[num_reqs:].fill(-1)
            self.num_decode_draft_tokens.copy_to_gpu()
        self.logits_indices = logits_indices

        # Hot-Swap lora model
        if self.lora_config:
            assert np.sum(num_sampled_tokens) <= self.vllm_config.scheduler_config.max_num_batched_tokens
            self.set_active_loras(self.input_batch, num_scheduled_tokens, num_sampled_tokens)
        if lmhead_tp_enable():
            max_num_reqs_across_dp = self.max_num_reqs * self.uniform_decode_query_len
            logits_indices = nn.functional.pad(logits_indices, (0, max_num_reqs_across_dp - logits_indices.shape[0]))

        if self.engram_enabled:
            self._prepare_engram_history(
                num_reqs,
                total_num_scheduled_tokens,
                compute_starts[:num_reqs],
                prev_positions_gpu,
            )

        return (
            logits_indices,
            spec_decode_metadata,
            total_num_scheduled_tokens,
        )

    def _prepare_engram_history(
        self,
        num_reqs: int,
        num_tokens: int,
        chunk_starts: np.ndarray,
        prev_positions_gpu: torch.Tensor | None = None,
    ) -> None:
        """Stage lookback state and arm the post-forward history commit."""
        token_buffer = self.engram_lookback_token_ids
        dead_buffer = self.engram_lookback_dead_mask
        current_dead_buffer = self.engram_current_dead_mask
        assert (
            token_buffer is not None
            and dead_buffer is not None
            and current_dead_buffer is not None
        )
        if num_tokens > current_dead_buffer.np.shape[0]:
            raise RuntimeError(
                "Engram current-token mask capacity is smaller than the execution "
                f"batch: {current_dead_buffer.np.shape[0]} < {num_tokens}"
            )
        async_scheduling = getattr(self, "use_async_scheduling", False)
        async_spec_decode = (
            async_scheduling and getattr(self, "speculative_config", None) is not None
        )
        reuse_previous = np.zeros(num_reqs, dtype=np.bool_)
        if async_scheduling:
            history_end_positions = self._engram_history_end_positions
            staged_chunk_starts = self._engram_chunk_starts
            assert (
                history_end_positions is not None
                and staged_chunk_starts is not None
            )
            staged_chunk_starts[:num_reqs] = chunk_starts
            if self.input_batch.prev_req_id_to_index and not async_spec_decode:
                row_map_np = self.prev_positions.np[:num_reqs]
                mapped = row_map_np >= 0
                safe_rows = np.where(mapped, row_map_np, 0)
                reuse_previous = mapped & (
                    history_end_positions[safe_rows] == chunk_starts
                )

        row_map_np = self.prev_positions.np[:num_reqs] if async_scheduling else None
        if async_spec_decode:
            # The host sequence lengths are optimistic under async speculative
            # decoding. Only genuinely new rows may be reconstructed from host
            # request state; mapped rows are validated against device positions
            # below and fail closed to a dead history if they were rewound.
            assert row_map_np is not None
            if not self.input_batch.prev_req_id_to_index:
                row_map_np = np.full(num_reqs, -1, dtype=np.int32)
            fallback_rows = np.flatnonzero(row_map_np < 0)
        else:
            fallback_rows = np.flatnonzero(~reuse_previous)

        if fallback_rows.size:
            from vllm_ascend.models.deepseek_v41.engram_hash import (
                EngramTokenSequence,
                build_lookback_token_ids,
            )

            config = self.model_config.hf_config
            image_token_id = int(config.image_token_id)
            image_pad_token_id = int(
                getattr(config, "image_pad_token_id", image_token_id + 1)
            )
            if async_spec_decode:
                token_buffer.np[:num_reqs].fill(-1)
                dead_buffer.np[:num_reqs].fill(True)
            histories = []
            image_spans = []
            for row in fallback_rows:
                req_id = self.input_batch.req_ids[row]
                request = self.requests[req_id]
                if request.prompt_token_ids is None:
                    logger.error(
                        "FOR-ENGRAM request has prompt embeddings without original "
                        "token IDs: request_id=%s",
                        req_id,
                    )
                    raise ValueError(
                        "Engram requires original token IDs alongside prompt embeddings"
                    )
                histories.append(
                    EngramTokenSequence(
                        request.prompt_token_ids,
                        request.output_token_ids,
                    )
                )
                image_spans.append(
                    [
                        (feature.mm_position.offset, feature.mm_position.length)
                        for feature in (request.mm_features or ())
                    ]
                )

            staged_tokens, staged_dead = build_lookback_token_ids(
                histories,
                np.asarray(chunk_starts)[fallback_rows],
                self.engram_lookback_depth,
                image_token_id,
                image_pad_token_id,
                image_spans=image_spans,
            )
            token_buffer.np[fallback_rows] = staged_tokens
            dead_buffer.np[fallback_rows] = staged_dead
            token_buffer.copy_to_gpu(num_reqs)
            dead_buffer.copy_to_gpu(num_reqs)

        if async_scheduling:
            # Ordinary async decode replaces CPU placeholders from the previous
            # sample directly on device in _prepare_input_ids(). The real token
            # is therefore authoritative and must not inherit the CPU barrier.
            if async_spec_decode:
                current_dead_buffer.gpu[:num_tokens].copy_(
                    self.input_ids.gpu[:num_tokens] == PLACEHOLDER_TOKEN_ID
                )
            else:
                current_dead_buffer.gpu[:num_tokens].fill_(False)
        else:
            np.equal(
                self.input_ids.cpu[:num_tokens].numpy(),
                PLACEHOLDER_TOKEN_ID,
                out=current_dead_buffer.np[:num_tokens],
            )
            current_dead_buffer.copy_to_gpu(num_tokens)

        history_token_buffer = self.engram_history_token_ids
        history_dead_buffer = self.engram_history_dead_mask
        if async_scheduling:
            assert (
                history_token_buffer is not None
                and history_dead_buffer is not None
            )
        if async_spec_decode:
            assert row_map_np is not None
            assert history_token_buffer is not None
            assert history_dead_buffer is not None
            history_end_positions_gpu = self._engram_history_end_positions_gpu
            assert history_end_positions_gpu is not None
            if prev_positions_gpu is None:
                if np.any(row_map_np >= 0):
                    raise RuntimeError(
                        "Async speculative Engram history requires the staged "
                        "previous-row map"
                    )
            else:
                row_map = prev_positions_gpu[:num_reqs]
                safe_rows = row_map.clamp_min(0).long()
                previous_tokens = history_token_buffer.gpu.index_select(0, safe_rows)
                previous_dead = history_dead_buffer.gpu.index_select(0, safe_rows)
                previous_ends = history_end_positions_gpu.index_select(0, safe_rows)
                use_previous = (
                    (row_map >= 0)
                    & (previous_ends == self.num_computed_tokens[:num_reqs])
                ).unsqueeze(1)

                # When every row is mapped, avoid the steady-state host upload.
                # A position mismatch is a rewind/recompute and must not expose
                # stale future tokens to the Engram hash.
                if not fallback_rows.size:
                    token_buffer.gpu[:num_reqs].fill_(-1)
                    dead_buffer.gpu[:num_reqs].fill_(True)
                token_buffer.gpu[:num_reqs].copy_(
                    torch.where(
                        use_previous,
                        previous_tokens,
                        token_buffer.gpu[:num_reqs],
                    )
                )
                dead_buffer.gpu[:num_reqs].copy_(
                    torch.where(
                        use_previous,
                        previous_dead,
                        dead_buffer.gpu[:num_reqs],
                    )
                )
        elif np.any(reuse_previous):
            assert history_token_buffer is not None
            assert history_dead_buffer is not None
            # A row is reusable only when the previous device history ends
            # exactly where this chunk starts. This rejects stale future state
            # after scheduler rewind/recompute while preserving reorder support.
            if prev_positions_gpu is None:
                raise RuntimeError(
                    "Reusable Engram history requires the staged previous-row map"
                )
            row_map = prev_positions_gpu
            safe_rows = row_map.clamp_min(0).long()
            previous_tokens = history_token_buffer.gpu.index_select(0, safe_rows)
            previous_dead = history_dead_buffer.gpu.index_select(0, safe_rows)
            if np.all(reuse_previous):
                token_buffer.gpu[:num_reqs].copy_(previous_tokens)
                dead_buffer.gpu[:num_reqs].copy_(previous_dead)
            else:
                use_previous = (
                    torch.from_numpy(reuse_previous)
                    .to(device=row_map.device, non_blocking=True)
                    .unsqueeze(1)
                )
                token_buffer.gpu[:num_reqs].copy_(
                    torch.where(
                        use_previous,
                        previous_tokens,
                        token_buffer.gpu[:num_reqs],
                    )
                )
                dead_buffer.gpu[:num_reqs].copy_(
                    torch.where(
                        use_previous,
                        previous_dead,
                        dead_buffer.gpu[:num_reqs],
                    )
                )

        # Commit only after the real model forward and Engram release succeed.
        # Dummy graph runs clear this flag and failed forwards never advance it.
        # DSpark must wait for rejection sampling and commits through
        # _update_states_after_model_execute instead.
        self._engram_history_advance_pending = (
            async_scheduling and not async_spec_decode
        )
        self._engram_num_reqs = num_reqs
        self._engram_num_tokens = num_tokens

    def _advance_engram_history(self, num_reqs: int) -> None:
        """Commit current device tokens for the next scheduler iteration."""
        token_buffer = self.engram_lookback_token_ids
        dead_buffer = self.engram_lookback_dead_mask
        current_dead_buffer = self.engram_current_dead_mask
        history_token_buffer = self.engram_history_token_ids
        history_dead_buffer = self.engram_history_dead_mask
        history_end_positions = self._engram_history_end_positions
        chunk_starts = self._engram_chunk_starts
        assert (
            token_buffer is not None
            and dead_buffer is not None
            and current_dead_buffer is not None
            and history_token_buffer is not None
            and history_dead_buffer is not None
            and history_end_positions is not None
            and chunk_starts is not None
        )

        starts = self.query_start_loc.np[: num_reqs + 1]
        counts = np.diff(starts)
        image_token_id = int(self.model_config.hf_config.image_token_id)
        image_pad_token_id = int(
            getattr(
                self.model_config.hf_config,
                "image_pad_token_id",
                image_token_id + 1,
            )
        )
        history_tokens = history_token_buffer.gpu[:num_reqs]
        history_dead = history_dead_buffer.gpu[:num_reqs]
        lookback_tokens = token_buffer.gpu[:num_reqs]
        lookback_dead = dead_buffer.gpu[:num_reqs]

        if np.all(counts == 1):
            current_ids = self.input_ids.gpu[:num_reqs]
            current_dead = (
                (current_ids < 0)
                | (current_ids == image_token_id)
                | (current_ids == image_pad_token_id)
                | current_dead_buffer.gpu[:num_reqs]
            )
            if self.engram_lookback_depth > 1:
                history_tokens[:, 1:].copy_(lookback_tokens[:, :-1])
                history_dead[:, 1:].copy_(lookback_dead[:, :-1])
            history_tokens[:, 0].copy_(current_ids)
            history_dead[:, 0].copy_(current_dead)
            history_end_positions[:num_reqs] = chunk_starts[:num_reqs] + counts
            return

        # Prefill and mixed batches stay eager. Handle their variable chunks
        # row by row while keeping every token and history update on device.
        for row, (start, end) in enumerate(zip(starts[:-1], starts[1:], strict=True)):
            start = int(start)
            end = int(end)
            take = min(end - start, self.engram_lookback_depth)
            current_ids = self.input_ids.gpu[start:end].flip(0)[:take]
            current_dead = (
                (current_ids < 0)
                | (current_ids == image_token_id)
                | (current_ids == image_pad_token_id)
                | current_dead_buffer.gpu[start:end].flip(0)[:take]
            )
            history_tokens[row, :take].copy_(current_ids)
            history_dead[row, :take].copy_(current_dead)
            if take < self.engram_lookback_depth:
                remaining = self.engram_lookback_depth - take
                history_tokens[row, take:].copy_(lookback_tokens[row, :remaining])
                history_dead[row, take:].copy_(lookback_dead[row, :remaining])
        history_end_positions[:num_reqs] = chunk_starts[:num_reqs] + counts

    def _commit_engram_speculative_history(
        self,
        output_token_ids: torch.Tensor,
        scheduler_output: "SchedulerOutput",
    ) -> None:
        """Commit only target inputs accepted by speculative verification.

        Recipes advances request history after verification with the seed input
        plus accepted draft inputs. ``output_token_ids`` represents the same
        quantity as a padded valid prefix, so its valid-token count is the
        commit length for speculative rows. Prefill/non-spec rows still commit
        their complete query and share the same device history update.
        """
        num_reqs = self._engram_num_reqs
        if num_reqs == 0:
            return
        if output_token_ids.ndim == 1:
            output_token_ids = output_token_ids.unsqueeze(1)
        if output_token_ids.shape[0] < num_reqs:
            raise RuntimeError(
                "Engram sampled-token rows are smaller than the staged batch: "
                f"{output_token_ids.shape[0]} < {num_reqs}"
            )

        sampled = output_token_ids[:num_reqs]
        valid = sampled >= 0
        vocab_size = getattr(self.input_batch, "vocab_size", None)
        if vocab_size is not None:
            valid &= sampled < vocab_size
        accepted_counts = valid.sum(dim=1, dtype=torch.int64)

        num_scheduled_tokens = getattr(self, "num_scheduled_tokens", None)
        if num_scheduled_tokens is not None:
            query_counts = num_scheduled_tokens.gpu[:num_reqs].to(torch.int64)
        else:
            starts = self.query_start_loc.np[: num_reqs + 1]
            query_counts_np = np.diff(starts).astype(np.int64, copy=False)
            query_counts = torch.from_numpy(query_counts_np).to(
                device=sampled.device,
                non_blocking=True,
            )

        num_decode_draft_tokens = getattr(self, "num_decode_draft_tokens", None)
        if num_decode_draft_tokens is not None:
            speculative_rows = num_decode_draft_tokens.gpu[:num_reqs] >= 0
        else:
            scheduled_spec_tokens = getattr(
                scheduler_output,
                "scheduled_spec_decode_tokens",
                {},
            )
            speculative_rows = torch.tensor(
                [
                    req_id in scheduled_spec_tokens
                    for req_id in self.input_batch.req_ids[:num_reqs]
                ],
                dtype=torch.bool,
                device=sampled.device,
            )
        commit_counts = torch.where(
            speculative_rows,
            accepted_counts,
            query_counts,
        ).clamp_min_(0)
        commit_counts = torch.minimum(commit_counts, query_counts)

        self._advance_engram_history_with_counts(num_reqs, commit_counts)
        if output_token_ids.device.type != "cpu":
            output_token_ids.record_stream(torch.npu.current_stream())
        if self._engram_history_commit_event is None:
            self._engram_history_commit_event = torch.npu.Event()
        self._engram_history_commit_event.record()
        self._engram_history_commit_pending = True

    def _advance_engram_history_with_counts(
        self,
        num_reqs: int,
        commit_counts: torch.Tensor,
    ) -> None:
        """Advance packed Engram rows by device-resident accepted counts."""
        token_buffer = self.engram_lookback_token_ids
        dead_buffer = self.engram_lookback_dead_mask
        current_dead_buffer = self.engram_current_dead_mask
        history_token_buffer = self.engram_history_token_ids
        history_dead_buffer = self.engram_history_dead_mask
        history_end_positions = self._engram_history_end_positions_gpu
        assert (
            token_buffer is not None
            and dead_buffer is not None
            and current_dead_buffer is not None
            and history_token_buffer is not None
            and history_dead_buffer is not None
            and history_end_positions is not None
        )

        input_ids = self.input_ids.gpu
        device = input_ids.device
        commit_counts = commit_counts[:num_reqs].to(
            device=device,
            dtype=torch.int64,
            non_blocking=True,
        )
        offsets = getattr(self, "_engram_history_offsets_gpu", None)
        if offsets is None:
            offsets = torch.arange(
                self.engram_lookback_depth,
                dtype=torch.int64,
                device=device,
            )
        offsets = offsets.unsqueeze(0)
        image_token_id = int(self.model_config.hf_config.image_token_id)
        image_pad_token_id = int(
            getattr(
                self.model_config.hf_config,
                "image_pad_token_id",
                image_token_id + 1,
            )
        )

        query_starts = self.query_start_loc.gpu[:num_reqs].to(torch.int64)
        query_ends = self.query_start_loc.gpu[1 : num_reqs + 1].to(torch.int64)
        query_counts = (query_ends - query_starts).clamp_min_(0)
        commit_counts = torch.minimum(commit_counts, query_counts)

        # Convert newest-first history columns into packed input indices. A
        # zero-length row gathers a harmless fixed-buffer value and selects only
        # prior history, so this remains fully device-side without a host branch.
        current_relative = (
            commit_counts.unsqueeze(1) - 1 - offsets
        ).clamp_min_(0)
        current_relative = torch.minimum(
            current_relative,
            (query_counts.unsqueeze(1) - 1).clamp_min_(0),
        )
        current_indices = (query_starts.unsqueeze(1) + current_relative).clamp_max_(
            self._engram_num_tokens - 1
        )
        current_ids = input_ids.index_select(0, current_indices.flatten()).view(
            num_reqs,
            self.engram_lookback_depth,
        )
        current_dead = current_dead_buffer.gpu.index_select(
            0,
            current_indices.flatten(),
        ).view(num_reqs, self.engram_lookback_depth)
        current_dead = (
            current_dead
            | (current_ids < 0)
            | (current_ids == image_token_id)
            | (current_ids == image_pad_token_id)
        )

        prior_indices = (offsets - commit_counts.unsqueeze(1)).clamp_(
            min=0,
            max=self.engram_lookback_depth - 1,
        )
        prior_ids = token_buffer.gpu[:num_reqs].gather(1, prior_indices)
        prior_dead = dead_buffer.gpu[:num_reqs].gather(1, prior_indices)
        use_current = offsets < commit_counts.unsqueeze(1)
        history_token_buffer.gpu[:num_reqs].copy_(
            torch.where(use_current, current_ids, prior_ids)
        )
        history_dead_buffer.gpu[:num_reqs].copy_(
            torch.where(use_current, current_dead, prior_dead)
        )
        history_end_positions[:num_reqs].copy_(
            self.num_computed_tokens[:num_reqs].to(torch.int64) + commit_counts
        )

    def _prepare_dummy_engram_history(
        self,
        num_reqs: int,
        num_scheduled_tokens: np.ndarray,
        num_tokens_padded: int,
    ) -> None:
        token_buffer = self.engram_lookback_token_ids
        dead_buffer = self.engram_lookback_dead_mask
        current_dead_buffer = self.engram_current_dead_mask
        assert (
            token_buffer is not None
            and dead_buffer is not None
            and current_dead_buffer is not None
        )
        token_buffer.np[:num_reqs].fill(-1)
        dead_buffer.np[:num_reqs].fill(True)
        token_buffer.copy_to_gpu(num_reqs)
        dead_buffer.copy_to_gpu(num_reqs)
        current_dead_buffer.np[:num_tokens_padded].fill(False)
        current_dead_buffer.copy_to_gpu(num_tokens_padded)
        self.query_start_loc.np[0] = 0
        self.query_start_loc.np[1 : num_reqs + 1] = np.cumsum(
            num_scheduled_tokens[:num_reqs],
            dtype=np.int32,
        )
        # Dummy/capture runs must stage the same device request mappings as
        # real batches; Python query boundaries are never read by FULL replay.
        counts = num_scheduled_tokens[:num_reqs]
        real_tokens = int(counts.sum())
        self.req_indices.np[:num_tokens_padded].fill(0)
        self.query_pos.np[:num_tokens_padded].fill(0)
        self.req_indices.np[:real_tokens] = np.repeat(np.arange(num_reqs), counts)
        self.query_pos.np[:real_tokens] = (
            np.arange(real_tokens) - np.repeat(self.query_start_loc.np[:num_reqs], counts)
        )
        self.req_indices.copy_to_gpu(num_tokens_padded)
        self.query_pos.copy_to_gpu(num_tokens_padded)
        current_dead_buffer.gpu[real_tokens:num_tokens_padded].fill_(True)
        self.input_ids.gpu[:num_tokens_padded].zero_()
        self._engram_history_advance_pending = False
        self._engram_num_reqs = num_reqs
        self._engram_num_tokens = real_tokens

    def _build_attn_state(self, num_reqs, num_scheduled_tokens, num_valid_tokens):
        if np.all(self.input_batch.num_computed_tokens_cpu[:num_reqs] == 0):
            attn_state = AscendAttentionState.PrefillNoCache
        # We assume it is the decode stage, where prefill occurs but only one token is not hit in cache.
        elif np.all(num_scheduled_tokens == 1):
            attn_state = AscendAttentionState.DecodeOnly
            if self.speculative_config and self.speculative_config.method == "mtp":
                # SpecDecoding now supports seq_len=1 and seq_len=2
                # In Prefilling Decoding Disaggregation scenario, SpecDecoding need to supports seq_len=1
                attn_state = AscendAttentionState.SpecDecoding
        # Speculative decoding.
        elif np.all(num_valid_tokens == 1):
            if self.speculative_config:
                attn_state = AscendAttentionState.SpecDecoding
            else:
                attn_state = AscendAttentionState.ChunkedPrefill
        # splitfuse
        elif self.scheduler_config.enable_chunked_prefill:
            attn_state = AscendAttentionState.ChunkedPrefill
        else:
            attn_state = AscendAttentionState.PrefillCacheHit

        if attn_state == AscendAttentionState.SpecDecoding and self.speculative_config.method != "mtp":
            self.attn_state = AscendAttentionState.ChunkedPrefill  # type: ignore
        else:
            self.attn_state = attn_state  # type: ignore

        return attn_state

    def _sanitize_placeholder_input_ids_for_forward(
        self,
        scheduler_output: "SchedulerOutput",
        num_forward_tokens: int,
    ) -> None:
        scheduled_spec_tokens = scheduler_output.scheduled_spec_decode_tokens
        if not scheduled_spec_tokens:
            return
        if not any(
            PLACEHOLDER_TOKEN_ID in token_ids
            for token_ids in scheduled_spec_tokens.values()
        ):
            return

        input_ids = self.input_ids.gpu[:num_forward_tokens]
        input_ids.masked_fill_(input_ids == PLACEHOLDER_TOKEN_ID, 0)

    def _copy_pinned_np_to_device(
        self, arr: np.ndarray, *, dtype: torch.dtype
    ) -> torch.Tensor:
        """Async H2D copy of a host numpy array with a retained pinned source.

        The pinned source must outlive the DMA, otherwise the pinned allocator
        can hand its storage to another tensor while the copy is still reading.
        """
        pinned = torch.from_numpy(arr).to(dtype).pin_memory()
        device_tensor = pinned.to(self.device, non_blocking=True)
        if self.device.type == "cpu":
            return device_tensor
        pending = self._pending_pinned_h2d_copies
        while pending and pending[0][1].query():
            pending.popleft()
        copy_done = torch.npu.Event()
        copy_done.record(torch.npu.current_stream())
        pending.append((pinned, copy_done))
        return device_tensor

    def _copy_spec_decode_metadata_to_device(
        self, cpu_metadata: tuple[torch.Tensor, ...]
    ) -> tuple[torch.Tensor, ...]:
        device_metadata = tuple(
            value.to(self.device, non_blocking=True) for value in cpu_metadata
        )
        if self.device.type == "cpu":
            return device_metadata

        pending_copies = self._pending_spec_decode_metadata_copies
        while pending_copies and pending_copies[0][1].query():
            pending_copies.popleft()
        copy_done = torch.npu.Event()
        copy_done.record(torch.npu.current_stream())
        pending_copies.append((cpu_metadata, copy_done))
        return device_metadata

    def _calc_spec_decode_metadata(
        self,
        num_draft_tokens: np.ndarray,
        cu_num_scheduled_tokens: np.ndarray,
    ) -> SpecDecodeMetadata:
        # Inputs:
        # cu_num_scheduled_tokens:  [  4, 104, 107, 207, 209]
        # num_draft_tokens:         [  3,   0,   2,   0,   1]
        # Outputs:
        # cu_num_draft_tokens:      [  3,   3,   5,   5,   6]
        # logits_indices:           [  0,   1,   2,   3, 103, 104, 105, 106,
        #                            206, 207, 208]
        # target_logits_indices:    [  0,   1,   2,   5,   6,   9]
        # bonus_logits_indices:     [  3,   4,   7,   8,  10]

        if len(num_draft_tokens) == 1:
            num_drafts = int(num_draft_tokens[0])
            num_scheduled = int(cu_num_scheduled_tokens[0])
            if num_drafts > 0 and num_scheduled == num_drafts + 1:
                cache = getattr(self, "_single_req_spec_metadata", None)
                if cache is None:
                    cache = self._single_req_spec_metadata = {}
                metadata = cache.get(num_drafts)
                if metadata is None:
                    device = self.input_ids.gpu.device
                    metadata = (
                        torch.tensor([num_drafts], dtype=torch.int32, device=device),
                        torch.tensor([num_scheduled], dtype=torch.int32, device=device),
                        torch.arange(num_scheduled, dtype=torch.int32, device=device),
                        torch.arange(num_drafts, dtype=torch.int64, device=device),
                        torch.tensor([num_drafts], dtype=torch.int32, device=device),
                    )
                    cache[num_drafts] = metadata
                (
                    cu_num_draft_tokens,
                    cu_num_sampled_tokens,
                    logits_indices,
                    target_logits_indices,
                    bonus_logits_indices,
                ) = metadata
                # Snapshot before _sanitize_placeholder_input_ids_for_forward
                # replaces speculative placeholders in the input buffer.
                draft_token_ids = self.input_ids.gpu[1:num_scheduled].clone()
                spec_metadata = SpecDecodeMetadata(
                    draft_token_ids=draft_token_ids,
                    num_draft_tokens=[num_drafts],
                    cu_num_draft_tokens=cu_num_draft_tokens,
                    cu_num_sampled_tokens=cu_num_sampled_tokens,
                    target_logits_indices=target_logits_indices,
                    bonus_logits_indices=bonus_logits_indices,
                    logits_indices=logits_indices,
                )
                # The one-request layout is [draft logits..., bonus logits].
                # Preserve that proof for the sampler without reading device
                # indices back to the host on the decode path.
                spec_metadata.single_request_contiguous_logits = True
                return spec_metadata

        # Compute the logits indices.
        # [4, 1, 3, 1, 2]
        num_sampled_tokens = num_draft_tokens + 1
        # Step 1.
        # cu_num_sampled_tokens: [4, 5, 8, 9, 11]
        # _arange_scratch[:11]: [0, 1, 2, 3, 0, 0, 1, 2, 0, 0, 1]
        cu_num_sampled_tokens = self._get_cumsum_and_arange(
            num_sampled_tokens, self._arange_scratch, cumsum_dtype=np.int32
        )
        # Step 2. [0, 0, 0, 0, 103, 104, 104, 104, 206, 207, 207]
        logits_indices = np.repeat(cu_num_scheduled_tokens - num_sampled_tokens, num_sampled_tokens)
        # Step 3. [0, 1, 2, 3, 103, 104, 105, 106, 206, 207, 208]
        logits_indices += self._arange_scratch[: cu_num_sampled_tokens[-1]]

        # Compute the bonus logits indices.
        bonus_logits_indices = cu_num_sampled_tokens - 1

        # Compute the draft logits indices.
        # [3, 3, 5, 5, 6]
        cu_num_draft_tokens = np.cumsum(num_draft_tokens, dtype=np.int32)
        total_num_draft_tokens = cu_num_draft_tokens[-1]
        # [0, 0, 0, 3, 3, 5]
        cumsums_offsets = np.repeat(cu_num_draft_tokens - num_draft_tokens, num_draft_tokens)
        # [0, 1, 2, 0, 1, 0]
        arange = self.arange_np[:total_num_draft_tokens] - cumsums_offsets
        # [0, 0, 0, 5, 5, 9]
        target_logits_indices = np.repeat(cu_num_sampled_tokens - num_sampled_tokens, num_draft_tokens)
        # [0, 1, 2, 5, 6, 9]
        target_logits_indices += arange

        cpu_metadata = tuple(
            torch.from_numpy(value).pin_memory()
            for value in (
                cu_num_draft_tokens,
                cu_num_sampled_tokens,
                logits_indices,
                target_logits_indices,
                bonus_logits_indices,
            )
        )
        (
            cu_num_draft_tokens,
            cu_num_sampled_tokens,
            logits_indices,
            target_logits_indices,
            bonus_logits_indices,
        ) = self._copy_spec_decode_metadata_to_device(cpu_metadata)

        # Compute the draft token ids.
        # draft_token_indices:      [  1,   2,   3, 105, 106, 208]
        draft_token_ids = self.input_ids.gpu[logits_indices]
        draft_token_ids = draft_token_ids[target_logits_indices + 1]
        return SpecDecodeMetadata(
            draft_token_ids=draft_token_ids,
            num_draft_tokens=num_draft_tokens.tolist(),
            cu_num_draft_tokens=cu_num_draft_tokens,
            cu_num_sampled_tokens=cu_num_sampled_tokens,
            target_logits_indices=target_logits_indices,
            bonus_logits_indices=bonus_logits_indices,
            logits_indices=logits_indices,
        )

    def _correct_optimistic_seq_lens_cpu(self, num_reqs: int) -> None:
        """Correct ``optimistic_seq_lens_cpu`` for async spec-decode drift.

        The valid-sampled-token counts that drive the correction are copied
        device->host on a side stream at the end of the *previous* step (see
        :meth:`_copy_valid_sampled_token_count`). The host buffer must not be
        read until that copy has completed, otherwise the correction consumes
        stale counts and corrupts the CPU seq_lens. Callers that still build
        metadata from optimistic CPU seq_lens need this correction before
        attention metadata construction.

        This wait is required for CPU-dependent consumers. A previous-step
        copy is not guaranteed to have completed when the host reaches here.
        """
        assert self.valid_sampled_token_count_event is not None
        assert self.valid_sampled_token_count_cpu is not None
        self._wait_for_valid_sampled_token_count()
        correct_optimistic_seq_lens_cpu(
            self.optimistic_seq_lens_cpu.numpy(),
            self.prev_positions.np,
            self.prev_num_draft_tokens.np,
            self.valid_sampled_token_count_cpu.numpy(),
            num_reqs,
        )

    def _wait_for_valid_sampled_token_count(self) -> None:
        # Deferred request-state correction and the V4.1 CPU length mirror
        # consume the same D2H generation. One host fence covers both reads.
        reuse_ready = getattr(self, "_low_latency_tp_host_opt", False)
        if not reuse_ready or not self._valid_sampled_token_count_cpu_ready:
            assert self.valid_sampled_token_count_event is not None
            self.valid_sampled_token_count_event.synchronize()
            if reuse_ready:
                self._valid_sampled_token_count_cpu_ready = True

    def _get_valid_sampled_token_count(self) -> list[int]:
        prev_sampled_token_ids = self.input_batch.prev_sampled_token_ids
        if self.valid_sampled_token_count_event is None or prev_sampled_token_ids is None:
            return []
        assert self.valid_sampled_token_count_cpu is not None
        self._wait_for_valid_sampled_token_count()
        return self.valid_sampled_token_count_cpu[:prev_sampled_token_ids.shape[0]].tolist()

    def _finish_pending_dsv41_seq_lens_correction(self) -> None:
        """Complete the V4.1 CPU mirror update at the async output boundary."""
        if not self._pending_dsv41_seq_lens_correction:
            return
        # Device-count DSpark never issues this D2H copy. Its CPU execution
        # counters remain scheduler-provided upper bounds for decode rows.
        if self._uses_device_accepted_counts():
            self._pending_dsv41_seq_lens_correction = False
            return
        try:
            self._correct_optimistic_seq_lens_cpu(self.input_batch.num_reqs)
        finally:
            self._pending_dsv41_seq_lens_correction = False

    def _copy_valid_sampled_token_count(
        self, next_token_ids: torch.Tensor, valid_sampled_tokens_count: torch.Tensor
    ) -> None:
        if self._uses_device_accepted_counts():
            # The next input kernel uses this tensor in previous-batch order.
            # The standard async model output already delivers sampled tokens
            # to EngineCore; a second D2H copy/host callback is unnecessary.
            self.valid_sampled_token_count_gpu = valid_sampled_tokens_count
            self.input_batch.prev_sampled_token_ids = next_token_ids.unsqueeze(1)
            return

        if self.valid_sampled_token_count_event is None:
            return
        # Event.record() below reuses the event for a new copy; an earlier
        # completed generation must never satisfy a later host read.
        self._valid_sampled_token_count_cpu_ready = False

        # Initialize a new stream to overlap the copy operation with
        # prepare_input of draft model.
        default_stream = torch.npu.current_stream()
        with torch.npu.stream(self.valid_sampled_token_count_copy_stream):
            self.valid_sampled_token_count_copy_stream.wait_stream(default_stream)
            counts = valid_sampled_tokens_count
            counts_cpu = self.valid_sampled_token_count_cpu
            assert counts_cpu is not None
            counts_cpu[: counts.shape[0]].copy_(counts, non_blocking=True)
            self.valid_sampled_token_count_event.record()

        if self.use_async_spec_decode:
            # Stash for GPU-side correction in _prepare_inputs.
            self.valid_sampled_token_count_gpu = valid_sampled_tokens_count # type: ignore[no-redef]
        self.input_batch.prev_sampled_token_ids = next_token_ids.unsqueeze(1)

    def propose_draft_token_ids(
        self,
        valid_sampled_token_ids: torch.Tensor | list[list[int]],
        sampling_metadata: SamplingMetadata,
        scheduler_output: "SchedulerOutput",
        spec_decode_metadata: SpecDecodeMetadata,
        spec_decode_common_attn_metadata: AscendCommonAttentionMetadata,
        positions: torch.Tensor,
        num_scheduled_tokens: int,
        hidden_states: torch.Tensor,
        aux_hidden_states: torch.Tensor = None,
        sample_hidden_states: torch.Tensor = None,
        target_model_batch_desc: BatchDescriptor = None,
    ) -> list[list[int]] | None:
        self._log_propose_draft_token_ids_entry(spec_decode_metadata, num_scheduled_tokens)

        # Reset cached draft probs from the previous step so that stale data
        # is never used when the drafter does not produce fresh probabilities.
        self._draft_probs = None
        self._draft_prob_req_ids = None

        if not self.drafter:
            # Speculative decoding is not enabled.
            draft_token_ids = None
        elif isinstance(self.drafter, AscendNgramProposer):
            draft_token_ids = self.drafter.propose(
                scheduler_output.num_spec_tokens_to_schedule,
                valid_sampled_token_ids,
                self.input_batch.num_tokens_no_spec,
                self.input_batch.token_ids_cpu,
            )
        elif isinstance(self.drafter, AscendSuffixDecodingProposer):
            draft_token_ids = self.drafter.propose(
                num_speculative_tokens=scheduler_output.num_spec_tokens_to_schedule,
                sampled_token_ids=valid_sampled_token_ids,
            )
        elif isinstance(self.drafter, AscendNgramProposerNPU):
            batch_size = min(self.input_batch.num_reqs,
                             self.token_ids_gpu_tensor.shape[0])
            vocab_size = self.model_config.get_vocab_size()
            (next_token_ids, draft_token_ids,
             num_valid_draft_tokens, valid_sampled_tokens_count
             ) = triton_ngram_spec_decode(
                self.token_ids_gpu_tensor[:batch_size],       # [B, max_seq_len], in-place
                self.num_tokens_no_spec_gpu[:batch_size],      # [B]
                valid_sampled_token_ids,                       # list[list[int]] or [B, max_new_tokens]
                self.discard_request_mask.gpu[:batch_size],    # [B]
                vocab_size=vocab_size,
                min_n=self.drafter.min_n,
                max_n=self.drafter.max_n,
                k=self.drafter.k,
            )

            # Communicate verified token count to scheduler for async scheduling.
            self._copy_valid_sampled_token_count(
                next_token_ids, valid_sampled_tokens_count
            )

            # save num_valid_draft_tokens for scheduler trim
            self._num_valid_draft_tokens = num_valid_draft_tokens

            # async D2H copy num_valid_draft_tokens
            copy_num_valid_draft_tokens(
                self._num_valid_draft_tokens_cpu,
                self._num_valid_draft_tokens_copy_stream,
                self._num_valid_draft_tokens_event,
                self._num_valid_draft_tokens,
                batch_size,
            )
        elif isinstance(self.drafter, AscendMedusaProposer):
            draft_token_ids = self.drafter.propose(
                # Dynamic SD: forward the scheduled K (equals the configured
                # maximum when the feature is disabled).
                scheduler_output.num_spec_tokens_to_schedule,
                valid_sampled_token_ids,
                sampling_metadata,
                spec_decode_metadata,
                sample_hidden_states,
            )
        elif self.speculative_config.uses_extract_hidden_states():
            # Handle extract_hidden_states method
            assert isinstance(self.drafter, AscendExtractHiddenStatesProposer)
            assert isinstance(valid_sampled_token_ids, torch.Tensor), (
                "sampled_token_ids should be a torch.Tensor for "
                "extract_hidden_states method."
            )
            if not self.use_aux_hidden_state_outputs or aux_hidden_states is None:
                raise ValueError(
                    "aux_hidden_states are required when using `extract_hidden_states`"
                )
            common_attn_metadata = spec_decode_common_attn_metadata
            target_hidden_states = [h[:num_scheduled_tokens] for h in aux_hidden_states]

            draft_token_ids = self.drafter.propose(
                # Dynamic SD: honor the per-step K chosen by the scheduler
                # (equals the configured maximum when the feature is disabled).
                scheduler_output.num_spec_tokens_to_schedule,
                sampled_token_ids=valid_sampled_token_ids,
                target_hidden_states=target_hidden_states,
                common_attn_metadata=common_attn_metadata,
            )
            next_token_ids, valid_sampled_tokens_count = (
                self.drafter.prepare_next_token_ids_padded(
                    valid_sampled_token_ids,
                    self.requests,
                    self.input_batch,
                    self.discard_request_indices.gpu,
                    self.num_discarded_requests,
                )
            )
            self._copy_valid_sampled_token_count(next_token_ids, valid_sampled_tokens_count)
        elif self.speculative_config.use_eagle() or self.speculative_config.uses_draft_model():
            common_attn_metadata = spec_decode_common_attn_metadata
            if self._uses_device_accepted_counts():
                # Preserve the target's host prefill plan, but do not advertise
                # optimistic decode lengths as an exact draft CPU mirror.
                # DSpark subtracts rejected tokens directly from device lengths.
                common_attn_metadata = copy(common_attn_metadata)
                common_attn_metadata.seq_lens_cpu = None
                common_attn_metadata._seq_lens_cpu = None
                common_attn_metadata.num_computed_tokens_cpu = None
                common_attn_metadata._num_computed_tokens_cpu = None
            sampled_token_ids = valid_sampled_token_ids
            prepared_num_rejected_tokens = None

            if self.vllm_config.speculative_config.disable_padded_drafter_batch:
                # When padded-batch is disabled, the sampled_token_ids should be
                # the cpu-side list[list[int]] of valid sampled tokens for each
                # request, with invalid requests having empty lists.
                assert isinstance(sampled_token_ids, list), (
                    "sampled_token_ids should be a python list whenpadded-batch is disabled."
                )
                assert self.drafter is not None
                next_token_ids = self.drafter.prepare_next_token_ids_cpu(
                    sampled_token_ids, self.requests, self.input_batch, scheduler_output.num_scheduled_tokens
                )
            else:
                # When using padded-batch, the sampled_token_ids should be
                # the gpu tensor of sampled tokens for each request, of shape
                # (num_reqs, num_spec_tokens + 1) with rejected tokens having
                # value -1.
                assert isinstance(sampled_token_ids, torch.Tensor), (
                    "sampled_token_ids should be a torch.Tensor whenpadded-batch is enabled."
                )
                assert self.drafter is not None
                if (
                    getattr(self, "_low_latency_tp_host_opt", False)
                    and self.speculative_config.method == "dspark"
                    and self.input_batch.num_reqs == 1
                    and common_attn_metadata.num_reqs == 1
                    and self.num_discarded_requests == 0
                    and spec_decode_metadata is not None
                    and getattr(spec_decode_metadata, "single_request_contiguous_logits", False)
                    and sampled_token_ids.shape == (1, spec_decode_metadata.max_spec_len + 1)
                    and spec_decode_metadata.max_spec_len > 0
                    and (HAS_TRITON or sampled_token_ids.device.type == "cpu")
                ):
                    next_token_ids, valid_sampled_tokens_count, prepared_num_rejected_tokens = (
                        single_request_draft_results(
                            sampled_token_ids, self.input_batch.vocab_size, spec_decode_metadata.max_spec_len
                        )
                    )
                else:
                    next_token_ids, valid_sampled_tokens_count = self.drafter.prepare_next_token_ids_padded(
                        sampled_token_ids,
                        self.requests,
                        self.input_batch,
                        self.discard_request_indices.gpu,
                        self.num_discarded_requests,
                    )
                self._copy_valid_sampled_token_count(next_token_ids, valid_sampled_tokens_count)

            req_scheduled_tokens = scheduler_output.num_scheduled_tokens
            if self.use_dcp:
                long_seq_metadata = self.long_seq_metadata  # type: ignore
                num_prefill_reqs = self.dcp_manager.num_prefill_reqs
                num_decode_reqs = self.dcp_manager.num_decode_reqs
            else:
                long_seq_metadata = None  # type: ignore
                num_prefill_reqs = 0
                num_decode_reqs = 0

            # Let the target override the hidden state fed to the drafter
            # (e.g. DeepSeek V4 MTP needs the pre-hc_head residual). Safe to
            # rebind here: hidden_states was already consumed for sampling
            # above and is not used again in this branch.
            mtp_hidden_states = getattr(
                self.get_model(), "get_mtp_target_hidden_states", lambda: None
            )()
            if self.speculative_config.method == "mtp" and mtp_hidden_states is not None:
                hidden_states = mtp_hidden_states

            num_rejected_tokens_gpu = None
            if spec_decode_metadata is None:
                token_indices_to_sample = None
                # input_ids can be None for multimodal models.
                target_token_ids = self.input_ids.gpu[:num_scheduled_tokens]
                target_positions = self._get_positions(num_scheduled_tokens)
                if self.use_aux_hidden_state_outputs:
                    target_hidden_states = torch.cat([h[:num_scheduled_tokens] for h in aux_hidden_states], dim=-1)
                else:
                    target_hidden_states = hidden_states[:num_scheduled_tokens]
            else:
                if self.vllm_config.speculative_config.disable_padded_drafter_batch:
                    token_indices_to_sample = None
                    assert self.drafter is not None
                    common_attn_metadata, token_indices = self.drafter.prepare_inputs(
                        common_attn_metadata, sampled_token_ids, spec_decode_metadata.num_draft_tokens
                    )
                else:
                    assert self.drafter is not None
                    prepared_kwargs = (
                        {"num_rejected_tokens_gpu": prepared_num_rejected_tokens}
                        if prepared_num_rejected_tokens is not None else {}
                    )
                    common_attn_metadata, token_indices, token_indices_to_sample, num_rejected_tokens_gpu = (
                        self.drafter.prepare_inputs_padded(
                            common_attn_metadata, spec_decode_metadata, valid_sampled_tokens_count,
                            **prepared_kwargs,
                        )
                    )
                if not self.vllm_config.speculative_config.disable_padded_drafter_batch:
                    # prepare_inputs_padded keeps every token in order; the
                    # rejection mask is applied by token_indices_to_sample.
                    num_draft_inputs = token_indices.shape[0]
                    target_token_ids = self.input_ids.gpu[:num_draft_inputs]
                    target_positions = self._get_positions(num_draft_inputs)
                    if self.use_aux_hidden_state_outputs:
                        target_hidden_states = torch.cat(
                            [h[:num_draft_inputs] for h in aux_hidden_states], dim=-1
                        )
                    else:
                        target_hidden_states = hidden_states[:num_draft_inputs]
                else:
                    # The token-id/positions/hidden-state gathers (and the
                    # aux-split concatenation) run in one AutoFuse-compiled
                    # region on the draft->target input-prep critical path.
                    # mrope models pass positions=None and gather their 3D
                    # positions outside.
                    positions_buf = None if self.uses_mrope else self.positions
                    if self.use_aux_hidden_state_outputs:
                        target_token_ids, target_positions, target_hidden_states = gather_target_inputs_aux(
                            self.input_ids.gpu, positions_buf, aux_hidden_states, token_indices
                        )
                    else:
                        target_token_ids, target_positions, target_hidden_states = gather_target_inputs(
                            self.input_ids.gpu, positions_buf, hidden_states, token_indices
                        )
                    if target_positions is None:
                        target_positions = self._get_positions(token_indices)
            assert self.drafter is not None
            # Dynamic SD: pass the scheduled per-step K explicitly, unified with
            # the other proposers (ngram/suffix/medusa/extract) and matching
            # vLLM's ``propose(num_speculative_tokens=...)``. ``_propose`` sets
            # ``self.num_speculative_tokens`` from it, so the model runner no
            # longer mutates the drafter's state here.
            draft_token_ids = self.drafter._propose(
                num_speculative_tokens=scheduler_output.num_spec_tokens_to_schedule,
                target_token_ids=target_token_ids,
                target_positions=target_positions,
                target_hidden_states=target_hidden_states,
                next_token_ids=next_token_ids,
                token_indices_to_sample=token_indices_to_sample,
                common_attn_metadata=common_attn_metadata,
                target_model_batch_desc=target_model_batch_desc,
                sampling_metadata=sampling_metadata,
                req_scheduled_tokens=req_scheduled_tokens,
                long_seq_metadata=long_seq_metadata,
                num_prefill_reqs=num_prefill_reqs,
                num_decode_reqs=num_decode_reqs,
                scheduler_output=scheduler_output,
                num_scheduled_tokens=num_scheduled_tokens,
                num_rejected_tokens_gpu=num_rejected_tokens_gpu,
            )
            if hasattr(self.drafter, "take_last_draft_probs"):
                draft_probs = self.drafter.take_last_draft_probs()
                if draft_probs is not None:
                    self._draft_probs = draft_probs
                    self._draft_prob_req_ids = self.input_batch.req_ids.copy()
        else:
            raise ValueError(f"Unknown speculative decoding method: {self.speculative_config.method}")

        return draft_token_ids

    def _log_propose_draft_token_ids_entry(
        self,
        spec_decode_metadata: SpecDecodeMetadata,
        num_scheduled_tokens: int,
    ) -> None:
        """DFX entry probe for propose_draft_token_ids.

        Records which speculative-decoding sub-path is about to run
        (ngram / medusa / eagle / extract_hidden_states / ...). When the
        `Unknown speculative decoding method` ValueError fires further down,
        or when end-to-end speedup is unexpectedly absent, this tells the
        operator which drafter object was actually constructed and whether k
        (num_speculative_tokens) is non-trivial. Type lookups and getattr are
        host-only; gated by isEnabledFor(DEBUG).
        """
        if not logger.isEnabledFor(logging.DEBUG):
            return
        drafter_type = type(self.drafter).__name__ if self.drafter else None
        spec_meta_state = (
            "None" if spec_decode_metadata is None
            else f"max_spec_len={spec_decode_metadata.max_spec_len}"
        )
        logger.debug(
            "[spec/dfx] propose_draft_token_ids entry: "
            "drafter=%s, method=%s, k=%d, num_reqs=%d, "
            "num_scheduled_tokens=%d, spec_decode_metadata=%s, "
            "use_dcp=%s, dcp_size=%d",
            drafter_type,
            self.speculative_config.method if self.speculative_config else None,
            self.num_spec_tokens,
            self.input_batch.num_reqs,
            num_scheduled_tokens,
            spec_meta_state,
            getattr(self, "use_dcp", False),
            getattr(self, "dcp_size", 1),
        )

    def _copy_draft_token_ids_to_cpu(
        self, scheduler_output: "SchedulerOutput", zeros_only: bool = False
    ) -> None:
        # Record the width of the drafts just produced so the next step unpacks
        # the previous-step draft tensor with the right stride. Under dynamic SD
        # this width can change step to step (mirrors vLLM's GPUModelRunner
        # ``prev_num_spec_tokens`` bookkeeping). Kept before the early returns so
        # it is updated even when the CPU copy itself is skipped.
        if torch.is_tensor(self._draft_token_ids):  # type: ignore[has-type]
            self.prev_num_spec_tokens = self._draft_token_ids.shape[1]  # type: ignore[has-type]
        if not self.num_spec_tokens:
            return
        if self.use_async_scheduling and not (
            scheduler_output.has_structured_output_requests
            or self.input_batch.sampling_metadata.output_token_ids
            or get_pp_group().world_size > 1
        ):
            return
        self._draft_token_req_ids = self.input_batch.req_ids.copy()

        draft_token_ids: torch.Tensor = self._draft_token_ids  # type: ignore[has-type]
        if not torch.is_tensor(draft_token_ids):
            return
        assert self.draft_token_ids_event is not None
        assert self.draft_token_ids_copy_stream is not None
        assert self.draft_token_ids_cpu is not None
        default_stream = torch.npu.current_stream()
        num_reqs = draft_token_ids.shape[0]
        # Slice the pre-allocated CPU buffer (sized for the configured maximum
        # K) to the *actual* draft width. Under dynamic SD the produced width
        # can be < max, so an unsliced copy would shape-mismatch.
        num_spec_tokens = draft_token_ids.shape[1]
        with torch.npu.stream(self.draft_token_ids_copy_stream):
            if not zeros_only:
                self.draft_token_ids_copy_stream.wait_stream(default_stream)
                self.draft_token_ids_cpu[:num_reqs, :num_spec_tokens].copy_(
                    draft_token_ids, non_blocking=True
                )
            else:
                self.draft_token_ids_cpu[:num_reqs, :num_spec_tokens] = 0
            self.draft_token_ids_event.record()

    def take_draft_token_ids(self) -> DraftTokenIds | None:
        out = super().take_draft_token_ids()
        if out is None:
            return None
        dynamic_spec = getattr(self.drafter, "dynamic_spec", None)
        if dynamic_spec is None:
            return out
        per_req_k = dynamic_spec.num_verify_tokens
        if per_req_k is None:
            return out
        per_req_k = [
            max(0, min(int(k), self.num_spec_tokens))
            for k in per_req_k
        ]
        cut_tokens = DraftTokenIds(
            req_ids=out.req_ids,
            draft_token_ids=[
                tokens[:k]
                for tokens, k in zip(out.draft_token_ids, per_req_k)
            ],
        )
        return cut_tokens

    @torch.inference_mode()
    def execute_model(
        self,
        scheduler_output: "SchedulerOutput",
        intermediate_tensors: IntermediateTensors | None = None,
    ) -> ModelRunnerOutput | IntermediateTensors | None:
        if vllm_version_is("0.27.1"):
            if self.vllm_config.model_config.enable_return_routed_experts and self.routed_experts_initialized:
                self.routed_experts_capturer.clear_buffer()

        profiling_chunk_config = self.ascend_config.scheduler_config.profiling_chunk_config
        if profiling_chunk_config.enabled and profiling_chunk_config.need_timing:
            # Check if the scheduler signaled that calibration is complete.
            # This flag is set cross-process via scheduler_output because
            # modifying the config singleton in the scheduler process does
            # not affect this worker process.
            if getattr(scheduler_output, "disable_profiling_timing", False):
                profiling_chunk_config.need_timing = False
            else:
                self._sync_device()
                self._execution_start_time = time.perf_counter()
        if self.execute_model_state is not None:
            raise RuntimeError("State error: sample_tokens() must be called after execute_model() returns None.")

        # If ngram_gpu is used, we need to copy the scheduler_output to avoid
        # the modification has influence on the scheduler_output in engine core process.
        # The replace is much faster than deepcopy.
        if (
            self.speculative_config is not None
            and self.speculative_config.use_ngram_gpu()
        ):
            num_scheduled_tokens_copy = scheduler_output.num_scheduled_tokens.copy()
            spec_decode_tokens_copy = (
                scheduler_output.scheduled_spec_decode_tokens.copy()
            )
            # replace() drops dynamic attributes: re-attach the scheduler
            # patch's metadata or ring slots compute with stale handles.
            private_circle_metadata_copy = getattr(
                scheduler_output, "private_circle_metadata", None
            )
            scheduler_output = replace(
                scheduler_output,
                num_scheduled_tokens=num_scheduled_tokens_copy,
                scheduled_spec_decode_tokens=spec_decode_tokens_copy,
            )
            if private_circle_metadata_copy is not None:
                scheduler_output.private_circle_metadata = private_circle_metadata_copy

        # NOTE: The async-scheduling deepcopy was removed in
        # vllm-project/vllm#29821. Draft token ids are now propagated via
        # _copy_draft_token_ids_to_cpu()/take_draft_token_ids(), and the
        # scheduler output is updated by EngineCore in its own process
        # (Scheduler.update_draft_token_ids_in_output). Nothing below mutates
        # scheduler_output in the worker, so no copy is needed. 
        pp_group = get_pp_group()
        if pp_group.world_size > 1 and not pp_group.is_last_rank:
            new_token_ids = scheduler_output.scheduled_cached_reqs.new_token_ids
            if new_token_ids and all(not token_ids for token_ids in new_token_ids):
                scheduler_output = deepcopy(scheduler_output)
                scheduler_output.scheduled_cached_reqs.new_token_ids = []

        if has_kv_transfer_group():
            kv_connector_metadata = scheduler_output.kv_connector_metadata
            assert kv_connector_metadata is not None
            # Preemption stores must run before _update_states() zeroes newly
            # allocated blocks that may reuse the same physical KV cache IDs.
            get_kv_transfer_group().handle_preemptions(kv_connector_metadata)

        num_scheduled_tokens = scheduler_output.total_num_scheduled_tokens
        with record_function_or_nullcontext("prepare input"):
            with self.synchronize_input_prep():
                # Fix up prev_req_id_to_index for requests that were discarded
                # in the previous sample_tokens step. If a request has
                # prev_num_draft_len > 0 but is missing from
                # prev_req_id_to_index, the parent _update_states would
                # hit a KeyError. Reset prev_num_draft_len to 0 for such
                # requests so they fall through safely.
                if (
                    self.use_async_scheduling
                    and self.num_spec_tokens
                    and self.input_batch.prev_req_id_to_index is not None
                ):
                    for req_id in scheduler_output.scheduled_cached_reqs.req_ids:
                        if (
                            req_id not in self.input_batch.prev_req_id_to_index
                            and (req_state := self.requests.get(req_id)) is not None
                            and req_state.prev_num_draft_len
                        ):
                            req_state.prev_num_draft_len = 0

                # Update persistent batch states.
                deferred_state_corrections_fn = self._update_states(
                    scheduler_output
                )

                if has_ec_transfer() and not get_ec_transfer().is_consumer:
                    self._start_dump_data(scheduled_tokens = scheduler_output.num_scheduled_tokens)
                    with self.maybe_get_ec_connector_output(
                        scheduler_output,
                        encoder_cache=self.encoder_cache,
                    ) as ec_connector_output:
                        self._execute_mm_encoder(scheduler_output)
                        self._finalize_dump_data()
                        return make_empty_encoder_model_runner_output(scheduler_output)

                if not num_scheduled_tokens:
                    if (
                        self.parallel_config.distributed_executor_backend == "external_launcher"
                        and self.parallel_config.data_parallel_size > 1
                    ):
                        self._dummy_run(1, skip_gdn_state_update=True, is_dp_dummy=True)
                    # For the multiprocessing backend, EngineCore runs a full
                    # dummy batch when no model work was executed. A local
                    # KV-completion poll must not enter a DP collective here:
                    # other ranks may already be in that batch's MoE forward,
                    # and an extra metadata allreduce would desynchronize them.
                    if not has_kv_transfer_group():
                        # Return empty ModelRunnerOutput if no work to do.
                        return EMPTY_MODEL_RUNNER_OUTPUT
                    return self.kv_connector_no_forward(scheduler_output, self.vllm_config)
                if self.cache_config.kv_sharing_fast_prefill:
                    assert not self.num_prompt_logprobs, (
                        "--kv-sharing-fast-prefill produces incorrect "
                        "logprobs for prompt tokens, tokens, please disable "
                        "it when the requests need prompt logprobs"
                    )

                num_reqs = self.input_batch.num_reqs
                req_ids = self.input_batch.req_ids
                tokens = [scheduler_output.num_scheduled_tokens[i] for i in req_ids]
                if (scheduler_output.total_num_scheduled_tokens <= 0
                        or not tokens or sum(tokens) == 0):
                    if not has_kv_transfer_group():
                        return EMPTY_MODEL_RUNNER_OUTPUT
                    return self.kv_connector_no_forward(scheduler_output, self.vllm_config)
                self._start_dump_data(scheduled_tokens = scheduler_output.num_scheduled_tokens)
                num_scheduled_tokens_np = np.array(tokens, dtype=np.int32)
                (
                    logits_indices,
                    spec_decode_metadata,
                    total_num_scheduled_tokens,
                ) = self._prepare_inputs(
                    scheduler_output,
                    num_scheduled_tokens_np,
                )
                # _prepare_inputs expands scheduled tokens in place with the
                # one-shot bounded replay warm-up, so the max must be read after it.
                max_num_scheduled_tokens = int(num_scheduled_tokens_np.max())

                num_tokens_unpadded = total_num_scheduled_tokens
                cascade_attn_prefix_lens = None
                # Disable cascade attention when using microbatching (DBO)
                if (
                    self.cascade_attn_enabled
                    and not self.parallel_config.enable_dbo
                    and not self._private_circle_has_bounded_replay
                    and not self._private_circle_prefill_workspace
                ):
                    # Pre-compute cascade attention prefix lengths
                    cascade_attn_prefix_lens = self._compute_cascade_attn_prefix_lens(
                        num_scheduled_tokens_np,
                        self.input_batch.num_computed_tokens_cpu[:num_reqs],
                        scheduler_output.num_common_prefix_blocks,
                    )

                (
                    cudagraph_mode,
                    batch_desc,
                    should_ubatch,
                    num_tokens_across_dp,
                    cudagraph_stats,
                ) = self._determine_batch_execution_and_padding(
                    num_tokens=num_tokens_unpadded,
                    num_reqs=num_reqs,
                    num_scheduled_tokens_np=num_scheduled_tokens_np,
                    max_num_scheduled_tokens=max_num_scheduled_tokens,
                    use_cascade_attn=cascade_attn_prefix_lens is not None,
                    force_eager=(
                        self.model_config.enforce_eager
                        or self._private_circle_has_bounded_replay
                        or self._private_circle_prefill_workspace
                    ),
                    num_encoder_reqs=len(scheduler_output.scheduled_encoder_inputs),
                )

                if logger.isEnabledFor(logging.DEBUG):
                    logger.debug(
                        "Running batch with cudagraph_mode: %s, batch_descriptor: %s, "
                        "should_ubatch: %s, num_tokens_across_dp: %s",
                        cudagraph_mode,
                        batch_desc,
                        should_ubatch,
                        num_tokens_across_dp,
                    )

                num_tokens_padded = batch_desc.num_tokens
                num_reqs_padded = batch_desc.num_reqs if batch_desc.num_reqs is not None else num_reqs
                ubatch_slices, ubatch_slices_padded = maybe_create_ubatch_slices(
                    should_ubatch,
                    num_scheduled_tokens_np,
                    num_tokens_padded,
                    num_reqs_padded,
                    self.parallel_config.num_ubatches,
                )

                if self.dynamic_eplb:
                    self.update_eplb_heat_collection_status(num_tokens_padded)

                pad_attn = cudagraph_mode == CUDAGraphMode.FULL

                # postprocess_mamba runs later in _update_states_after_model_execute.
                if self.cache_config.mamba_cache_mode == "align":
                    # preprocess_mamba reads req_state.num_computed_tokens (CPU)
                    # to decide copy operations, so we must apply deferred
                    # corrections before it runs.
                    if deferred_state_corrections_fn:
                        deferred_state_corrections_fn()
                        deferred_state_corrections_fn = None
                    mamba_bufs = self._get_mamba_bufs()
                    preprocess_bufs = mamba_bufs.preprocess
                    mamba_utils.preprocess_mamba(
                        scheduler_output,
                        self.kv_cache_config,
                        self.cache_config,
                        self.mamba_state_idx,
                        self.input_batch,
                        self.requests,
                        self.compilation_config.static_forward_context,
                        self.model.get_mamba_state_copy_func(),
                        preprocess_bufs,
                    )
                    # preprocess_mamba resets num_accepted_tokens_cpu to 1
                    # for requests whose state was copied to a new block.
                    # Re-sync to GPU so the mamba kernel reads from the
                    # correct initial state slot (init_token_idx = 0).
                    self.num_accepted_tokens.np[:num_reqs] = (
                        self.input_batch.num_accepted_tokens_cpu[:num_reqs]
                    )
                    self.num_accepted_tokens.copy_to_gpu(num_reqs)

                    if mamba_bufs.postprocess_align is not None:
                        mamba_utils.stage_postprocess_inputs_to_gpu(
                            mamba_bufs.postprocess_align,
                            scheduler_output,
                            self.input_batch.req_ids,
                            num_reqs,
                            self.requests,
                            self.mamba_state_idx,
                        )
                # v5: use_compress block removed — deferred corrections
                # and dsa_positions_np were only needed for the CPU-side
                # ring table build, now replaced by the device kernel.
                # deferred_state_corrections_fn runs at native :3008.

                use_spec_decode = len(scheduler_output.scheduled_spec_decode_tokens) > 0
                ubatch_slices_attn = ubatch_slices_padded if pad_attn else ubatch_slices

                if (
                    cudagraph_mode == CUDAGraphMode.FULL
                    or (enable_sp() and not self.model_config.use_mla)
                    and self.dcp_size == 1
                ):
                    # Currently, Graph Mode and SP will both pad num_tokens,
                    # Another possible condition is num_tokens_padded != num_tokens_unpadded
                    # but this scope is way too big and the consequences are unpredictable
                    num_reqs_padded = self._pad_query_start_loc_for_fia(
                        self.query_start_loc,
                        num_tokens_padded,
                        num_reqs_padded,
                        num_reqs,
                        cudagraph_mode,
                        batch_desc.num_reqs,
                    )

                (attn_metadata, spec_decode_common_attn_metadata) = self._build_attention_metadata(
                    num_tokens=num_tokens_unpadded,
                    num_tokens_padded=num_tokens_padded,
                    num_reqs=num_reqs,
                    num_reqs_padded=num_reqs_padded,
                    max_query_len=max_num_scheduled_tokens,
                    ubatch_slices=ubatch_slices_attn,
                    logits_indices=logits_indices,
                    use_spec_decode=use_spec_decode,
                    num_scheduled_tokens=scheduler_output.num_scheduled_tokens,
                    num_scheduled_tokens_np=num_scheduled_tokens_np,
                    cascade_attn_prefix_lens=cascade_attn_prefix_lens,
                    cudagraph_runtime_mode=cudagraph_mode,
                    batch_descriptor=batch_desc,
                    single_request_contiguous_positions=(
                        self._low_latency_tp_host_opt
                        and num_reqs == 1
                        and not self.with_prefill
                        and not self.uses_mrope
                        and self.uses_xdrope_dim == 0
                        and ubatch_slices_attn is None
                    ),
                )

                self._sanitize_placeholder_input_ids_for_forward(
                    scheduler_output,
                    num_tokens_padded,
                )

            (
                input_ids,
                inputs_embeds,
                positions,
                intermediate_tensors,
                model_kwargs,
                ec_connector_output,
            ) = self._preprocess(
                scheduler_output,
                num_tokens_padded,
                intermediate_tensors,
            )

            # update global cos, sin
            update_cos_sin(positions)

        if self.dynamic_eplb:
            self.eplb_updator.forward_before()

        # Set cudagraph mode to none if calc_kv_scales is true.
        # KV scales calculation involves dynamic operations that are incompatible
        # with CUDA graph capture.
        # vLLM v0.27.1 still supports runtime KV scale calculation. Upstream main
        # removed this state in vllm-project/vllm#49389.
        if vllm_version_is("0.27.1") and self.calculate_kv_scales:  # type: ignore[has-type]
            cudagraph_mode = CUDAGraphMode.NONE
            # Mark KV scales as calculated after the first forward pass
            self.calculate_kv_scales = False  # type: ignore[has-type]
        # Encoder-decoder models and raw-token multimodal models can only
        # compile pure decode steps where no encoder inputs are present. The
        # DeepSeek-V4 vision router needs raw sentinel ids during image
        # prefill, so keep that pass eager.
        num_encoder_reqs = len(scheduler_output.scheduled_encoder_inputs)
        has_encoder_input = num_encoder_reqs > 0 and (
            self.model_config.is_encoder_decoder
            or self.model_config.requires_raw_input_tokens
        )
        # V4.1's Python reference compressor/indexer path is correctness-safe
        # in eager mode, while only uniform decode is prepared for a full ACL
        # graph. FULL_DECODE_ONLY dispatches prefills and unsupported decode
        # shapes as runtime NONE; bypass the compiled model for those calls so
        # the mode is genuinely "eager prefill + full-graph decode".
        hf_model_type = getattr(self.model_config.hf_config, "model_type", None)
        hf_text_model_type = getattr(
            self.model_config.hf_text_config, "model_type", None
        )
        is_deepseek_v41 = (
            hf_model_type == "deepseek_v41"
            or hf_text_model_type == "deepseek_v41_text"
        )
        v41_eager_fallback = (
            is_deepseek_v41 and cudagraph_mode == CUDAGraphMode.NONE
        )

        # Run forward pass
        defer_kv_connector_finalize = self._should_defer_kv_connector_finalize()
        self._defer_kv_connector_finalize = defer_kv_connector_finalize
        active_device_metadata_executor = self._prepare_device_metadata_for_forward(cudagraph_mode)
        with (
            record_function_or_nullcontext("forward"),
            set_ascend_forward_context(
                attn_metadata,
                self.vllm_config,
                num_tokens=num_tokens_padded,
                num_tokens_across_dp=num_tokens_across_dp,
                aclgraph_runtime_mode=cudagraph_mode,
                dp_moe_policy=self.get_dp_moe_policy(),
                batch_descriptor=batch_desc,
                # Execution token count incl. the bounded replay warm-up expansion:
                # MC2/moe masks must cover the executed rows, not the
                # scheduler's logical count.
                num_actual_tokens=total_num_scheduled_tokens,
                model_instance=self.model,
                device_metadata_executor=active_device_metadata_executor,
                skip_compiled=has_encoder_input or v41_eager_fallback,
                has_sinks=self._has_sinks,
                eplb_heat_collection_status=self.eplb_heat_collection_status if self.dynamic_eplb else False,
            ),
            self._kv_connector_context_with_error_cleanup(
                scheduler_output,
                defer_finalize=defer_kv_connector_finalize,
            ) as kv_connector_output,
        ):
            # Mamba state copy must run AFTER the KV transfer load finishes,
            # otherwise the copy would race with in-flight layerwise loads and
            # read half-loaded state. With a layerwise-capable connector we
            # defer the copy: prepare_mamba_state_copy stages per-layer copy
            # metadata here, and each layer's copy is executed right after its
            # own KV load completes (wait_for_layer_load), overlapping the copy
            # with the remaining layers' loads. Non-layerwise connectors keep
            # the batched copy after all loads finish (do_mamba_copy_block).
            mamba_copy_connector = None
            if self.cache_config.mamba_cache_mode == "align":
                if has_kv_transfer_group():
                    connector = get_kv_transfer_group()
                    prepare_mamba_state_copy = getattr(
                        connector,
                        "prepare_mamba_state_copy",
                        None,
                    )
                    if callable(prepare_mamba_state_copy) and prepare_mamba_state_copy(preprocess_bufs):
                        mamba_copy_connector = connector
                if mamba_copy_connector is None:
                    mamba_utils.do_mamba_copy_block(preprocess_bufs)
            hidden_states = self._model_forward(
                num_tokens_padded, input_ids, positions, intermediate_tensors, inputs_embeds, **model_kwargs
            )
            # Verify every scheduled layer executed its deferred copy.
            if self.cache_config.mamba_cache_mode == "align" and mamba_copy_connector is not None:
                mamba_copy_connector.finish_mamba_state_copy()
        if active_device_metadata_executor is not None:
            active_device_metadata_executor.release()
        with record_function_or_nullcontext("post process"):
            aux_hidden_states = None
            if self.use_aux_hidden_state_outputs:
                hidden_states, aux_hidden_states = hidden_states
            if not self.broadcast_pp_output:
                # Common case.
                if not get_pp_group().is_last_rank:
                    # Return the intermediate tensors.
                    assert isinstance(hidden_states, IntermediateTensors)
                    hidden_states.kv_connector_output = kv_connector_output
                    self.kv_connector_output = kv_connector_output
                    self._finalize_dump_data()
                    if self.dynamic_eplb:
                        self.eplb_updator.forward_end(self.eplb_heat_collection_status)
                    return hidden_states
                if self.is_pooling_model:
                    # Return the pooling output.
                    output = self._pool(
                        hidden_states, num_scheduled_tokens, num_scheduled_tokens_np, kv_connector_output
                    )
                    output.kv_connector_output = kv_connector_output
                    self._finalize_dump_data()
                    return output

                sample_hidden_states = self._select_sample_hidden_states(
                    hidden_states, logits_indices, spec_decode_metadata, num_scheduled_tokens
                )
                logits = self.model.compute_logits(sample_hidden_states)
            else:
                # Rare case.
                assert not self.is_pooling_model

                if not get_pp_group().is_last_rank:
                    sample_hidden_states = hidden_states[logits_indices]
                    get_pp_group().send_tensor_dict(hidden_states.tensors, all_gather_group=get_tp_group())
                    logits = None
                else:
                    sample_hidden_states = hidden_states[logits_indices]
                    logits = self.model.compute_logits(sample_hidden_states)

                model_output_broadcast_data: dict[str, Any] = {}
                if logits is not None:
                    model_output_broadcast_data["logits"] = logits.contiguous()
                broadcasted = get_pp_group().broadcast_tensor_dict(
                    model_output_broadcast_data, src=len(get_pp_group().ranks) - 1
                )
                assert broadcasted is not None
                logits = broadcasted["logits"]

            # Apply structured output bitmasks if present.
            self.execute_model_state = ExecuteModelState(
                scheduler_output,
                logits,
                spec_decode_metadata,
                spec_decode_common_attn_metadata,
                hidden_states,
                sample_hidden_states,
                aux_hidden_states,
                attn_metadata,
                positions,
                ec_connector_output,
                cudagraph_stats,
                batch_desc,
            )
            self.kv_connector_output = kv_connector_output

        # Device-count DSpark steps have no parent callback. Other paths
        # retain the upstream boundary and consume the previous counts before
        # sample_tokens changes the row mapping or publishes another copy.
        if deferred_state_corrections_fn:
            deferred_state_corrections_fn()
        # C2 (v5): V4.1's device ring table already consumes corrected device
        # seq_lens. Defer the host mirror correction to sample_tokens(), where
        # it is ordered before the drafter and before the next queued execute
        # RPC. This keeps the forward RPC non-blocking for async scheduling.
        # Non-final PP ranks do not run sample_tokens(), so retain the old
        # immediate correction there.
        dsv41_needs_seq_lens_correction = (
            self._needs_seq_lens_cpu_sync
            and self._dsv41_target
            and self.use_async_spec_decode
            and self.valid_sampled_token_count_gpu is not None
            and self.input_batch.prev_req_id_to_index
        )
        if dsv41_needs_seq_lens_correction and self.use_async_scheduling and (
            get_pp_group().is_last_rank or self.broadcast_pp_output
        ):
            self._pending_dsv41_seq_lens_correction = True
        elif dsv41_needs_seq_lens_correction:
            self._correct_optimistic_seq_lens_cpu(num_reqs)
        return None

    def _select_sample_hidden_states(
        self,
        hidden_states: torch.Tensor,
        logits_indices: torch.Tensor,
        spec_decode_metadata: SpecDecodeMetadata | None,
        num_tokens: int,
    ) -> torch.Tensor:
        if (
            getattr(self, "_low_latency_tp_host_opt", False)
            and spec_decode_metadata is not None
            and getattr(spec_decode_metadata, "single_request_contiguous_logits", False)
            and logits_indices.shape[0] == num_tokens
        ):
            # The producer proves [0, ..., K]. The shape check excludes
            # LM-head communication padding; logits calculation is read-only.
            return hidden_states[:num_tokens]
        return hidden_states[logits_indices]

    @torch.inference_mode()
    def sample_tokens(
        self, grammar_output: "GrammarOutput | None"
    ) -> ModelRunnerOutput | AsyncModelRunnerOutput | IntermediateTensors:
        profiling_chunk_config = self.ascend_config.scheduler_config.profiling_chunk_config
        kv_connector_output = self.kv_connector_output
        self.kv_connector_output = None
        pp = get_pp_group()
        use_pp_spec_decode = self.speculative_config is not None and pp.world_size > 1

        if self.execute_model_state is None:
            # Nothing to do (PP non-final rank case), output isn't used.
            self._finalize_deferred_kv_connector()
            if not kv_connector_output:
                return None  # noqa
            # In case of PP with kv transfer, we need to pass through the
            # kv_connector_output
            if kv_connector_output.is_empty():
                return EMPTY_MODEL_RUNNER_OUTPUT

            output = copy(EMPTY_MODEL_RUNNER_OUTPUT)
            output.kv_connector_output = kv_connector_output
            return output

        # Unpack ephemeral state.
        (
            scheduler_output,
            logits,
            spec_decode_metadata,
            spec_decode_common_attn_metadata,
            hidden_states,
            sample_hidden_states,
            aux_hidden_states,
            attn_metadata,
            positions,
            ec_connector_output,
            cudagraph_stats,
            batch_desc,
        ) = self.execute_model_state
        # Clear ephemeral state.
        self.execute_model_state = None

        # CPU-dependent paths need this mirror before the draft consumes it.
        # V4.1 DSpark with device counts skips the CPU mirror wait.
        self._finish_pending_dsv41_seq_lens_correction()

        # Apply structured output bitmasks if present.
        if grammar_output is not None:
            # here we are different from gpu_model_runner,
            # the apply_grammar_bitmask uses torch.compile to optimize this,ascend does not support it now
            logits_dtype = logits.dtype
            logits = logits.to("cpu").float()
            apply_grammar_bitmask(scheduler_output, grammar_output, self.input_batch, logits)
            logits = logits.to(self.device).to(logits_dtype)

        with record_function_or_nullcontext("sample_token"):
            sampler_output = self._sample(logits, spec_decode_metadata)

        if self.need_accepted_tokens:
            if self.sampling_done_event is None:
                self.sampling_done_event = torch.npu.Event()

            assert self.sampling_done_event is not None
            self.sampling_done_event.record()

        self.valid_sampled_token_count_gpu = None
        # Clear the previous step's accepted tokens before this step's
        # bookkeeping (non-spec) or drafter (spec) repopulates them, so a
        # step where neither sets them can never leak stale tokens into the
        # next _prepare_input_ids. Mirrors upstream sample_tokens.
        self.input_batch.prev_sampled_token_ids = None

        def propose_draft_token_ids(sampled_token_ids):
            assert spec_decode_common_attn_metadata is not None
            self._draft_token_ids = self.propose_draft_token_ids(
                sampled_token_ids,
                self.input_batch.sampling_metadata,
                scheduler_output,
                spec_decode_metadata,
                spec_decode_common_attn_metadata,
                positions,
                scheduler_output.total_num_scheduled_tokens,
                hidden_states,
                aux_hidden_states,
                sample_hidden_states,
                batch_desc,
            )
            self._copy_draft_token_ids_to_cpu(scheduler_output)

        output_spec_token_ids = None
        use_padded_batch = False
        early_pp_padded_drafter = False
        if self.speculative_config:
            use_padded_batch = (
                self.speculative_config.use_eagle()
                or self.speculative_config.uses_draft_model()
                or self.speculative_config.uses_extract_hidden_states()
                or self.speculative_config.use_ngram_gpu()
            ) and not self.speculative_config.disable_padded_drafter_batch
            early_pp_padded_drafter = (
                use_pp_spec_decode
                and not self.use_async_scheduling
                and use_padded_batch
            )
            if early_pp_padded_drafter:
                self._draft_token_ids = None
                self._draft_token_req_ids = None
                with record_function_or_nullcontext("draft_token"):
                    propose_draft_token_ids(sampler_output.sampled_token_ids)

        (
            logprobs_lists,
            valid_sampled_token_ids,
            prompt_logprobs_dict,
            req_ids_output_copy,
            req_id_to_index_output_copy,
            invalid_req_indices,
        ) = self._bookkeeping_sync(
            scheduler_output,
            sampler_output,
            logits,
            hidden_states,
            scheduler_output.total_num_scheduled_tokens,
            spec_decode_metadata,
        )

        with record_function_or_nullcontext("draft_token"):
            if self.speculative_config:
                if not early_pp_padded_drafter:
                    self._draft_token_ids = None
                    self._draft_token_req_ids = None
                if use_padded_batch and not early_pp_padded_drafter:
                    # EAGLE speculative decoding can use the GPU sampled tokens
                    # as inputs, and does not need to wait for bookkeeping to finish.
                    propose_draft_token_ids(sampler_output.sampled_token_ids)
                if self.speculative_config and not use_padded_batch:
                    # ngram and other speculative decoding methods use the sampled
                    # tokens on the CPU, so they are run after bookkeeping.
                    propose_draft_token_ids(valid_sampled_token_ids)

            # vLLM v0.18 defers KV connector finalization during target-model
            # forward when speculative decoding is enabled. Async Prefill uses
            # the same boundary so a layerwise connector can keep save work in
            # flight until the step's bookkeeping is complete.
            self._finalize_deferred_kv_connector()

            draft_token_ids = self._draft_token_ids if use_pp_spec_decode else None
            draft_ids_list = None
            draft_req_ids = None
            if draft_token_ids is not None:
                if isinstance(draft_token_ids, torch.Tensor):
                    num_reqs = draft_token_ids.shape[0]
                    draft_ids_list = draft_token_ids[:num_reqs].cpu().tolist()
                    draft_req_ids = self._draft_token_req_ids
                else:
                    draft_ids_list = draft_token_ids
                    draft_req_ids = self.input_batch.req_ids
                if draft_ids_list and draft_req_ids:
                    draft_by_req_id = dict(zip(draft_req_ids, draft_ids_list))
                    output_spec_token_ids = [
                        draft_by_req_id.get(req_id, [])
                        for req_id in req_ids_output_copy
                    ]

        model_runner_output = ModelRunnerOutput(
            req_ids=req_ids_output_copy,
            req_id_to_index=req_id_to_index_output_copy,
            sampled_token_ids=valid_sampled_token_ids,
            spec_token_ids=output_spec_token_ids,
            logprobs=logprobs_lists,
            prompt_logprobs_dict=prompt_logprobs_dict,
            kv_connector_output=kv_connector_output,
            pooler_output=[],
            ec_connector_output=ec_connector_output if self.supports_mm_inputs else None,
            cudagraph_stats=cudagraph_stats,
            routed_experts=None,
        )
        if (
            profiling_chunk_config.enabled
            and profiling_chunk_config.need_timing
            and hasattr(self, "_execution_start_time")
        ):
            self._sync_device()
            model_runner_output.execution_time_ms = (time.perf_counter() - self._execution_start_time) * 1000.0

        if self.dynamic_eplb:
            self.eplb_updator.forward_end(self.eplb_heat_collection_status)

        self._finalize_dump_data()

        if self.need_accepted_tokens:
            assert self.sampling_done_event is not None
            with (
                record_function_or_nullcontext("async_state_update"),
                torch.npu.stream(global_stream()),
            ):
                global_stream().wait_event(self.sampling_done_event)
                self._update_states_after_model_execute(sampler_output.sampled_token_ids, scheduler_output)

        if not self.use_async_scheduling:
            if self.routed_experts_initialized:
                # Sync path: D2H was issued in ``_bookkeeping_sync`` and
                # synchronized by ``_to_list``'s event.synchronize(), so
                # the pinned buffers are ready to be wrapped as numpy.
                total = scheduler_output.total_num_scheduled_tokens
                model_runner_output.routed_experts = RoutedExpertsLists(
                    routing_data=self.routed_experts_cpu[:total].numpy(),
                    slot_mapping=self.routed_experts_slot_mapping_cpu[:total].numpy(),
                )
            return model_runner_output

        # Async path: produce a device-side snapshot that the async
        # copy stream can D2H later. Both tensors must be private
        # clones because:
        #   - ``routing_data`` source is the shared capturer buffer,
        #     which is ``clear_buffer()``-ed at the start of the
        #     next step on the default stream.
        #   - ``slot_mapping`` source is our own
        #     ``routed_experts_slot_mapping_device``, which the
        #     next ``_prepare_inputs`` overwrites on the default
        #     stream while the D2H is still pending on the copy
        #     stream.
        # Without clones, the copy stream would read torn data.
        routed_experts_snapshot = None
        if self.routed_experts_initialized:
            buf = self.routed_experts_capturer.get_device_buffer()
            total = scheduler_output.total_num_scheduled_tokens
            routed_experts_snapshot = RoutedExpertsTensors(
                routing_data=buf[:total].clone(),
                slot_mapping=self.routed_experts_slot_mapping_device[
                    :total
                ].clone(),
            )
        async_output = AsyncGPUModelRunnerOutput(
            model_runner_output=model_runner_output,
            sampled_token_ids=sampler_output.sampled_token_ids,
            logprobs_tensors=sampler_output.logprobs_tensors,
            invalid_req_indices=invalid_req_indices,
            async_output_copy_stream=self.async_output_copy_stream,
            vocab_size=self.input_batch.vocab_size,
            routed_experts=routed_experts_snapshot,
        )
        self.input_batch.set_async_sampled_token_ids(
            async_output.sampled_token_ids_cpu,
            async_output.async_copy_ready_event,
        )
        return async_output

    # overwrite _sample for lmhead_tp_enable and need_accepted_tokens
    def _sample(self, logits, spec_decode_metadata):
        # Sample the next token and get logprobs if needed.
        self.input_batch.update_async_output_token_ids()
        sampling_metadata = self.input_batch.sampling_metadata
        if spec_decode_metadata is None:
            if lmhead_tp_enable() and logits is not None:
                logits = logits[: self.input_batch.num_reqs]
            if self.input_batch.sampling_metadata.top_k is not None and get_ascend_config().enable_reduce_sample:
                max_topk = self.input_batch.top_k_cpu[self.input_batch.top_k_cpu < logits.shape[1]].max()
                self.sampler.prepare_sampling(max_topk)
            return self.sampler(
                logits=logits,
                sampling_metadata=sampling_metadata,
            )

        if lmhead_tp_enable() and logits is not None:
            logits = logits[: len(spec_decode_metadata.logits_indices)]
        if self.input_batch.sampling_metadata.top_k is not None and get_ascend_config().enable_reduce_sample:
            max_topk = self.input_batch.top_k_cpu[self.input_batch.top_k_cpu < logits.shape[1]].max()
            self.rejection_sampler.prepare_sampling(max_topk)
        # Update spec_token_ids with the real draft tokens from the previous
        # step only when output_token_ids is needed (penalties or bad_words
        # are in use). _draft_token_req_ids is only set when the draft-ids
        # D2H copy ran, so plain greedy sampling takes the zero-cost path.
        # Mirrors the upstream async-scheduling contract.
        if self.use_async_scheduling and self._draft_token_req_ids is not None:
            draft_token_ids_cpu, _ = self._get_draft_token_ids_cpu()
            self.input_batch.update_async_spec_token_ids(draft_token_ids_cpu)
        draft_probs = self._get_spec_decode_draft_probs(spec_decode_metadata)
        sampler_output = self.rejection_sampler(
            spec_decode_metadata,
            draft_probs,
            logits,
            sampling_metadata,
        )
        return sampler_output

    # TODO: remove this func after eagle_proposer is refactored and
    #  _bookkeeping_sync is moved after propose_draft_token_ids
    def _bookkeeping_sync(
        self,
        scheduler_output: "SchedulerOutput",
        sampler_output: SamplerOutput,
        logits: torch.Tensor | None,
        hidden_states: torch.Tensor,
        num_scheduled_tokens: int,
        spec_decode_metadata: SpecDecodeMetadata | None,
    ) -> tuple[
        LogprobsLists | None,
        list[list[int]],
        dict[str, LogprobsTensors | None],
        list[str],
        dict[str, int],
        list[int],
    ]:
        # TODO: implement PR 28597 from vllm
        discard_sampled_tokens_req_indices = self.discard_request_indices.np[: self.num_discarded_requests]
        for i in discard_sampled_tokens_req_indices:
            gen = self.input_batch.generators.get(int(i))
            if gen is not None:
                gen.set_offset(gen.get_offset() - 4)

        # Copy some objects so they don't get modified after returning.
        # This is important when using async scheduling.
        req_ids_output_copy = self.input_batch.req_ids.copy()
        req_id_to_index_output_copy = self.input_batch.req_id_to_index.copy()

        num_sampled_tokens = sampler_output.sampled_token_ids.shape[0]
        sampled_token_ids = sampler_output.sampled_token_ids
        logprobs_tensors = sampler_output.logprobs_tensors
        invalid_req_indices = []
        logprobs_lists = None
        if not self.use_async_scheduling:
            # Sync scheduling: issue routed experts D2H into the pinned
            # CPU buffer BEFORE ``_to_list`` below. ``_to_list`` does
            # ``event.synchronize()`` on the async copy stream which
            # waits for every D2H queued on the default stream since
            # the last sync, so this enqueue is naturally covered
            # without requiring its own synchronize.
            if self.routed_experts_initialized:
                buf = self.routed_experts_capturer.get_device_buffer()
                total = scheduler_output.total_num_scheduled_tokens
                self.routed_experts_cpu[:total].copy_(buf[:total], non_blocking=True)
                self.routed_experts_slot_mapping_cpu[:total].copy_(
                    self.routed_experts_slot_mapping_device[:total],
                    non_blocking=True,
                )

            # Get the valid generated tokens.
            max_gen_len = sampled_token_ids.shape[-1]
            if max_gen_len == 1:
                # No spec decode tokens.
                valid_sampled_token_ids = self._to_list(sampled_token_ids)
                # Mask out the sampled tokens that should not be sampled.
                for i in discard_sampled_tokens_req_indices:
                    valid_sampled_token_ids[int(i)].clear()
                if logprobs_tensors is not None:
                    logprobs_lists = logprobs_tensors.tolists()
            else:
                # Includes spec decode tokens.
                # parse_output returns (list[list[int]], LogprobsLists | None)
                valid_sampled_token_ids, logprobs_lists = RejectionSampler.parse_output(
                    sampled_token_ids,
                    self.input_batch.vocab_size,
                    discard_sampled_tokens_req_indices,
                    logprobs_tensors=logprobs_tensors,
                )
        else:
            valid_sampled_token_ids = []
            invalid_req_indices = discard_sampled_tokens_req_indices.tolist()
            invalid_req_indices_set = set(invalid_req_indices)

            if self.num_spec_tokens <= 0:
                assert sampled_token_ids.shape[-1] == 1
                # Cache the sampled tokens on the NPU and avoid CPU sync.
                # These will be copied into input_ids in the next step
                # when preparing inputs.
                self.input_batch.prev_sampled_token_ids = sampled_token_ids

            self.input_batch.prev_req_id_to_index = {
                req_id: i for i, req_id in enumerate(self.input_batch.req_ids) if i not in invalid_req_indices_set
            }

        # Cache the sampled tokens in the model runner, so that the scheduler
        # doesn't need to send them back.
        # NOTE(woosuk): As an exception, when using PP, the scheduler sends
        # the sampled tokens back, because there's no direct communication
        # between the first-stage worker and the last-stage worker.
        req_ids = self.input_batch.req_ids
        for req_idx in range(num_sampled_tokens):
            if self.use_async_scheduling:
                sampled_ids = [-1] if req_idx not in invalid_req_indices_set else None
            else:
                sampled_ids = valid_sampled_token_ids[req_idx]

            num_sampled_ids: int = len(sampled_ids) if sampled_ids else 0

            if not sampled_ids:
                continue

            start_idx = self.input_batch.num_tokens_no_spec[req_idx]
            end_idx = start_idx + num_sampled_ids
            assert end_idx <= self.max_model_len, (
                "Sampled token IDs exceed the max model length. "
                f"Total number of tokens: {end_idx} > max_model_len: "
                f"{self.max_model_len}"
            )

            self.input_batch.token_ids_cpu[req_idx, start_idx:end_idx] = sampled_ids
            self.input_batch.is_token_ids[req_idx, start_idx:end_idx] = True
            self.input_batch.num_tokens_no_spec[req_idx] = end_idx
            self.input_batch.num_tokens[req_idx] = end_idx

            req_id = req_ids[req_idx]
            req_state = self.requests[req_id]
            req_state.output_token_ids.extend(sampled_ids)

        # logprobs_lists is already set above:
        # - max_gen_len == 1: logprobs_tensors.tolists() (no cu_num_tokens)
        # - max_gen_len > 1: from RejectionSampler.parse_output() (filtered
        #   with cu_num_generated_tokens already set)

        # Compute prompt logprobs if needed.
        prompt_logprobs_dict = self._get_prompt_logprobs_dict(
            hidden_states[:num_scheduled_tokens],
            scheduler_output.num_scheduled_tokens,
        )

        return (
            logprobs_lists,
            valid_sampled_token_ids,
            prompt_logprobs_dict,
            req_ids_output_copy,
            req_id_to_index_output_copy,
            invalid_req_indices,
        )

    def _update_full_graph_params_if_needed(
        self,
        forward_context: ForwardContext,
        num_tokens_padded: int,
    ) -> None:
        if (
            forward_context.cudagraph_runtime_mode == CUDAGraphMode.FULL
            and not forward_context.capturing
            and not self.use_sparse and not self.use_compress
        ):
            if self.enable_enpu:
                torch.npu.current_stream().synchronize()

            update_full_graph_params(
                self.attn_backend,
                self.update_stream,
                forward_context,
                num_tokens_padded,
                self.vllm_config,
                self.speculative_config,
            )

    def _model_forward(
        self,
        num_tokens_padded: int,
        input_ids: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        prepare_engram_outside_model: bool = False,
        **model_kwargs: dict[str, Any],
    ):
        assert self.model is not None
        forward_context = get_forward_context()
        assert forward_context is not None

        model_inputs: dict[str, Any] = {
            "input_ids": input_ids,
            "positions": positions,
            "intermediate_tensors": intermediate_tensors,
            "inputs_embeds": inputs_embeds,
            **model_kwargs,
        }
        try:
            if self.engram_enabled:
                assert self.engram_lookback_token_ids is not None
                assert self.engram_lookback_dead_mask is not None
                assert self.engram_current_dead_mask is not None
                if self.ascend_config.multistream_engram_overlap:
                    # Reuse the runner's device request mapping. FULL replay
                    # reads fixed-capacity history and mask buffers; only the
                    # model's token dimension selects the active graph gear.
                    real_tokens = self._engram_num_tokens
                    self.req_indices.gpu[real_tokens:num_tokens_padded].zero_()
                    self.query_pos.gpu[real_tokens:num_tokens_padded].zero_()
                    self.engram_current_dead_mask.gpu[real_tokens:num_tokens_padded].fill_(True)
                    single_token_per_request = (
                        getattr(self, "num_spec_tokens", 0) <= 0
                        and self._engram_num_reqs > 0
                        and real_tokens == self._engram_num_reqs
                        and num_tokens_padded
                        <= self.engram_lookback_token_ids.gpu.shape[0]
                    )
                    model_inputs.update(
                        engram_request_ids=self.req_indices.gpu,
                        engram_local_positions=self.query_pos.gpu,
                        engram_lookback_token_ids=self.engram_lookback_token_ids.gpu,
                        engram_lookback_dead_mask=self.engram_lookback_dead_mask.gpu,
                        engram_current_dead_mask=self.engram_current_dead_mask.gpu,
                        engram_single_token_per_request=single_token_per_request,
                    )
                else:
                    num_reqs = self._engram_num_reqs
                    engram_inputs = {
                        "engram_padded_tokens": num_tokens_padded,
                        "engram_query_start_loc": self.query_start_loc.cpu[
                            : num_reqs + 1
                        ],
                        "engram_lookback_token_ids": self.engram_lookback_token_ids.gpu[
                            :num_reqs
                        ],
                        "engram_lookback_dead_mask": self.engram_lookback_dead_mask.gpu[
                            :num_reqs
                        ],
                        "engram_current_dead_mask": self.engram_current_dead_mask.gpu[
                            : self._engram_num_tokens
                        ],
                    }
                    runtime_mode = getattr(
                        forward_context, "cudagraph_runtime_mode", CUDAGraphMode.NONE
                    )
                    if (
                        runtime_mode == CUDAGraphMode.FULL
                        or prepare_engram_outside_model
                    ):
                        # The explicit single-stream fallback retains its stable
                        # lookup-input interface. Multistream captures the native
                        # fetch/wait operators inside forward instead.
                        prepare_engram = getattr(
                            self.model, "prepare_engram_inputs", None
                        )
                        if prepare_engram is None:
                            raise RuntimeError(
                                "DeepSeek V4.1 Engram model is missing its external input pre-hook"
                            )
                        model_inputs.update(
                            prepare_engram(
                                input_ids,
                                positions,
                                num_tokens_padded,
                                query_start_loc=engram_inputs[
                                    "engram_query_start_loc"
                                ],
                                lookback_token_ids=engram_inputs[
                                    "engram_lookback_token_ids"
                                ],
                                lookback_dead_mask=engram_inputs[
                                    "engram_lookback_dead_mask"
                                ],
                                current_dead_mask=engram_inputs[
                                    "engram_current_dead_mask"
                                ],
                            )
                        )
                    else:
                        # Eager prefill/decode performs hash and fetch from the
                        # model forward itself. The runner owns only raw history
                        # and fixed-capacity routing inputs.
                        model_inputs.update(engram_inputs)
            run_model = partial(self.model, **model_inputs)

            if self.enable_enpu:
                # Soft segmentation requires event.record before event.wait.
                self._update_full_graph_params_if_needed(
                    forward_context, num_tokens_padded
                )
                hidden_states = run_model()
            else:
                hidden_states = run_model()
                self._update_full_graph_params_if_needed(
                    forward_context, num_tokens_padded
                )
        except BaseException:
            self._engram_history_advance_pending = False
            abort_engram = getattr(self.model, "abort_engram", None)
            if self.engram_enabled and callable(abort_engram):
                try:
                    abort_engram()
                except BaseException:
                    logger.exception(
                        "FOR-ENGRAM abort failed; preserving the model forward error"
                    )
            raise

        release_engram = getattr(self.model, "release_engram", None)
        if self.engram_enabled and callable(release_engram):
            try:
                release_engram()
            except BaseException:
                self._engram_history_advance_pending = False
                abort_engram = getattr(self.model, "abort_engram", None)
                if callable(abort_engram):
                    try:
                        abort_engram()
                    except BaseException:
                        logger.exception(
                            "FOR-ENGRAM abort failed after release error"
                        )
                raise
        if self._engram_history_advance_pending:
            try:
                self._advance_engram_history(self._engram_num_reqs)
            finally:
                self._engram_history_advance_pending = False
        return hidden_states

    def _prepare_device_metadata_for_forward(
        self, cudagraph_runtime_mode: CUDAGraphMode
    ) -> DeviceMetadataExecutor | None:
        executor = self.device_metadata_executor
        if executor is None or not executor.submission_in_flight:
            return None
        if cudagraph_runtime_mode == CUDAGraphMode.FULL and not executor.uses_external_events:
            raise RuntimeError("Full-graph device metadata requires external events")
        return executor

    def _pad_for_sequence_parallelism(self, num_scheduled_tokens: int) -> int:
        # Pad tokens to multiple of tensor_parallel_size when
        # enabled collective fusion for SP
        tp_size = self.vllm_config.parallel_config.tensor_parallel_size
        # Native MoE SP and DSA-CP shard tokens at different boundaries, but
        # both require equal token counts on every TP rank.
        if enable_sp(self.vllm_config) or enable_dsa_cp():
            return round_up(num_scheduled_tokens, tp_size)
        return num_scheduled_tokens

    # Keep PP intermediate tensors local to the sequence-parallel shard.
    def sync_and_slice_intermediate_tensors(
        self,
        num_tokens: int,
        intermediate_tensors: IntermediateTensors | None,
        sync_self: bool,
    ) -> IntermediateTensors:
        assert self.intermediate_tensors is not None
        tp = self.vllm_config.parallel_config.tensor_parallel_size

        if sync_self:
            assert intermediate_tensors is not None
            for k, v in intermediate_tensors.items():
                copy_len = (num_tokens + tp - 1) // tp if enable_sp() else num_tokens
                if k not in self.intermediate_tensors.tensors:
                    base_tensor = self.intermediate_tensors["hidden_states"]
                    self.intermediate_tensors[k] = v.new_empty(
                        (base_tensor.shape[0], *v.shape[1:])
                    )
                self.intermediate_tensors[k][:copy_len].copy_(
                    v[:copy_len], non_blocking=True
                )

        return IntermediateTensors(
            {
                k: v[: (num_tokens + tp - 1) // tp]
                if enable_sp()
                else v[:num_tokens]
                for k, v in self.intermediate_tensors.items()
            }
        )

    def sync_and_gather_intermediate_tensors(
        self,
        num_tokens: int,
        intermediate_tensors: IntermediateTensors | None,
        sync_self: bool,
    ) -> IntermediateTensors:
        # vLLM renamed sync_and_slice to sync_and_gather.
        return self.sync_and_slice_intermediate_tensors(
            num_tokens, intermediate_tensors, sync_self
        )

    def _determine_batch_execution_and_padding(
        self,
        num_tokens: int,
        num_reqs: int,
        num_scheduled_tokens_np: np.ndarray,
        max_num_scheduled_tokens: int,
        use_cascade_attn: bool,
        allow_microbatching: bool = False,
        force_eager: bool = False,
        # For cudagraph capture TODO(lucas): Refactor how we capture cudagraphs (will
        # be improved in model runner v2)
        force_uniform_decode: bool | None = None,
        force_has_lora: bool | None = None,
        force_num_active_loras: int | None = None,
        num_encoder_reqs: int = 0,
        is_dummy_run: bool = False,
        use_runtime_dp_policy: bool = True,
    ) -> tuple[CUDAGraphMode, BatchDescriptor, bool, torch.Tensor | None, CUDAGraphStat | None]:
        num_tokens_padded = self._pad_for_sequence_parallelism(num_tokens)
        # A stateful P/D handoff can use a uniform decode graph even at
        # prompt_len - 1 computed tokens. Keep first-token prefills out.
        has_initial_state = np.all(self.input_batch.num_computed_tokens_cpu[:num_reqs] > 0)
        uniform_decode = (
            (
                has_initial_state
                and (max_num_scheduled_tokens == self.uniform_decode_query_len)
                and (num_tokens == max_num_scheduled_tokens * num_reqs)
            )
            if force_uniform_decode is None
            else force_uniform_decode
        )
        # Encoder-decoder models only support CG for decoder_step > 0 (no enc_output
        # is present). Also, chunked-prefill is disabled, so batch are uniform.
        has_encoder_output = self.model_config.is_encoder_decoder and num_encoder_reqs > 0
        num_active_loras = (
            force_num_active_loras
            if force_num_active_loras is not None
            else len(self.input_batch.lora_id_to_lora_request)
        )
        has_lora = num_active_loras > 0 if force_has_lora is None else force_has_lora

        # ruff: noqa: E731
        def dispatch_cudagraph(num_tokens, disable_full=False, valid_modes=None):
            if force_eager:
                return (CUDAGraphMode.NONE, BatchDescriptor(num_tokens_padded))

            return self.cudagraph_dispatcher.dispatch(
                num_tokens=num_tokens,
                has_lora=has_lora,
                uniform_decode=uniform_decode,
                valid_modes=valid_modes,
                invalid_modes={CUDAGraphMode.FULL} if disable_full else None,
                num_active_loras=num_active_loras,
            )

        cudagraph_mode, batch_descriptor = dispatch_cudagraph(num_tokens_padded, use_cascade_attn or has_encoder_output)
        num_tokens_padded = batch_descriptor.num_tokens
        if enable_sp(self.vllm_config):
            assert batch_descriptor.num_tokens % self.vllm_config.parallel_config.tensor_parallel_size == 0, (
                "Sequence parallelism requires num_tokens to be a multiple of tensor parallel size"
            )
        # Extra coordination when running data-parallel since we need to coordinate
        # across ranks
        should_ubatch, num_tokens_across_dp = False, None
        if self.vllm_config.parallel_config.data_parallel_size > 1:
            _, num_tokens_across_dp, synced_cudagraph_mode = self._sync_metadata_across_dp(
                num_tokens=num_tokens_padded,
                cudagraph_mode=cudagraph_mode,
                allow_dp_padding=((cudagraph_mode != CUDAGraphMode.NONE)
                                  or enable_sp(self.vllm_config)
                                  or oproj_tp_enable()
                                  or embedding_tp_enable()),
                is_dummy_run=is_dummy_run,
                use_runtime_dp_policy=use_runtime_dp_policy,
            )

            # Extract DP padding if there is any
            if num_tokens_across_dp is not None:
                dp_rank = self.parallel_config.data_parallel_rank
                num_tokens_padded = int(num_tokens_across_dp[dp_rank].item())
                # Re-dispatch with DP padding
                cudagraph_mode, batch_descriptor = dispatch_cudagraph(
                    num_tokens_padded,
                    valid_modes={synced_cudagraph_mode},
                )
                # Assert to make sure the agreed upon token count is correct otherwise
                # num_tokens_across_dp will no-longer be valid
                assert batch_descriptor.num_tokens == num_tokens_padded
        cudagraph_stats = None
        if self.vllm_config.observability_config.cudagraph_metrics:
            cudagraph_stats = CUDAGraphStat(
                num_unpadded_tokens=num_tokens,
                num_padded_tokens=batch_descriptor.num_tokens,
                num_paddings=batch_descriptor.num_tokens - num_tokens,
                runtime_mode=str(cudagraph_mode),
            )

        return (
            cudagraph_mode,
            batch_descriptor,
            should_ubatch,
            num_tokens_across_dp,
            cudagraph_stats,
        )

    def _build_attention_metadata(
        self,
        num_tokens: int,
        num_reqs: int,
        max_query_len: int,
        num_tokens_padded: int | None = None,
        num_reqs_padded: int | None = None,
        ubatch_slices: UBatchSlices | None = None,
        logits_indices: torch.Tensor | None = None,
        use_spec_decode: bool = False,
        for_cudagraph_capture: bool = False,
        num_scheduled_tokens: dict[str, int] | None = None,
        num_scheduled_tokens_np: np.ndarray | None = None,
        cascade_attn_prefix_lens: list[list[int]] | None = None,
        skip_gdn_state_update: bool = False,
        cudagraph_runtime_mode: CUDAGraphMode | None = None,
        batch_descriptor: BatchDescriptor | None = None,
        single_request_contiguous_positions: bool = False,
    ) -> tuple[PerLayerAttnMetadata, CommonAttentionMetadata | None]:
        """
        :return: tuple[attn_metadata, spec_decode_common_attn_metadata]
        """
        # Attention metadata is not needed for attention free models
        if len(self.kv_cache_config.kv_cache_groups) == 0:
            return {}, None
        num_tokens_padded = num_tokens_padded or num_tokens
        num_reqs_padded = num_reqs_padded or num_reqs
        fused_v41_builders = False
        if (
            getattr(self, "_v41_fused_input_ready", False)
            and single_request_contiguous_positions
            and num_reqs == num_reqs_padded == 1
            and num_tokens == num_tokens_padded == STEP_TOKENS
            and not for_cudagraph_capture
            and not skip_gdn_state_update
            and ubatch_slices is None
        ):
            fused_v41_builders = self._v41_step_metadata.builders(self)
        # Exposed for hostprobe; this flag is recomputed even on dummy/capture.
        self._v41_fused_builders_ready = fused_v41_builders
        if self.sparse_kv_offload_enabled:
            update_sparse_kv_offload_metadata(
                num_tokens,
                num_reqs,
                num_tokens_padded,
                num_reqs_padded,
                self.input_batch.req_ids[:num_reqs],
                self.query_start_loc,
                self._offload_req_ids_tensor,
                self._offload_token_to_req,
            )
        attn_metadata: PerLayerAttnMetadata = {}
        device_metadata_tasks: list[DeviceMetadataTask] | None = (
            [] if self.device_metadata_executor is not None else None
        )
        if ubatch_slices is not None:
            attn_metadata = [dict() for _ in range(len(ubatch_slices))]

        if for_cudagraph_capture:
            # For some attention backends (e.g. FA) with sliding window models we need
            # to make sure the backend see a max_seq_len that is larger to the sliding
            # window size when capturing to make sure the correct kernel is selected.
            max_seq_len = self.max_model_len
        else:
            max_seq_len = self.optimistic_seq_lens_cpu.numpy()[:num_reqs].max().item()


        kv_cache_groups = self.kv_cache_config.kv_cache_groups

        def _get_dcp_metadata(block_table_tensor):
            if not self.use_dcp:
                return None, block_table_tensor

            fixed_decode_seq_lens_cpu = None
            if self.use_async_spec_decode:
                fixed_decode_seq_lens_cpu = self.optimistic_seq_lens_cpu[:num_reqs].numpy()

            assert num_reqs_padded is not None
            return self.dcp_manager.generate_dcp_metadata(
                num_tokens,
                self.query_lens,
                self.input_batch,
                num_scheduled_tokens_np,
                block_table_tensor,
                num_reqs_padded,
                num_reqs,
                fixed_decode_seq_lens_cpu,
            )

        def _get_block_table_and_slot_mapping(
            kv_cache_gid: int,
        ):
            assert num_reqs_padded is not None and num_tokens_padded is not None
            kv_cache_spec = kv_cache_groups[kv_cache_gid].kv_cache_spec
            if isinstance(kv_cache_spec, EncoderOnlyAttentionSpec):
                blk_table_tensor = torch.zeros(
                    (num_reqs_padded, 1),
                    dtype=torch.int32,
                    device=self.device,
                )
                slot_mapping = torch.zeros(
                    (num_tokens_padded,),
                    dtype=torch.int64,
                    device=self.device,
                )
            else:
                blk_table = self.input_batch.block_table[kv_cache_gid]
                slot_mapping = blk_table.slot_mapping.gpu[:num_tokens_padded]
                blk_table_tensor = blk_table.get_device_tensor()[:num_reqs_padded]
                # Fill unused with -1. Needed for reshape_and_cache in full cuda
                # graph mode. `blk_table_tensor` -1 to match mamba PAD_SLOT_ID
                slot_mapping[num_tokens:num_tokens_padded].fill_(-1)
                blk_table_tensor[num_reqs:num_reqs_padded].fill_(0)
            if self.model_config.enable_return_routed_experts and kv_cache_gid == 0:
                if self.routed_experts_initialized:
                    # snapshot slot_mapping into a private device
                    # buffer so the next ``_prepare_inputs`` does not
                    # overwrite it while D2H is still pending.
                    n = slot_mapping.shape[0]
                    self.routed_experts_slot_mapping_device[:n].copy_(
                        slot_mapping
                    )
            return blk_table_tensor, slot_mapping

        block_table_gid_0, slot_mapping_gid_0 = _get_block_table_and_slot_mapping(0)
        self.long_seq_metadata, block_table_gid_0 = _get_dcp_metadata(block_table_gid_0)
        num_computed_tokens_cpu = getattr(
            self,
            "_private_circle_compute_starts_cpu",
            self.input_batch.num_computed_tokens_cpu_tensor,
        )[:num_reqs_padded]
        num_prompt_tokens_cpu = self.input_batch.num_prompt_tokens_cpu_tensor[
            :num_reqs_padded
        ]
        is_prefilling = num_computed_tokens_cpu < num_prompt_tokens_cpu
        is_prefilling[num_reqs:] = False
        seq_lens_cpu = self.optimistic_seq_lens_cpu[:num_reqs_padded]
        if self.use_async_spec_decode:
            # GPU tensors are authoritative in async mode.
            seq_lens_cpu = None
            num_computed_tokens_cpu = None

        req_doc_ranges = None
        if self.is_mm_prefix_lm:
            req_doc_ranges = {}
            hf_text_config = self.model_config.hf_text_config
            span_pad_modulus = getattr(
                hf_text_config,
                "mm_prefix_span_leading_pad_modulus",
                4 if getattr(hf_text_config, "vision_n_layers", 0) > 0 else 0,
            )
            for req_id in self.input_batch.req_ids:
                image_doc_ranges = []
                req_state = self.requests[req_id]
                for mm_feature in req_state.mm_features:
                    if mm_feature.modality == "audio":
                        continue
                    pos_info = mm_feature.mm_position
                    if span_pad_modulus:
                        leading_pad = (
                            span_pad_modulus
                            - 1
                            - pos_info.offset % span_pad_modulus
                        )
                        image_doc_ranges.append(
                            (
                                pos_info.offset + leading_pad,
                                pos_info.offset + pos_info.length - 1,
                            )
                        )
                    else:
                        image_doc_ranges.extend(
                            pos_info.extract_embeds_range()
                        )
                req_idx = self.input_batch.req_id_to_index[req_id]
                req_doc_ranges[req_idx] = image_doc_ranges

        cm_base = AscendCommonAttentionMetadata(
            query_start_loc=self.query_start_loc.gpu[: num_reqs_padded + 1],
            query_start_loc_cpu=self.query_start_loc.cpu[: num_reqs_padded + 1],
            seq_lens=self.seq_lens[:num_reqs_padded],
            # Always pass optimistic_seq_lens_cpu via _seq_lens_cpu so NPU
            # attention backends can get CPU seq_lens without GPU->CPU sync.
            # This is separate from seq_lens_cpu (None in async) which eagle
            # proposer checks to distinguish async/non-async behavior.
            _seq_lens_cpu=self.optimistic_seq_lens_cpu[:num_reqs_padded],
            seq_lens_cpu_upper_bound=self.optimistic_seq_lens_cpu[:num_reqs_padded],
            # TODO
            seq_lens_cpu=seq_lens_cpu,
            # TODO
            # num_computed_tokens_cpu=self.input_batch.num_computed_tokens_cpu_tensor[:num_reqs_padded],
            num_computed_tokens_cpu=num_computed_tokens_cpu,
            num_reqs=num_reqs_padded,
            num_actual_tokens=num_tokens,
            max_query_len=max_query_len,
            max_seq_len=max_seq_len,
            block_table_tensor=block_table_gid_0,
            slot_mapping=slot_mapping_gid_0,
            causal=True,
            is_prefilling=is_prefilling,
            num_input_tokens=num_tokens_padded,
            actual_seq_lengths_q=self.actual_seq_lengths_q,
            positions=self.positions,
            positions_cpu=None,
            single_request_contiguous_positions=(
                single_request_contiguous_positions
                and num_reqs == num_reqs_padded == 1
                and num_tokens == num_tokens_padded
                and not for_cudagraph_capture
            ),
            attn_state=self.attn_state,
            decode_token_per_req=self.decode_token_per_req,
            context_parallel_metadata=self.long_seq_metadata,
            group_len = self.group_len.gpu[:num_reqs_padded],
            group_key_idx = self.group_key_idx.gpu[:num_reqs_padded],
            group_key_cache_idx = self.group_key_cache_idx.gpu[:num_reqs_padded],
            req_ids_tensor=(
                self._offload_req_ids_tensor.gpu[:num_reqs_padded]
                if self._offload_req_ids_tensor is not None
                else None
            ),
            token_to_req=(
                self._offload_token_to_req.gpu[:num_tokens_padded]
                if self._offload_token_to_req is not None
                else None
            ),
            mm_req_doc_ranges=req_doc_ranges,
        )

        if logits_indices is not None and self.cache_config.kv_sharing_fast_prefill:
            cm_base.num_logits_indices = logits_indices.size(0)
            cm_base.logits_indices_padded = self._prepare_kv_sharing_fast_prefill(logits_indices)

        if self._private_circle_active:
            metadata_by_req = getattr(self, "_private_circle_metadata_by_req", {})
            (
                bounded_replay_start_np,
                persistent_start_np,
                draft_write_start_np,
            ) = build_private_circle_step_vectors(
                self.input_batch.req_ids, metadata_by_req, num_reqs, num_reqs_padded
            )
            # `draft_write_start` is read on device while this step's metadata
            # is built (the DSpark window mask), so it always needs a device
            # copy. The other two are only used by the prefill plan, so
            # pure-decode steps skip them. All copies use the pinned
            # non-blocking helper to avoid a per-step stream drain.
            cm_base.private_circle_draft_write_start = private_circle_step_vector_to_device(
                draft_write_start_np, self.device
            )
            cm_base.private_circle_allocation_ids_cpu = (
                self.input_batch.block_table.private_circle_allocation_ids[:num_reqs_padded]
            )
            cm_base.private_circle_bounded_replay_start_cpu = bounded_replay_start_np
            cm_base.private_circle_persistent_start_cpu = persistent_start_np
            if bool(is_prefilling[:num_reqs].any()):
                cm_base.private_circle_bounded_replay_start = private_circle_step_vector_to_device(
                    bounded_replay_start_np, self.device
                )
                cm_base.private_circle_persistent_start = private_circle_step_vector_to_device(
                    persistent_start_np, self.device
                )
            # Host-side row identity for the decode-first violation log.
            cm_base.private_circle_req_ids = list(self.input_batch.req_ids[:num_reqs])
            if num_computed_tokens_cpu is not None:
                cm_base.private_circle_num_computed = (
                    num_computed_tokens_cpu[:num_reqs].tolist()
                )
                cm_base.private_circle_num_prompt = (
                    num_prompt_tokens_cpu[:num_reqs].tolist()
                )
            # Host mirror of the tensors above; skips async device tasks on
            # bounded replay steps and all GPU read-backs otherwise.
            cm_base.private_circle_has_bounded_replay = self._private_circle_has_bounded_replay
            # Pool-side ring geometry: the impl cross-checks its own
            # derivation against this value (a mismatch would silently
            # corrupt the ring).
            cm_base.private_circle_blocks_per_allocation = getattr(
                self, "_private_circle_blocks_per_allocation", None)

        def _build_attn_group_metadata(
            kv_cache_gid: int,
            attn_gid: int,
            common_attn_metadata: CommonAttentionMetadata,
            common_ratio_to_sas_metadata: dict,
            common_v41_metadata: dict,
            ubid: int | None = None,
        ) -> None:
            attn_group = self.attn_groups[kv_cache_gid][attn_gid]
            builder = attn_group.get_metadata_builder(ubid or 0)
            is_gdn_noop = skip_gdn_state_update and isinstance(
                builder,
                GDNAttentionMetadataBuilder,
            )
            if is_gdn_noop:
                # Dummy-run callers coalesce this; fall back to the unpadded
                # batch size instead of asserting in the execute path.
                gdn_num_reqs = (
                    num_reqs if num_reqs_padded is None else num_reqs_padded
                )
                # Idle DP dummy: keep captured GDN tensor ranks for graph
                # replay/collectives. num_actual_tokens=0 is the kernel no-op
                # (ops slice mixed_qkv[:0]); query_start_loc is a zero-filled
                # prefix sized to the graph, not a real token schedule.
                common_attn_metadata = replace(
                    common_attn_metadata,
                    query_start_loc=self.gdn_query_start_loc.gpu[
                        : gdn_num_reqs + 1
                    ],
                    query_start_loc_cpu=self.gdn_query_start_loc.cpu[
                        : gdn_num_reqs + 1
                    ],
                    num_actual_tokens=0,
                    max_query_len=0,
                    is_prefilling=(
                        torch.zeros_like(common_attn_metadata.is_prefilling)
                        if common_attn_metadata.is_prefilling is not None
                        else None
                    ),
                )
            device_metadata_provider = (
                self.device_metadata_providers.get(id(builder))
                if self.device_metadata_providers is not None
                else None
            )
            cascade_attn_prefix_len = (
                cascade_attn_prefix_lens[kv_cache_gid][attn_gid] if cascade_attn_prefix_lens else 0
            )

            extra_attn_metadata_args = {}
            if (
                use_spec_decode
                and isinstance(builder, GDNAttentionMetadataBuilder)
                and not is_gdn_noop
            ):
                assert ubid is None, "UBatching not supported with GDN yet"
                extra_attn_metadata_args = dict(
                    num_accepted_tokens=self.num_accepted_tokens.gpu[:num_reqs_padded],
                    num_decode_draft_tokens_cpu=self.num_decode_draft_tokens.cpu[:num_reqs_padded],
                )

            if isinstance(builder, (AscendDSAMetadataBuilder, AscendDSACPMetadataBuilder)):
                if for_cudagraph_capture:
                    common_ratio_to_sas_metadata = {}
                extra_attn_metadata_args = dict(
                    num_actual_reqs=num_reqs,
                    common_ratio_to_sas_metadata=common_ratio_to_sas_metadata,
                    full_graph_mode=cudagraph_runtime_mode == CUDAGraphMode.FULL,
                )
            elif isinstance(builder, DeepseekV41MetadataBuilder):
                extra_attn_metadata_args = dict(
                    num_actual_reqs=num_reqs,
                    skip_ring_state_update=skip_gdn_state_update,
                    common_v41_metadata=common_v41_metadata,
                    common_v41_coordinate_cache=common_v41_coordinate_cache,
                    fused_step_metadata=fused_v41_builders,
                    fa_metadata_shared=fa_metadata_shared,
                    full_graph_mode=cudagraph_runtime_mode == CUDAGraphMode.FULL,
                )
            if (for_cudagraph_capture
                    and not isinstance(builder, (
                        AscendDSAMetadataBuilder,
                        AscendDSACPMetadataBuilder,
                        AscendSFADCPMetadataBuilder,
                        DeepseekV41MetadataBuilder,
                    ))):
                attn_metadata_i = builder.build_for_cudagraph_capture(common_attn_metadata)
            else:
                attn_metadata_i = builder.build(
                    common_prefix_len=cascade_attn_prefix_len,
                    common_attn_metadata=common_attn_metadata,
                    **extra_attn_metadata_args,
                )
                # Retain this step's V4.1 private-circle plan for consumers
                # that must not depend on the model's module tree (the DSpark
                # drafter's tail-window context layout reads it from here).
                step_plan = common_v41_metadata.get("private_circle_plan")
                if step_plan is not None and getattr(
                    self, "_step_private_circle_plan", None
                ) is None:
                    self._step_private_circle_plan = step_plan
                # NOTE(zxr): Due to the Triton operator does not deal with -1 padding in FullGraph mode,
                # the padding needs to be changed from -1 to 0 to avoid writing invalid mamba block.
                if self.vllm_config.compilation_config.cudagraph_mode.has_full_cudagraphs() \
                    and isinstance(builder, GDNAttentionMetadataBuilder) and attn_metadata_i.num_prefills == 0:
                    if attn_metadata_i.num_decodes == 0 and attn_metadata_i.num_spec_decodes > 0:
                        attn_metadata_i.spec_state_indices_tensor[attn_metadata_i.num_spec_decodes:].fill_(0)
            if device_metadata_provider is not None:
                assert device_metadata_tasks is not None
                device_metadata_tasks.extend(device_metadata_provider.take_device_metadata_tasks())
            if isinstance(builder, AscendDSAMetadataBuilder):
                common_ratio_to_sas_metadata = builder.common_ratio_to_sas_metadata  # type: ignore[assignment]

            if ubid is None:
                assert isinstance(attn_metadata, dict)
                attn_metadata_dict = attn_metadata
            else:
                assert isinstance(attn_metadata, list)
                attn_metadata_dict = attn_metadata[ubid]

            for layer_name in attn_group.layer_names:
                attn_metadata_dict[layer_name] = attn_metadata_i

        # Prepare the attention metadata for each KV cache group and make layers
        # in the same group share the same metadata.
        common_ratio_to_sas_metadata: dict[Any, Any] = {}
        # Coordinate inputs depend on the shared query/sequence tensors, not
        # on the KV plane. Keep this cache only for the current build call.
        common_v41_coordinate_cache: dict | None = {} if num_reqs == 1 else None
        spec_decode_common_attn_metadata = None
        fa_metadata_shared: dict[str, Any] = {}
        # Reset the tail-window handoff before rebuilding this step's
        # per-group metadata: steps without prefill rows produce no plan.
        self._step_private_circle_plan = None
        for kv_cache_gid, kv_cache_group in enumerate(self.kv_cache_config.kv_cache_groups):
            # V4.1 cache coordinates are shared only inside one framework KV
            # cache group. This lets a source's LongKV and Indexer reuse the
            # same [T, 2] mapping without aliasing any SWA group's mapping.
            common_v41_metadata: dict[str, Any] = {}
            cm = copy(cm_base)  # shallow copy
            # Basically only the encoder seq_lens, block_table and slot_mapping change
            # for each kv_cache_group.
            cm.encoder_seq_lens, cm.encoder_seq_lens_cpu = self._get_encoder_seq_lens(
                num_scheduled_tokens or {},
                kv_cache_group.kv_cache_spec,
                num_reqs_padded,
            )

            # Now, query_start_loc is padded.
            # But gdn needs an unpadded one.
            # gdn_query_start_loc is an unpadded version of query_start_loc.
            # TODO delete it if fia's check is removed.
            if self._has_gdn:
                attn_group = self.attn_groups[kv_cache_gid][0]
                builder = attn_group.get_metadata_builder(0)
                if isinstance(builder, GDNAttentionMetadataBuilder):
                    cm.query_start_loc_cpu = self.gdn_query_start_loc.cpu[: num_reqs_padded + 1]
                    cm.query_start_loc = self.gdn_query_start_loc.gpu[: num_reqs_padded + 1]

            if kv_cache_gid > 0:
                cm.block_table_tensor, cm.slot_mapping = _get_block_table_and_slot_mapping(
                    kv_cache_gid
                )
            if self.speculative_config and isinstance(self.drafter, (AscendStep3p5MTPProposer, AscendDSparkProposer)):
                # step3p5 MTP draft layers span multiple KV cache groups; capture
                # each group's block table / slot mapping so the proposer can
                # build per-step attention metadata for the active MTP layer.
                self.drafter.set_per_group_attn_metadata(
                    kv_cache_gid, cm.block_table_tensor, cm.slot_mapping)
            if self.speculative_config and spec_decode_common_attn_metadata is None:
                if isinstance(self.drafter, AscendEagleProposer | AscendDraftModelProposer | AscendDflashProposer 
                    | AscendDSparkProposer):
                    if self.drafter.attn_layer_names[0] in kv_cache_group.layer_names:
                        spec_decode_common_attn_metadata = cm
                elif isinstance(self.drafter, AscendExtractHiddenStatesProposer):
                    if self.drafter.kv_cache_gid == kv_cache_gid:
                        spec_decode_common_attn_metadata = cm
                else:
                    spec_decode_common_attn_metadata = cm
            # Pure draft groups are rebuilt per drafting step via
            # build_for_drafting; their target-forward metadata is never
            # consumed, so skip the per-group builder pass. The drafter's
            # per-group table capture above must still run.
            group_specs = getattr(kv_cache_group.kv_cache_spec, "kv_cache_specs", None)
            if group_specs and all(
                is_v41_draft_swa_spec(s) for s in group_specs.values()
            ):
                continue
            for attn_gid in range(len(self.attn_groups[kv_cache_gid])):
                # The folded indexer twin is written by indexer_prologue_k or
                # the D-side import mirror; nothing in the forward pass
                # consumes its attention metadata. Folded twins share the
                # mixed "full" group with their token-indexed siblings (their
                # planes are packed into the same slot), so the skip must
                # happen at the attention-group granularity, not per
                # kv-cache-group.
                if isinstance(
                    self.attn_groups[kv_cache_gid][attn_gid].kv_cache_spec,
                    DeepseekV41IndexerFoldedSpec,
                ):
                    continue
                _build_attn_group_metadata(
                    kv_cache_gid,
                    attn_gid,
                    cm,
                    common_ratio_to_sas_metadata,
                    common_v41_metadata,
                )
        if req_doc_ranges is not None:
            if isinstance(attn_metadata, list):
                for ub_metadata in attn_metadata:
                    for _metadata in ub_metadata.values():
                        _metadata.mm_prefix_range = req_doc_ranges  # type: ignore[attr-defined]
            else:
                for _metadata in attn_metadata.values():
                    _metadata.mm_prefix_range = req_doc_ranges  # type: ignore[attr-defined]

        if spec_decode_common_attn_metadata is not None and (
            num_reqs != num_reqs_padded or num_tokens != num_tokens_padded
        ):
            # Currently the drafter still only uses piecewise cudagraphs (and modifies
            # the attention metadata in directly), and therefore does not want to use
            # padded attention metadata.
            spec_decode_common_attn_metadata = spec_decode_common_attn_metadata.unpadded(num_tokens, num_reqs)
        if device_metadata_tasks:
            assert self.device_metadata_executor is not None
            self.device_metadata_executor.submit(
                device_metadata_tasks,
                batch_descriptor if cudagraph_runtime_mode == CUDAGraphMode.FULL else None,
            )
        return attn_metadata, spec_decode_common_attn_metadata

    def _should_build_dummy_attn_metadata(
        self,
        force_attention: bool = False,
        is_profile: bool = False,
        cudagraph_runtime_mode: CUDAGraphMode | None = None,
    ) -> bool:
        """
        Determine whether attention metadata should be built during dummy_run.
        SubClass can override this to add custom conditions.
        """
        # If force_attention is True, we always capture attention, Otherwise,
        # it only happens for cudagraph_runtime_mode=FULL.
        return force_attention or cudagraph_runtime_mode == CUDAGraphMode.FULL

    def _fill_dummy_positions(
        self,
        seq_lens: int,
        num_reqs: int,
        num_tokens: int,
    ) -> None:
        query_start_loc = self.query_start_loc.np[: num_reqs + 1]
        query_lens = np.diff(query_start_loc)
        if int(query_lens.sum()) != num_tokens:
            raise ValueError(
                "Dummy query boundaries must cover the dummy query tokens: "
                f"covered={int(query_lens.sum())}, num_tokens={num_tokens}"
            )
        if np.any(query_lens > seq_lens):
            raise ValueError(
                "Dummy seq_lens must cover every dummy query: "
                f"seq_lens={seq_lens}, query_lens={query_lens.tolist()}"
            )
        self.positions.fill_(0)
        self._dsa_positions_cpu_buf.fill_(0)
        request_start_positions = (
            np.full(num_reqs, seq_lens, dtype=np.int64) - query_lens
        )
        token_start_positions = np.repeat(request_start_positions, query_lens)
        token_offsets = (
            np.arange(num_tokens, dtype=np.int64)
            - np.repeat(query_start_loc[:num_reqs], query_lens)
        )
        self._dsa_positions_np_buf[:num_tokens] = token_start_positions + token_offsets
        self.positions[:num_tokens].copy_(
            self._dsa_positions_cpu_buf[:num_tokens], non_blocking=True
        )

    @torch.inference_mode()
    def _dummy_run(
        self,
        num_tokens: int,
        with_prefill: bool = False,
        cudagraph_runtime_mode: CUDAGraphMode | None = None,
        force_attention: bool = False,
        uniform_decode: bool = False,
        is_profile: bool = False,
        create_mixed_batch: bool = False,
        allow_microbatching: bool = True,
        skip_eplb: bool = False,
        remove_lora: bool = True,
        is_graph_capturing: bool = False,
        num_active_loras: int = 0,
        profile_seq_lens: int | None = None,
        profile_cpp: bool = False,
        skip_gdn_state_update: bool = False,
        use_runtime_dp_policy: bool = True,
        is_dp_dummy: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # only support eager mode and piecewise graph now
        assert cudagraph_runtime_mode is None or cudagraph_runtime_mode.valid_runtime_modes()
        if self.engram_enabled:
            # Idle DP execution can follow a real step whose accepted-prefix
            # commit still reads shared inputs on global_stream. Protect the
            # dummy writes just like the next real _prepare_inputs call.
            self._wait_for_engram_history_commit()
        # If cudagraph_mode.decode_mode() == FULL and
        # cudagraph_mode.separate_routine(). This means that we are using
        # different graphs and/or modes for mixed prefill-decode batches vs.
        # uniform decode batches. A uniform decode batch means that all
        # requests have identical query length, except a potential virtual
        # request (shorter) in the batch account for padding.
        # Uniform decode batch could either be common pure decode, where
        # max_query_len == 1, or speculative decode, where
        # max_query_len == 1 + num_spec_decode_tokens.

        # When setting max_query_len = 1, we switch to and capture the optimized
        # routine of FA2 for pure decode, i.e., Flashdecode + an optimization
        # for GQA/MQA.
        max_query_len = self.uniform_decode_query_len if uniform_decode else num_tokens
        # Set num_scheduled_tokens based on num_tokens and max_num_seqs
        # for dummy run with LoRA so that the num_reqs collectively
        # has num_tokens in total.
        assert num_tokens <= self.scheduler_config.max_num_batched_tokens
        max_num_reqs = self.scheduler_config.max_num_seqs
        if create_mixed_batch:
            raise NotImplementedError("create_mixed_batch is used for warmup deepgemm, vllm-ascend does not need it")
        elif uniform_decode:
            num_reqs = min(max_num_reqs, cdiv(num_tokens, max_query_len))
            num_scheduled_tokens_list = [max_query_len] * num_reqs
            if num_tokens % max_query_len != 0:
                num_scheduled_tokens_list[-1] = num_tokens % max_query_len
        elif profile_cpp:
            num_reqs = 1
            num_scheduled_tokens_list = [num_tokens] * num_reqs
        else:
            num_reqs = min(num_tokens, max_num_reqs)
            min_tokens_per_req = num_tokens // num_reqs
            num_scheduled_tokens_list = [min_tokens_per_req] * num_reqs
            num_scheduled_tokens_list[-1] += num_tokens % num_reqs
        assert sum(num_scheduled_tokens_list) == num_tokens
        assert len(num_scheduled_tokens_list) == num_reqs

        if not is_profile and self.dynamic_eplb:
            self.eplb_updator.forward_before()

        num_scheduled_tokens = np.array(num_scheduled_tokens_list, dtype=np.int32)
        self.query_lens = torch.from_numpy(num_scheduled_tokens)
        num_tokens_unpadded = int(num_scheduled_tokens.sum())
        num_sampled_tokens = np.ones(num_reqs, dtype=np.int32)
        use_runtime_dp_policy = use_runtime_dp_policy and not (is_profile or profile_cpp)
        _cudagraph_mode, batch_desc, _, num_tokens_across_dp, _ = self._determine_batch_execution_and_padding(
            num_tokens=num_tokens_unpadded,
            num_reqs=num_reqs,
            num_scheduled_tokens_np=num_scheduled_tokens,
            max_num_scheduled_tokens=max_query_len,
            use_cascade_attn=False,
            allow_microbatching=allow_microbatching,
            force_eager=is_profile or (cudagraph_runtime_mode == CUDAGraphMode.NONE) or profile_cpp,
            # `force_uniform_decode` is used for cudagraph capture; because for
            # capturing mixed prefill-decode batches, we sometimes use
            # num_tokens == num_reqs which looks like a uniform decode batch to the
            # dispatcher; but we actually want to capture a piecewise cudagraph
            force_uniform_decode=uniform_decode,
            # `force_has_lora` is used for cudagraph capture; because LoRA is
            # activated later in the context manager, but we need to know the
            # LoRA state when determining the batch descriptor for capture
            force_has_lora=num_active_loras > 0,
            force_num_active_loras=num_active_loras,
            is_dummy_run=True,
            use_runtime_dp_policy=use_runtime_dp_policy,
        )
        if cudagraph_runtime_mode is None:
            cudagraph_runtime_mode = _cudagraph_mode
        else:
            assert cudagraph_runtime_mode == _cudagraph_mode, (
                f"Cudagraph runtime mode mismatch in dummy_run. "
                f"Expected {_cudagraph_mode}, but got {cudagraph_runtime_mode}."
            )
        num_tokens_padded = batch_desc.num_tokens
        if num_tokens_across_dp is not None and num_tokens_padded != num_tokens_unpadded:
            num_tokens_across_dp[:] = num_tokens_padded
            if num_tokens_padded < num_tokens_unpadded:
                # An idle DP rank starts with a synthetic uniform-decode batch,
                # but synchronization can select a smaller active-rank shape.
                # Rebuild all logical request metadata to match that shape.
                num_reqs = min(max_num_reqs, cdiv(num_tokens_padded, max_query_len))
                num_scheduled_tokens = np.full(
                    num_reqs,
                    max_query_len,
                    dtype=np.int32,
                )
                num_scheduled_tokens[-1] = num_tokens_padded - max_query_len * (num_reqs - 1)
                num_tokens_unpadded = num_tokens_padded
                num_sampled_tokens = np.ones(num_reqs, dtype=np.int32)
                self.query_lens = torch.from_numpy(num_scheduled_tokens)
                max_query_len = int(num_scheduled_tokens.max())

        num_reqs_padded = batch_desc.num_reqs if batch_desc.num_reqs is not None else num_reqs
        if num_tokens_across_dp is not None and num_tokens_padded > num_tokens_unpadded:
            # Padding was added by CudagraphDispatcher. Keep the logical request
            # metadata and extend only the storage used for padded requests.
            num_scheduled_tokens = num_scheduled_tokens.repeat(num_reqs_padded)

        if self.use_dcp:
            logical_scheduled_tokens = num_scheduled_tokens[:num_reqs]
            self.dcp_manager.init_batch_info(
                logical_scheduled_tokens,
                num_reqs,
                self.input_batch.num_computed_tokens_cpu,
                self.input_batch.num_prompt_tokens,
            )
            if self.speculative_config:
                self.dcp_manager.query_lens_full.cpu[:num_reqs] = torch.from_numpy(logical_scheduled_tokens)
                self.dcp_manager.query_lens_full.copy_to_gpu()

        if self.dynamic_eplb:
            self.update_eplb_heat_collection_status(num_tokens_padded)

        # vllm-ascend does not support ubatch now
        ubatch_slices, ubatch_slices_padded = None, None
        attn_metadata: PerLayerAttnMetadata | None = None
        # _dummy_run shares pinned CPU buffers (seq_lens, query_start_loc,
        # gdn_query_start_loc, etc.) with execute_model. It must participate in
        # the same event protocol so that back-to-back dummy/real steps don't
        # overwrite pinned memory while a prior non_blocking H2D DMA is still
        # reading. Mirrors upstream gpu_model_runner._dummy_run.
        with self.synchronize_input_prep():
            # Build attention metadata for dummy_run
            if self._should_build_dummy_attn_metadata(force_attention, is_profile, cudagraph_runtime_mode):
                if create_mixed_batch:
                    raise NotImplementedError(
                        "create_mixed_batch is used for warmup deepgemm, vllm-ascend does not need it"
                    )
                self.attn_state = AscendAttentionState.DecodeOnly
                if self.speculative_config and self.speculative_config.method == "mtp":
                    # `AscendAttentionState.SpecDecoding` is only designed for mla
                    if self.vllm_config.model_config.use_mla:
                        self.attn_state = AscendAttentionState.SpecDecoding
                    else:
                        self.attn_state = AscendAttentionState.ChunkedPrefill
                # The reason why we use a fixed seq_len rather than max_query_len is that
                # _npu_paged_attention_get_workspace only returns max workspace with specific
                # seq_lens. We use this seq_len only when capturing graph, and still use max_query_len
                # in inference. This will be removed once npu_fused_infer_attention_score
                # outperforms _npu_paged_attention on all cases.
                if profile_seq_lens is not None:
                    seq_lens = profile_seq_lens
                else:
                    seq_lens = (
                        SEQ_LEN_WITH_MAX_PA_WORKSPACE
                        if is_graph_capturing and using_paged_attention(num_tokens, self.vllm_config)
                        else max_query_len
                    )  # type: ignore[assignment]

                self.optimistic_seq_lens_cpu[:num_reqs] = seq_lens
                self.optimistic_seq_lens_cpu[num_reqs:].fill_(0)
                self.seq_lens.copy_(self.optimistic_seq_lens_cpu, non_blocking=True)

                cum_num_tokens = self._get_cumsum_and_arange(
                num_scheduled_tokens, self.query_pos.np)
                self.query_start_loc.np[1 : num_reqs_padded + 1] = cum_num_tokens
                self.query_start_loc.copy_to_gpu()
                if self._has_gdn:
                    if skip_gdn_state_update:
                        self.gdn_query_start_loc.np.fill(0)
                    else:
                        self.gdn_query_start_loc.np[
                            1 : num_reqs_padded + 1
                        ] = cum_num_tokens
                    self.gdn_query_start_loc.copy_to_gpu()

                if not profile_cpp:
                    num_reqs_padded = self._pad_query_start_loc_for_fia(
                        self.query_start_loc,
                        num_tokens_padded,
                        num_reqs_padded,
                        num_reqs,
                        cudagraph_runtime_mode,
                        batch_desc.num_reqs,
                    )

                # Dummy graph runs do not go through _prepare_inputs(), but GDN/Mamba
                # metadata reads block_table[:num_reqs_padded] below. Sync padded
                # rows as well so device-side metadata does not see stale block ids.
                # Dummy requests bypass scheduler allocation. Give each active
                # request a distinct non-null state ID before metadata/capture.
                for gid, group in enumerate(self.kv_cache_config.kv_cache_groups):
                    if skip_gdn_state_update or not is_circular_spec(group.kv_cache_spec):
                        continue
                    if num_reqs >= self.kv_cache_config.num_blocks:
                        raise ValueError("Insufficient ring pages for dummy graph requests")
                    table = self.input_batch.block_table[gid]
                    table.block_table.np[:num_reqs_padded].fill(0)
                    table.block_table.np[:num_reqs, 0] = np.arange(1, num_reqs + 1)
                    context = self.compilation_config.static_forward_context
                    for name in group.layer_names:
                        context[name].kv_cache[0][1:num_reqs + 1].zero_()
                self.input_batch.block_table.commit_block_table(num_reqs_padded)

                # Invalidate real-request slots before attention backends derive
                # or copy their backend-specific metadata for dummy execution.
                if not is_graph_capturing:
                    for kv_cache_gid in range(len(self.kv_cache_config.kv_cache_groups)):
                        blk_table = self.input_batch.block_table[kv_cache_gid]
                        blk_table.slot_mapping.gpu.fill_(-1)

                pad_attn = cudagraph_runtime_mode == CUDAGraphMode.FULL
                # check how to build dummy
                if self.use_compress:
                    self._fill_dummy_positions(
                        seq_lens, num_reqs, num_tokens_unpadded
                    )
                attn_metadata, _ = self._build_attention_metadata(
                    num_tokens=num_tokens_unpadded,
                    num_tokens_padded=num_tokens_padded,
                    num_reqs=num_reqs,
                    num_reqs_padded=num_reqs_padded,
                    max_query_len=max_query_len,
                    ubatch_slices=ubatch_slices_padded if pad_attn else ubatch_slices,
                    for_cudagraph_capture=is_graph_capturing,
                    num_scheduled_tokens_np=num_scheduled_tokens,
                    cudagraph_runtime_mode=cudagraph_runtime_mode,
                    batch_descriptor=batch_desc,
                    skip_gdn_state_update=skip_gdn_state_update,
                )
        with self.maybe_dummy_run_with_lora(
            self.lora_config,
            num_scheduled_tokens,
            num_sampled_tokens,
            remove_lora,
            # TODO: The next line is a temporary workaround
            # to fix the accuracy issue of test_llama32_lora.py,
            # which is introduced by vllm-project/vllm#32005
            num_active_loras=(self.lora_config.max_loras if self.lora_config is not None else num_active_loras),
        ):
            # Make sure padding doesn't exceed max_num_tokens
            assert num_tokens_padded <= self.max_num_tokens
            if (
                (
                    self.supports_mm_inputs
                    and not self.model_config.is_encoder_decoder
                    and not self.model_config.requires_raw_input_tokens
                )
                or self.enable_prompt_embeds
            ):
                input_ids = None
                inputs_embeds = self.inputs_embeds.gpu[:num_tokens_padded]
            else:
                input_ids = self.input_ids.gpu[:num_tokens_padded]
                inputs_embeds = None

            if self.uses_mrope:
                positions = self.mrope_positions.gpu[:, :num_tokens_padded]
            elif self.uses_xdrope_dim > 0:
                positions = self.xdrope_positions.gpu[:, :num_tokens_padded]
            else:
                positions = self.positions[:num_tokens_padded]

            # update global cos, sin
            update_cos_sin(positions)

            if get_pp_group().is_first_rank:
                intermediate_tensors = None
            else:
                # When PP and sequence parallelism are enabled, during dummy_run the estimated space should divide
                # num_tokens by
                # tp_size; otherwise, on non-first PP ranks it would effectively perform an extra all-gather, leading
                # to incorrect memory estimation and potentially causing OOM.
                intermediate_tokens = num_tokens_padded
                if enable_sp():
                    tp_size = get_tensor_model_parallel_world_size()
                    intermediate_tokens = (num_tokens_padded + tp_size - 1) // tp_size
                if self.intermediate_tensors is None:
                    max_actual_tokens = self.max_num_tokens
                    if enable_sp():
                        max_actual_tokens = (self.max_num_tokens + tp_size - 1) // tp_size
                    self.intermediate_tensors = self.model.make_empty_intermediate_tensors(
                        batch_size=max_actual_tokens, dtype=self.dtype, device=self.device
                    )
                intermediate_tensors = IntermediateTensors(
                    {k: v[:intermediate_tokens] for k, v in self.intermediate_tensors.items()}
                )

            need_dummy_logits = not is_profile and lmhead_tp_enable()
            max_num_reqs_across_dp = max_num_reqs * self.uniform_decode_query_len
            # Keep indices on the same device as hidden_states to avoid an
            # implicit synchronous CPU-to-NPU copy during dummy-run indexing.
            dummy_indices = torch.zeros(
                max_num_reqs_across_dp,
                dtype=torch.int32,
                device=self.device,
            )

            def dummy_compute_logits(hidden_states):
                if not need_dummy_logits:
                    return None
                return self.model.compute_logits(hidden_states[dummy_indices])

            def dummy_drafter_compute_logits(hidden_states):
                if not need_dummy_logits or self.drafter is None:
                    return
                if hasattr(self.drafter, "model") and hasattr(self.drafter.model, "compute_logits"):
                    return self.drafter.model.compute_logits(hidden_states[dummy_indices])

            if self.engram_enabled:
                self._prepare_dummy_engram_history(
                    num_reqs,
                    num_scheduled_tokens,
                    num_tokens_padded,
                )

            active_device_metadata_executor = self._prepare_device_metadata_for_forward(cudagraph_runtime_mode)
            dp_moe_policy = self.get_dp_moe_policy(use_runtime_dp_policy=use_runtime_dp_policy)
            # Live DP accompaniment must join the fixed-shape collectives,
            # but contributes no tokens. Capture/warmup keep their synthetic
            # workload; the opt-in flag comes only from no-work entry points.
            mask_dp_dummy = is_dp_dummy and not is_graph_capturing and (
                dp_moe_policy is not None and dp_moe_policy.uses_mc2_mask
            )
            with set_ascend_forward_context(
                attn_metadata,
                self.vllm_config,
                num_tokens=num_tokens_padded,
                num_tokens_across_dp=num_tokens_across_dp,
                in_profile_run=is_profile,
                num_actual_tokens=0 if mask_dp_dummy else num_tokens_padded,
                dp_moe_policy=dp_moe_policy,
                aclgraph_runtime_mode=cudagraph_runtime_mode,
                batch_descriptor=batch_desc,
                model_instance=self.model,
                device_metadata_executor=active_device_metadata_executor,
                has_sinks = self._has_sinks,
                eplb_heat_collection_status=self.eplb_heat_collection_status if self.dynamic_eplb else False,
                skip_compiled=self.engram_enabled and (is_profile or profile_cpp),
            ):
                if not is_graph_capturing and self.ascend_config.enable_force_eplb \
                    and self.vllm_config.model_config.is_moe:
                    build_force_eplb_topk(self.device, self.max_num_tokens)
                outputs = self._model_forward(
                    num_tokens_padded,
                    input_ids,
                    positions,
                    intermediate_tensors,
                    inputs_embeds,
                    prepare_engram_outside_model=self.engram_enabled,
                )
            if active_device_metadata_executor is not None:
                active_device_metadata_executor.release()
            if self.use_aux_hidden_state_outputs:
                hidden_states, _ = outputs
            else:
                hidden_states = outputs
            dummy_compute_logits(hidden_states)

            if self.drafter and not profile_cpp:
                draft_dummy_kwargs = {}
                if isinstance(self.drafter, AscendDSparkProposer):
                    draft_dummy_kwargs["use_runtime_dp_policy"] = use_runtime_dp_policy
                    draft_dummy_kwargs["is_dp_dummy"] = mask_dp_dummy
                self.drafter.dummy_run(
                    num_tokens=num_tokens_padded,
                    with_prefill=with_prefill,
                    num_reqs=num_reqs_padded,
                    num_tokens_across_dp=num_tokens_across_dp,
                    aclgraph_runtime_mode=cudagraph_runtime_mode,
                    batch_descriptor=batch_desc,
                    dummy_compute_logits=dummy_drafter_compute_logits,
                    in_graph_capturing=not force_attention,
                    is_profile=is_profile,
                    **draft_dummy_kwargs,
                )
            if is_profile and self.dynamic_eplb:
                self.eplb_updator.adaptor.clear_all_moe_loads()
            if not is_profile and self.dynamic_eplb:
                self.eplb_updator.forward_end(self.eplb_heat_collection_status)
            self._finalize_dump_data(dump=False)
            if self.use_compress and force_attention:
                self.positions.fill_(0)
                self._dsa_positions_cpu_buf.fill_(0)
            return hidden_states, hidden_states

    @torch.inference_mode()
    def _dummy_sampler_run(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        output = None

        # For profile, have maximum num_reqs and that collectively have
        # maximum num_tokens.
        min_tokens_per_req = self.max_num_tokens // self.max_num_reqs
        num_scheduled_tokens_list = [min_tokens_per_req] * self.max_num_reqs
        num_scheduled_tokens_list[-1] += self.max_num_tokens % self.max_num_reqs
        num_scheduled_tokens = np.array(num_scheduled_tokens_list, dtype=np.int32)
        logit_indices = np.cumsum(num_scheduled_tokens) - 1
        # TODO: need to rum a dummy sampler for generate task
        hidden_states = hidden_states[logit_indices]
        output = self.model.compute_logits(hidden_states)
        return output

    def profile_run(self) -> None:
        self.eplb_warmup()
        if self.sparse_kv_offload_enabled:
            allocate_kv_offload_topk_profile_buffers(
                getattr(self, "kv_cache_spec", None) or self.get_kv_cache_spec(),
                self.vllm_config,
                self.sparse_kv_offload_config,
            )

        mc2_tokens_capacity = get_mc2_tokens_capacity()
        if self.max_num_tokens > mc2_tokens_capacity and select_moe_comm_method(
            mc2_tokens_capacity, self.vllm_config
        ) in {MoECommType.MC2, MoECommType.FUSED_MC2}:
            # Use a call-scoped bypass because skip_compiled would require runner-specific ForwardContext plumbing.
            with disable_compilation(self.get_model()):
                self._dummy_run(mc2_tokens_capacity, with_prefill=True, is_profile=True)
        super().profile_run()

    def eplb_warmup(self):
        if self.dynamic_eplb and not self.is_eplb_warmuped:
            self.is_eplb_warmuped = True
            self.eplb_adaptor = VllmEplbAdaptor(model=self.model)
            self.eplb_loader.set_adator(self.eplb_adaptor)
            self.eplb_updator.set_adaptor(self.eplb_adaptor)
            self.eplb_updator.warm_up_eplb()

    def update_eplb_heat_collection_status(self, num_tokens_padded: int):
        if self.eplb_heat_collection_stage == "prefill":
            # collect eplb heat for prefill requests.
            self.eplb_heat_collection_status = num_tokens_padded > self.eplb_pd_thresholds
        elif self.eplb_heat_collection_stage == "decode":
            # collect eplb heat for decode requests.
            self.eplb_heat_collection_status = num_tokens_padded <= self.eplb_pd_thresholds
        else:
            # collect eplb heat for all requests.
            self.eplb_heat_collection_status =  True

    def load_model(self) -> None:
        load_model_start_time = time.perf_counter()
        logger.info("Starting to load model %s...", self.model_config.model)
        if self.engram_enabled:
            logger.debug(
                "FOR-ENGRAM runner model loading started: model=%s",
                self.model_config.model,
            )

        if self.ascend_config.mix_placement:
            # TODO: Enabling the mix placement in deepseek_v2.py
            # remove this part after the mix placement merged into vllm
            def mock_true():
                return True
            rocm_aiter_ops.is_fusion_moe_shared_experts_enabled = mock_true
            rocm_aiter_ops.is_fused_moe_enabled = mock_true

        with DeviceMemoryProfiler() as m:  # noqa: SIM117
            if self.eplb_enable:
                def mock_pass(param1, param2):
                    return
                from vllm.model_executor.model_loader.default_loader import DefaultModelLoader
                DefaultModelLoader._init_ep_weight_filter = mock_pass
            try:
                self.model: nn.Module = get_model(vllm_config=self.vllm_config)
            except BaseException:
                if self.engram_enabled:
                    logger.exception(
                        "FOR-ENGRAM runner model construction or checkpoint loading failed"
                    )
                raise
            if self.engram_enabled:
                offload_weights = getattr(self.model, "offload_weights", None)
                if not callable(offload_weights):
                    logger.error(
                        "FOR-ENGRAM runner model loading failed: "
                        "offload_weights is not implemented"
                    )
                    raise RuntimeError("Engram model does not implement offload_weights()")
                logger.debug("FOR-ENGRAM runner ElasticBuffer offload started")
                try:
                    offload_weights()
                except BaseException:
                    logger.exception("FOR-ENGRAM runner ElasticBuffer offload failed")
                    raise
                logger.debug("FOR-ENGRAM runner ElasticBuffer offload completed")
            for name, _ in self.model.named_parameters():
                # sinks is a kind of parameter in attention
                # only set in weight name
                # TODO: remove it when fia merge in fiav2
                if "sink" in name:
                    self._has_sinks = True
                    break
            if self.drafter:
                logger.info("Loading drafter model...")
                with get_tp_context(self.drafter):
                    self.drafter.load_model(self.model)

            pp_group = get_pp_group()
            should_configure_aux_hidden_states = (
                self.use_aux_hidden_state_outputs
                if pp_group.world_size == 1
                else self._eagle3_uses_aux_hidden_state()
            )
            if should_configure_aux_hidden_states:
                from vllm.model_executor.models.interfaces import supports_eagle3

                if not supports_eagle3(self.model):
                    raise RuntimeError(
                        "Model does not support EAGLE3 interface but "
                        "aux_hidden_state_outputs was requested"
                    )

                aux_layers = self._get_eagle3_aux_layers_from_config()
                if not aux_layers:
                    aux_layers = self.model.get_eagle3_default_aux_hidden_state_layers()
                self.model.set_aux_hidden_state_layers(aux_layers)
                if self.speculative_config.use_dspark():
                    set_capture_mode = getattr(
                        self.model,
                        "set_dspark_aux_capture_materialized",
                        None,
                    )
                    if set_capture_mode is not None:
                        materialized = self._draft_uses_qwen3_gqa_dspark()
                        set_capture_mode(materialized)
                        logger.info(
                            "Kimi K3 DSpark auxiliary capture uses %s stream.",
                            "materialized GQA" if materialized else "raw MLA",
                        )

                if pp_group.world_size > 1:
                    inner_model = self.model
                    if hasattr(inner_model, "get_language_model"):
                        inner_model = inner_model.get_language_model()
                    elif hasattr(inner_model, "language_model"):
                        language_model = inner_model.language_model
                        inner_model = (
                            language_model()
                            if callable(language_model)
                            else language_model
                        )
                    if hasattr(inner_model, "model"):
                        inner_model = inner_model.model
                    from vllm_ascend.patch.worker.patch_eagle3_pp_aux import (
                        patch_eagle3_pp_aux_propagation,
                    )

                    if patch_eagle3_pp_aux_propagation(inner_model):
                        self.model.make_empty_intermediate_tensors = (
                            inner_model.make_empty_intermediate_tensors
                        )

            if self.lora_config:
                self.model = self.load_lora_model(self.model, self.vllm_config, self.device)
        self.model_memory_usage = m.consumed_memory
        logger.info("Loading model weights took %.4f GB", m.consumed_memory / float(2**30))

        get_offloader().post_init()

        if self._dsv41_target:
            self._dp_moe_policies = configure_dp_moe_policies(
                self.vllm_config, self.model, self.drafter
            )

        mm_config = self.model_config.multimodal_config
        self.is_multimodal_pruning_enabled = (
            supports_multimodal_pruning(self.get_model())
            and mm_config is not None
            and mm_config.is_multimodal_pruning_enabled()
        ) # type: bool

        # wrap the model with full graph wrapper if needed.
        cudagraph_mode = self.compilation_config.cudagraph_mode
        assert cudagraph_mode is not None

        if cudagraph_mode.has_full_cudagraphs():
            self.update_stream = torch.npu.Stream()

            if self.drafter is not None:
                self.drafter.update_stream = self.update_stream

        with _torch_cuda_wrapper():
            if (
                breakable_cudagraph.is_breakable_cudagraph_enabled()
                and cudagraph_mode != CUDAGraphMode.NONE
            ):
                self.model = BreakableACLGraphWrapper(
                    self.model,
                    self.vllm_config,
                    use_eagle=self.use_eagle,
                    enable_enpu=self.enable_enpu,
                    skip_pre_replay_sync=self.use_sparse or self.use_compress,
                )
                drafter = getattr(self, "drafter", None)
                if drafter is not None and hasattr(drafter, "model"):
                    drafter.model = BreakableACLGraphWrapper(
                        drafter.model,
                        self.vllm_config,
                        use_eagle=self.use_eagle,
                        enable_enpu=self.enable_enpu,
                    )
            elif cudagraph_mode.has_full_cudagraphs():
                self.model = ACLGraphWrapper(
                    self.model,
                    self.vllm_config,
                    runtime_mode=CUDAGraphMode.FULL,
                    use_eagle=self.use_eagle,
                    enable_enpu=self.enable_enpu,
                    # V4.1 (use_compress) skips the update_stream param-update
                    # path entirely, so the wrapper's protective pre-replay
                    # sync has nothing to order and only destroys the async
                    # host/device overlap. Plain PA/MLA models keep the sync.
                    skip_pre_replay_sync=self.use_sparse or self.use_compress,
                )

        if self.compilation_config.cudagraph_mode != CUDAGraphMode.NONE:
            self._start_dump_data()

        load_model_total_time = time.perf_counter() - load_model_start_time
        logger.info(
            "Model runner load_model total time: %.2f seconds",
            load_model_total_time,
        )
        if self.engram_enabled:
            logger.debug(
                "FOR-ENGRAM runner model loading completed: elapsed_seconds=%.2f",
                load_model_total_time,
            )

    def shutdown(self) -> None:
        model = getattr(self, "model", None)
        engram_enabled = getattr(self, "engram_enabled", False)
        if engram_enabled:
            logger.debug("FOR-ENGRAM runner shutdown started")
        if model is not None:
            destroy_engram = getattr(self.get_model(), "destroy_engram", None)
            if callable(destroy_engram):
                try:
                    destroy_engram()
                except BaseException:
                    logger.exception("FOR-ENGRAM runner shutdown failed")
                    raise
        parent_shutdown = getattr(super(), "shutdown", None)
        if callable(parent_shutdown):
            parent_shutdown()
        if engram_enabled:
            logger.debug("FOR-ENGRAM runner shutdown completed")

    def _start_dump_data(self, **kwargs) -> None:
        if self.debugger is None or self._debugger_started:
            return
        self.debugger.start(self.model, **kwargs)
        self._debugger_started = True

    def _finalize_dump_data(self, **kwargs) -> None:
        if self.debugger is None or not self._debugger_started:
            return
        if hasattr(self.debugger, "stop"):
            self.debugger.stop()
            self._debugger_started = False

        self.debugger.step(**kwargs)

    def initialize_kv_cache(self, kv_cache_config: KVCacheConfig) -> None:
        """
        Initialize KV cache based on `kv_cache_config`.
        Args:
            kv_cache_config: Configuration for the KV cache, including the KV
            cache size of each layer
        """
        kv_cache_config = deepcopy(kv_cache_config)
        self.kv_cache_config = kv_cache_config
        self._mamba_bufs = None
        self._mamba_copy_bufs = None
        self.may_add_encoder_only_layers_to_kv_cache_config()
        apply_layerwise_kv_cache_plan(kv_cache_config, self.vllm_config)
        self.maybe_add_kv_sharing_layers_to_kv_cache_groups(kv_cache_config)
        # NOTE(cmq): initialize_attn_backend must before using self.attn_groups
        self.initialize_attn_backend(kv_cache_config)
        self.use_hybrid_blocks = len(self.attn_groups) > 1
        # K3's packed layout keeps Mamba specs inside UniformType groups, so the
        # old first-spec scan over attn_groups cannot recognize them. Async
        # Engram also needs this post-sample hook to commit the accepted prefix.
        self.need_accepted_tokens = kv_cache_config.has_mamba_layers or (
            self.engram_enabled
            and self.use_async_scheduling
            and self.speculative_config is not None
        )

        self.may_reinitialize_input_batch(kv_cache_config)
        if self.sparse_kv_offload_enabled:
            self.sparse_kv_offload_manager = init_sparse_kv_offload_manager(
                self.vllm_config,
                kv_cache_config,
                self.sparse_kv_offload_config,
            )
        kv_caches = self.initialize_kv_cache_tensors(kv_cache_config)
        if any(is_circular_spec(g.kv_cache_spec) for g in kv_cache_config.kv_cache_groups):
            # Lazy import avoids the model/cache registration cycle.
            from vllm_ascend.models.deepseek_v41.compressor import DeepseekV41Compressor

            for module in self.model.modules():
                if isinstance(module, DeepseekV41Compressor) and module.ratio == 2:
                    module.prepare_ring_compressor(self.max_num_tokens, self.device)

        # TODO: refactor the logic of attention
        if (
            self.speculative_config
            and self.drafter is not None
            and (
                self.speculative_config.use_eagle()
                or self.speculative_config.uses_draft_model()
            )
        ):
            assert isinstance(
                self.drafter,
                AscendEagleProposer | AscendDflashProposer | AscendDSparkProposer | AscendDraftModelProposer,
            )
            kernel_block_sizes = self.kernel_block_sizes
            if isinstance(self.drafter, AscendDSparkProposer):
                sizes = kernel_block_sizes if isinstance(kernel_block_sizes, list) else [kernel_block_sizes]
                draft_kernel_block_sizes = [
                    int(size[0] if isinstance(size, (list, tuple)) else size) for size in sizes
                ]
            else:
                draft_kernel_block_sizes = (
                    kernel_block_sizes[0] if isinstance(kernel_block_sizes, list) else kernel_block_sizes
                )
            self.drafter.initialize_attn_backend(kv_cache_config, draft_kernel_block_sizes)

        if (
            self.speculative_config
            and self.speculative_config.uses_extract_hidden_states()
        ):
            assert isinstance(self.drafter, AscendExtractHiddenStatesProposer)
            self.drafter.validate_same_kv_cache_group(kv_cache_config)

        if self.sparse_kv_offload_enabled:
            assert self.sparse_kv_offload_manager is not None
            self.sparse_kv_offload_manager.register_kv_caches(kv_caches)
        if has_kv_transfer_group():
            get_kv_transfer_group().register_kv_caches(kv_caches)

        if self.model_config.enable_return_routed_experts:
            self.init_routed_experts_capturer()

    def _align_memory(self, tensor: torch.Tensor, alignment: int) -> torch.Tensor:
        data_ptr = tensor.data_ptr()
        aligned_addr = (data_ptr + alignment - 1) // alignment * alignment
        offset = (aligned_addr - data_ptr) // tensor.element_size()
        return tensor[int(offset) :]

    def initialize_kv_cache_tensors(self, kv_cache_config: KVCacheConfig) -> dict[str, torch.Tensor]:
        """
        Initialize the memory buffer for KV cache.

        Args:
            kv_cache_config: The KV cache config
        Returns:
            Dict[str, torch.Tensor]: A map between layer names to their
            corresponding memory buffer for KV cache.
        """
        # Initialize the memory buffer for KV cache
        kv_cache_raw_tensors = self._allocate_kv_cache_tensors(kv_cache_config)
        # Change the memory buffer to the desired shape
        kv_caches = self._reshape_kv_cache_tensors(kv_cache_config, kv_cache_raw_tensors)

        # Set up cross-layer KV cache sharing
        for layer_name, target_layer_name in self.shared_kv_cache_layers.items():
            logger.debug("%s reuses KV cache of %s", layer_name, target_layer_name)
            kv_caches[layer_name] = kv_caches[target_layer_name]

        # Draft-plane ring tensors for recycled-allocation zeroing: layers of
        # a group share one tensor, so one entry per draft-plane group. The
        # target SWA plane is deliberately excluded: its pages are written by
        # Mooncake imports and must never be zeroed at install time.
        self._draft_plane_cache_tensors = [
            kv_caches[group.layer_names[0]]
            for group in kv_cache_config.kv_cache_groups
            if is_v41_draft_swa_spec(group.kv_cache_spec)
        ]

        if any(
            isinstance(self.compilation_config.static_forward_context[name], DeepseekV41CacheLayer)
            for name in kv_caches
        ):
            if self.kv_caches:
                raise ValueError("V4.1 cache tensors were already bound")
            for name in sorted(kv_caches):
                self.compilation_config.static_forward_context[name].kv_cache = [kv_caches[name]]
                self.kv_caches.append(kv_caches[name])
        elif self.model_config.hf_text_config.model_type == "deepseek_v4":
            from vllm_ascend.utils import extract_dsv4_layer_index

            assert len(self.kv_caches) == 0
            for layer_name in sorted(
                    kv_caches,
                    key=lambda name: (extract_dsv4_layer_index(
                        self.model_config.hf_text_config, name), name)):
                self.kv_caches.append(kv_caches[layer_name])
            for layer_name, kv_cache in kv_caches.items():
                self.compilation_config.static_forward_context[
                    layer_name].kv_cache = [kv_cache]
        else:
            from vllm.v1.worker.utils import bind_kv_cache

            model_type = self.model_config.hf_text_config.model_type
            num_attn_module = 2 if model_type in ("longcat_flash", "longcat_flash_ngram") else 1
            bind_kv_cache(
                kv_caches,
                self.compilation_config.static_forward_context,
                self.kv_caches,
                num_attn_module,
            )

        return kv_caches

    def _get_layer_kv_cache_specs(self, kv_cache_config: KVCacheConfig) -> dict[str, KVCacheSpec]:
        compilation_config = getattr(self, "compilation_config", None)
        if compilation_config is None:
            compilation_config = getattr(self.vllm_config, "compilation_config", None)
        static_forward_context = getattr(compilation_config, "static_forward_context", None)

        layer_kv_cache_spec: dict[str, KVCacheSpec] = {}
        for group_kv_cache_spec in kv_cache_config.kv_cache_groups:
            group_spec = group_kv_cache_spec.kv_cache_spec
            for layer_name in group_kv_cache_spec.layer_names:
                if isinstance(group_spec, UniformTypeKVCacheSpecs):
                    layer_kv_cache_spec[layer_name] = group_spec.kv_cache_specs[layer_name]
                else:
                    layer_kv_cache_spec[layer_name] = group_spec
                if static_forward_context is not None:
                    attn_layer = static_forward_context.get(layer_name)
                    if isinstance(attn_layer, AttentionLayerBase):
                        spec = attn_layer.get_kv_cache_spec(self.vllm_config)
                        if isinstance(spec, AscendSFAIndexerCacheSpec):
                            layer_kv_cache_spec[layer_name] = spec
        return layer_kv_cache_spec

    def _is_glm5_next_kpool_layer(self, layer_name: str, spec=None) -> bool:
        compilation_config = getattr(self, "compilation_config", None)
        if compilation_config is None:
            compilation_config = getattr(self.vllm_config, "compilation_config", None)
        static_ctx = getattr(compilation_config, "static_forward_context", {}) if compilation_config else {}
        if is_glm5_next_kpool_cache(static_ctx.get(layer_name)):
            return True
        return isinstance(spec, KpoolTailSpec)

    def _get_attention_kv_cache_dims(self, layer_name: str, kv_cache_spec: AttentionSpec) -> tuple[int, int]:
        if isinstance(kv_cache_spec, AscendMLAAttentionSpec):
            attn_layers = get_layers_from_vllm_config(
                self.vllm_config,
                AttentionLayerBase,
                [layer_name],
            )
            attn_layer = attn_layers[layer_name]
            if isinstance(attn_layer, MLAAttention):
                # DeepSeek MLA: K=kv_lora_rank, V=qk_rope_head_dim
                return attn_layer.kv_lora_rank, attn_layer.qk_rope_head_dim
            # CacheOnlyAttentionLayer uses AscendMLAAttentionSpec but isn't MLAAttention
            if isinstance(attn_layer, CacheOnlyAttentionLayer):
                return kv_cache_spec.head_size, kv_cache_spec.head_size
            raise TypeError(
                f"Expected MLAAttention layer for {layer_name}, got {type(attn_layer).__name__}."
            )

        head_size_v = kv_cache_spec.head_size_v if hasattr(kv_cache_spec, "head_size_v") else kv_cache_spec.head_size
        return kv_cache_spec.head_size, head_size_v

    @staticmethod
    def _align_up(value: int, alignment: int) -> int:
        return (value + alignment - 1) // alignment * alignment

    def _allocate_int8_cache_tensor(
        self,
        numel: int,
        alignment: int,
    ) -> torch.Tensor:
        """Allocate an int8 raw cache tensor.

        When KV transfer is enabled, the returned tensor's data_ptr is aligned
        to `alignment`. This keeps the original Mooncake/ADXL alignment behavior.
        """
        if numel <= 0:
            raise ValueError(f"Invalid cache tensor size: {numel}")

        if self.vllm_config.kv_transfer_config is None:
            return torch.zeros(numel, dtype=torch.int8, device=self.device)

        raw_tensor = torch.zeros(
            numel + alignment,
            dtype=torch.int8,
            device=self.device,
        )
        return self._align_memory(raw_tensor, alignment)[:numel]

    def _allocate_sparse_c8_indexer_tensors(
        self,
        dsa_k_tensor_size: int,
        dsa_k_scale_tensor_size: int,
        alignment: int,
        scale_dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Allocate dsa_k and dsa_k_scale from one aligned int8 raw allocation.

        Both returned tensors are logical views into the same underlying storage:

            sparse_c8_raw
              ├── dsa_k_tensor        int8 raw bytes
              └── dsa_k_scale_tensor  scale dtype raw bytes stored as int8 view

        `dsa_k_scale_tensor` is still returned as int8 raw storage. Later reshape
        code should continue to use:

            raw_dsa_k_scale_tensor.view(scale_dtype).view(scale_shape)

        This reduces HCCL/Mooncake registration count because register_buffer
        can merge these two views into one registered memory range.
        """
        if dsa_k_tensor_size <= 0:
            raise ValueError(
                f"Invalid dsa_k_tensor_size: {dsa_k_tensor_size}"
            )
        if dsa_k_scale_tensor_size <= 0:
            raise ValueError(
                f"Invalid dsa_k_scale_tensor_size: {dsa_k_scale_tensor_size}"
            )

        scale_dtype_size = torch.empty((), dtype=scale_dtype).element_size()

        # Ensure the scale view starts at an address aligned for scale_dtype.
        scale_offset = self._align_up(dsa_k_tensor_size, scale_dtype_size)
        total_raw_size = scale_offset + dsa_k_scale_tensor_size

        sparse_c8_raw_tensor = self._allocate_int8_cache_tensor(
            total_raw_size,
            alignment,
        )

        dsa_k_tensor = sparse_c8_raw_tensor[:dsa_k_tensor_size]
        dsa_k_scale_tensor = sparse_c8_raw_tensor[
            scale_offset : scale_offset + dsa_k_scale_tensor_size
        ]

        assert dsa_k_tensor.is_contiguous()
        assert dsa_k_scale_tensor.is_contiguous()
        assert dsa_k_scale_tensor.data_ptr() % scale_dtype_size == 0
        assert dsa_k_scale_tensor.numel() % scale_dtype_size == 0

        return dsa_k_tensor, dsa_k_scale_tensor

    def _private_circle_config_for(self, spec) -> PrivateCircleConfig:
        draft_tokens = (
            getattr(self.vllm_config.speculative_config, "num_speculative_tokens", 0)
            if self.vllm_config.speculative_config is not None
            else 0
        )
        return PrivateCircleConfig(
            block_size=spec.block_size,
            window_size=spec.sliding_window,
            in_flight_tokens=1 + draft_tokens,
            max_num_seqs=self.vllm_config.scheduler_config.max_num_seqs,
        )

    def _allocate_kv_cache_tensors(self, kv_cache_config: KVCacheConfig) -> dict[str, torch.Tensor]:
        """
        Initializes the KV cache buffer with the correct size. The buffer needs
        to be reshaped to the desired shape before being used by the models.

        NOTE: To support prefill disaggregation, we need to split kvcache tensor into
        k_cache and v cache, and the addr of both are aligned by 2M

        Args:
            kv_cache_config: The KV cache config
        Returns:
            dict[str, torch.Tensor]: A map between layer names to their
            corresponding memory buffer for KV cache.
            dict[str, tuple(torch.Tensor, torch.Tensor)] A map between layer names
            to their corresponding memory buffer for K cache and V cache.
        """
        # init kv cache tensors
        kv_cache_raw_tensors: dict[str, torch.Tensor | tuple[torch.Tensor, ...]] = {}
        # prefill disaggregation need the addr of cache tensor be aligned with 2M
        alignment = 2 * 1024 * 1024
        layer_kv_cache_spec = self._get_layer_kv_cache_specs(kv_cache_config)
        if any(is_v41_spec(spec) for spec in layer_kv_cache_spec.values()):
            if not all(is_v41_spec(spec) for spec in layer_kv_cache_spec.values()):
                raise ValueError("Mixed V4.1 cache allocation is not supported")
            private_circle_layers = {
                name: spec
                for name, spec in layer_kv_cache_spec.items()
                if is_private_circle_kv_cache_spec(spec)
            }
            ring_tensors = [
                tensor
                for tensor in kv_cache_config.kv_cache_tensors
                if len(tensor.shared_by) == 1
                and tensor.shared_by[0] in private_circle_layers
            ]
            # Match the layout the engine planner actually produced: divert
            # only when dedicated ring tensors are present in the config, so
            # a stale or missing env flag cannot desynchronize the worker
            # from the config it is given.
            self._private_circle_ring_layers = frozenset(
                tensor.shared_by[0] for tensor in ring_tensors
            )
            slots = plan_cache_slots(
                layer_kv_cache_spec, divert_swa=bool(ring_tensors)
            )
            shared_tensors = [
                tensor
                for tensor in kv_cache_config.kv_cache_tensors
                if not (
                    len(tensor.shared_by) == 1
                    and tensor.shared_by[0] in private_circle_layers
                )
            ]
            if len(shared_tensors) != len(slots):
                raise ValueError("V4.1 requires one allocation per layer slot")
            for allocation, slot in zip(shared_tensors, slots):
                if (
                    allocation.offset
                    or allocation.block_stride != slot.page_size_bytes
                    or allocation.size != kv_cache_config.num_blocks * slot.page_size_bytes
                    or allocation.shared_by != [p.name for p in slot.placements]
                ):
                    raise ValueError("V4.1 allocation disagrees with its layer slot")
                if self.vllm_config.kv_transfer_config is None:
                    backing = torch.zeros(
                        allocation.size,
                        dtype=torch.uint8,
                        device=self.device,
                    )
                else:
                    raw_backing = torch.zeros(
                        allocation.size + alignment,
                        dtype=torch.uint8,
                        device=self.device,
                    )
                    backing = self._align_memory(raw_backing, alignment)[: allocation.size]
                for name in allocation.shared_by:
                    kv_cache_raw_tensors[name] = backing
            for allocation in ring_tensors:
                layer_name = allocation.shared_by[0]
                layer_spec = private_circle_layers[layer_name]
                private_config = self._private_circle_config_for(layer_spec)
                expected_size = (
                    layer_spec.unpadded_page_size_bytes * private_config.num_blocks
                )
                if (
                    allocation.offset
                    or allocation.block_stride
                    or allocation.size != expected_size
                ):
                    raise ValueError(
                        "V4.1 private circle ring allocation disagrees with its layout"
                    )
                kv_cache_raw_tensors[layer_name] = torch.zeros(
                    allocation.size,
                    dtype=torch.uint8,
                    device=self.device,
                )
            expected = set(layer_kv_cache_spec)
            if set(kv_cache_raw_tensors) != expected:
                raise ValueError("V4.1 cache descriptors do not cover every resource")
            return kv_cache_raw_tensors
        # If some tensors are shared by linear layers and attention layers,
        # the same tensor format must be maintained even if some layers
        # have only linear or attention layers, for example, the mtp layer.
        self.hybrid_with_attn_and_mamba = False
        for kv_cache_tensor in kv_cache_config.kv_cache_tensors:
            use_mamba, use_attn = False, False
            for layer_name in kv_cache_tensor.shared_by:
                if isinstance(layer_kv_cache_spec[layer_name], MambaSpec):
                    use_mamba = True
                if isinstance(layer_kv_cache_spec[layer_name], AttentionSpec):
                    use_attn = True
            self.hybrid_with_attn_and_mamba = self.hybrid_with_attn_and_mamba or (use_mamba and use_attn)
            for idx in range(len(kv_cache_tensor.shared_by)):
                layer_name = kv_cache_tensor.shared_by[idx]
                # Single tensor path for: mamba, hybrid attn-mamba, or cache_only_layers
                if (
                    "linear_attn" in layer_name
                    or self.hybrid_with_attn_and_mamba
                    or "cache_only_layers" in layer_name
                    or is_hidden_state_cache_spec(layer_kv_cache_spec.get(layer_name))
                    or self._is_glm5_next_kpool_layer(layer_name, layer_kv_cache_spec.get(layer_name))
                ) and layer_name not in kv_cache_raw_tensors:
                    # Check if shared_by contains both MambaSpec and HiddenStateCacheSpec.
                    # If so, they must use separate physical memory to avoid corruption:
                    # writing float32 ssm_state data into the shared buffer overwrites
                    # bfloat16 hidden-states data (same bytes, different interpretation).
                    has_mamba = any(
                        isinstance(layer_kv_cache_spec.get(ln), MambaSpec)
                        for ln in kv_cache_tensor.shared_by
                    )
                    has_hidden = any(
                        is_hidden_state_cache_spec(layer_kv_cache_spec.get(ln))
                        for ln in kv_cache_tensor.shared_by
                    )
                    if self.vllm_config.kv_transfer_config is None:
                        tensor = torch.zeros(kv_cache_tensor.size, dtype=torch.int8, device=self.device)
                    else:
                        cache_size_aligned = kv_cache_tensor.size + alignment
                        tensor = torch.zeros(cache_size_aligned, dtype=torch.int8, device=self.device)
                        tensor = self._align_memory(tensor, alignment)[: kv_cache_tensor.size]

                    if has_mamba and has_hidden:
                        # Allocate separate tensor for HiddenStateCacheSpec layers
                        # so ssm_state writes don't corrupt hidden-states data
                        if self.vllm_config.kv_transfer_config is None:
                            tensor_hs = torch.zeros(kv_cache_tensor.size, dtype=torch.int8, device=self.device)
                        else:
                            cache_size_aligned = kv_cache_tensor.size + alignment
                            tensor_hs = torch.zeros(cache_size_aligned, dtype=torch.int8, device=self.device)
                            tensor_hs = self._align_memory(tensor_hs, alignment)[: kv_cache_tensor.size]
                        for layer_name_inner in kv_cache_tensor.shared_by:
                            if is_hidden_state_cache_spec(layer_kv_cache_spec.get(layer_name_inner)):
                                kv_cache_raw_tensors[layer_name_inner] = tensor_hs
                            else:
                                kv_cache_raw_tensors[layer_name_inner] = tensor
                    else:
                        for layer_name_inner in kv_cache_tensor.shared_by:
                            kv_cache_raw_tensors[layer_name_inner] = tensor

                elif "attn" in layer_name and self.use_compress and layer_name not in kv_cache_raw_tensors:
                    if self.vllm_config.kv_transfer_config is None:
                        tensor = torch.zeros(kv_cache_tensor.size,
                                                dtype=torch.int8,
                                                device=self.device)
                    else:
                        cache_size_aligned = kv_cache_tensor.size + alignment
                        tensor = torch.zeros(cache_size_aligned, dtype=torch.int8, device=self.device)
                        tensor = self._align_memory(tensor, alignment)[: kv_cache_tensor.size]
                    for layer_name_inner in kv_cache_tensor.shared_by:
                        # shared the kvcache between the self_attn specs in the same group
                        kv_cache_raw_tensors[layer_name_inner] = tensor
                elif (
                    isinstance(layer_kv_cache_spec[layer_name], AscendSFAIndexerCacheSpec)
                    and layer_name not in kv_cache_raw_tensors
                ):
                    current_kv_cache_spec = layer_kv_cache_spec[layer_name]
                    raw_cache: tuple[torch.Tensor, ...]
                    num_blocks = kv_cache_tensor.size // current_kv_cache_spec.page_size_bytes
                    k_tensor_size = (
                        num_blocks
                        * current_kv_cache_spec.sfa_dcp_replicated_indexer_size
                        * current_kv_cache_spec.block_size
                        * current_kv_cache_spec.num_kv_heads
                        * current_kv_cache_spec.head_size
                        * get_dtype_size(current_kv_cache_spec.dtype)
                    )
                    if current_kv_cache_spec.scale_dim:
                        scale_tensor_size = (
                            num_blocks
                            * current_kv_cache_spec.sfa_dcp_replicated_indexer_size
                            * current_kv_cache_spec.block_size
                            * current_kv_cache_spec.num_kv_heads
                            * current_kv_cache_spec.scale_dim
                            * get_dtype_size(current_kv_cache_spec.scale_dtype)
                        )
                        k_tensor, scale_tensor = self._allocate_sparse_c8_indexer_tensors(
                            dsa_k_tensor_size=k_tensor_size,
                            dsa_k_scale_tensor_size=scale_tensor_size,
                            alignment=alignment,
                            scale_dtype=current_kv_cache_spec.scale_dtype,
                        )
                        raw_cache = (k_tensor, scale_tensor)
                    else:
                        k_tensor = self._allocate_int8_cache_tensor(
                            k_tensor_size,
                            alignment,
                        )
                        raw_cache = (k_tensor,)

                    for layer_name_inner in kv_cache_tensor.shared_by:
                        kv_cache_raw_tensors[layer_name_inner] = raw_cache
                elif "attn" in layer_name and layer_name not in kv_cache_raw_tensors and not use_mamba:
                    # NOTE: We need to init k cache tensor (nope cache tensor in mla) and
                    # v cache tensor (rope cache tensor in mla) separately to support prefill disaggregation,
                    # as it only support the 0-dim of kv_cache is `num_blocks`.
                    # For deepseek mla, we need to spilt cache tensor accrodding to the nope head dim
                    # and rope head dim.
                    current_kv_cache_spec = layer_kv_cache_spec[layer_name]
                    assert isinstance(current_kv_cache_spec, AttentionSpec)
                    current_sparse_sfa_c8 = self.use_sparse and kv_cache_spec_uses_sparse_sfa_c8(
                        current_kv_cache_spec
                    )

                    if current_sparse_sfa_c8:
                        k_tensor_size = kv_cache_tensor.size
                        v_tensor_size = None
                    else:
                        k_dim, v_dim = self._get_attention_kv_cache_dims(layer_name, current_kv_cache_spec)
                        assert k_dim > 0 and v_dim > 0
                        kv_head_dim_list = [
                            k_dim,
                            v_dim,
                        ]
                        if not self.use_sparse and enable_fa_quant(self.vllm_config):
                            k_tensor_split_factor, v_tensor_split_factor = (
                                self.vllm_config.quant_config.get_kv_quant_split_factor(layer_name, kv_head_dim_list)
                            )
                        else:
                            k_tensor_split_factor, v_tensor_split_factor = calc_split_factor(kv_head_dim_list)
                        k_tensor_size = int(kv_cache_tensor.size // k_tensor_split_factor)
                        v_tensor_size = int(kv_cache_tensor.size // v_tensor_split_factor)
                    if self.sparse_kv_offload_enabled:
                        assert self.use_sparse, "Sparse KV offload only support sparse attention."
                        assert not current_sparse_sfa_c8, "Sparse KV offload do not support sparse SFA C8."
                        assert v_tensor_size is not None
                        raw_tensors = allocate_kv_cache_tensors_for_sparse_kv_offload(
                            k_tensor_size,
                            v_tensor_size,
                            alignment,
                            self.tp_rank,
                            self.sparse_kv_offload_config.keep_device_kv_cache,
                            self._allocate_int8_cache_tensor,
                        )
                        assert len(kv_cache_tensor.shared_by) == 1, "Sparse KV offload do not support HMA."
                        kv_cache_raw_tensors[layer_name] = raw_tensors
                        continue
                    # Allocate raw int8 tensors. Even bf16/fp16 KV cache entries
                    # are allocated as int8 raw bytes first and then viewed as
                    # the target dtype in _reshape_kv_cache_tensors.
                    v_tensor = None
                    k_tensor = self._allocate_int8_cache_tensor(
                        k_tensor_size,
                        alignment,
                    )
                    if v_tensor_size is not None:
                        v_tensor = self._allocate_int8_cache_tensor(
                            v_tensor_size,
                            alignment,
                        )

                    for layer_name_inner in kv_cache_tensor.shared_by:
                        # shared the attn kvcache for all shared layers
                        if "attn" in layer_name_inner and "linear_attn" not in layer_name_inner:
                            if current_sparse_sfa_c8:
                                kv_cache_raw_tensors[layer_name_inner] = (k_tensor,)
                            else:
                                assert v_tensor is not None
                                kv_cache_raw_tensors[layer_name_inner] = (k_tensor, v_tensor)
        layer_names = set()
        for group in kv_cache_config.kv_cache_groups:
            for layer_name in group.layer_names:
                if layer_name in self.runner_only_attn_layers:
                    continue
                layer_names.add(layer_name)
        assert layer_names == set(kv_cache_raw_tensors.keys()), "Some layers are not correctly initialized"

        return kv_cache_raw_tensors

    def _adjust_kv_layout(
        self,
        raw_tensor: torch.Tensor,
        kv_cache_shape_list: list[int],
        kv_cache_dtype_list: list[int],
        page_size_bytes: int,
        overlap_full_kv_cache: bool = False,
    ):
        reshaped_kv_tensors = []
        base_storage_offset_bytes = raw_tensor.storage_offset()
        storage_offset_bytes = base_storage_offset_bytes
        for idx, (shape, dtype) in enumerate(zip(kv_cache_shape_list, kv_cache_dtype_list)):
            if overlap_full_kv_cache and idx == 2:
                storage_offset_bytes = base_storage_offset_bytes
            dtype_size = get_dtype_size(dtype)
            num_element_per_page = (
                page_size_bytes // dtype_size
            )

            stride = torch.empty(shape).stride()
            target_stride = (num_element_per_page, *stride[1:])
            assert storage_offset_bytes % dtype_size == 0
            tensor = torch.as_strided(
                raw_tensor.view(dtype),
                size=shape,
                stride=target_stride,
                storage_offset=storage_offset_bytes // dtype_size,
            )
            reshaped_kv_tensors.append(tensor)
            storage_offset_bytes += stride[0] * dtype_size
        return reshaped_kv_tensors


    def _reshape_kv_cache_tensors(
        self,
        kv_cache_config: KVCacheConfig,
        kv_cache_raw_tensors: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        """
        Reshape the KV cache tensors to the desired shape and dtype.

        Args:
            kv_cache_config: The KV cache config
            kv_cache_raw_tensors: The KV cache buffer of each layer, with
                correct size but uninitialized shape.
        Returns:
            Dict[str, torch.Tensor]: A map between layer names to their
            corresponding memory buffer for KV cache.
        """
        kv_caches: dict[str, torch.Tensor] = {}
        layer_kv_cache_spec = self._get_layer_kv_cache_specs(kv_cache_config)
        layer_placements = {}
        ring_layers = getattr(self, "_private_circle_ring_layers", frozenset())
        if any(is_v41_spec(spec) for spec in layer_kv_cache_spec.values()):
            layer_placements = {
                p.name: (p.offset, slot.page_size_bytes)
                for slot in plan_cache_slots(
                    layer_kv_cache_spec, divert_swa=bool(ring_layers)
                )
                for p in slot.placements
            }

        for group in self._kv_cache_spec_attn_group_iterator():
            attn_backend = group.backend
            current_kv_cache_spec = group.kv_cache_spec
            for layer_name in group.layer_names:
                if layer_name in self.runner_only_attn_layers:
                    continue

                current_kv_cache_spec = layer_kv_cache_spec[layer_name]

                if (
                    is_private_circle_kv_cache_spec(current_kv_cache_spec)
                    and layer_name in ring_layers
                ):
                    private_config = self._private_circle_config_for(current_kv_cache_spec)
                    kv_caches[layer_name] = reshape_cache(
                        kv_cache_raw_tensors[layer_name],
                        current_kv_cache_spec,
                        num_blocks=private_config.num_blocks,
                        offset=0,
                        block_stride=current_kv_cache_spec.unpadded_page_size_bytes,
                    )
                    continue

                if is_v41_spec(current_kv_cache_spec):
                    offset, block_stride = layer_placements[layer_name]
                    kv_caches[layer_name] = reshape_cache(
                        kv_cache_raw_tensors[layer_name],
                        current_kv_cache_spec,
                        num_blocks=kv_cache_config.num_blocks,
                        offset=offset,
                        block_stride=block_stride,
                    )
                    continue

                # TODO: remove this after the OOM issue is located and fixed, otherwise, some model may
                # encounter OOM issue
                if self.use_compress and isinstance(current_kv_cache_spec,
                                                    (AscendMLAAttentionSpec, AscendSlidingWindowMLASpec)):
                    kv_tensor = kv_cache_raw_tensors[layer_name]
                    sum_page_size_bytes = kv_tensor.numel()
                    num_blocks = sum_page_size_bytes // current_kv_cache_spec.page_size_bytes
                    assert num_blocks == kv_cache_config.num_blocks, \
                        f"num_blocks: {num_blocks} should be equal to " \
                        f"kv_cache_config.num_blocks: {kv_cache_config.num_blocks}"
                    kv_cache_shape = self.attn_backend.get_kv_cache_shape(
                        num_blocks, current_kv_cache_spec.storage_block_size,
                        current_kv_cache_spec.num_kv_heads,
                        current_kv_cache_spec.head_size)
                    kv_cache_shape_list = [kv_cache_shape]
                    kv_cache_dtype_list = [current_kv_cache_spec.dtype]
                    overlap_full_kv_cache = False

                    if hasattr(current_kv_cache_spec, "scale_dim") and current_kv_cache_spec.scale_dim != 0:
                        indexer_k_shape = kv_cache_shape
                        indexer_scale_shape = self.attn_backend.get_kv_cache_shape(
                                                num_blocks, current_kv_cache_spec.storage_block_size,
                                                current_kv_cache_spec.num_kv_heads,
                                                current_kv_cache_spec.scale_dim
                                                )
                        if get_current_hardware_profile().supports(HardwareCapability.DSV4_COMPRESSED_CACHE):
                            indexer_full_shape = self.attn_backend.get_kv_cache_shape(
                                num_blocks, current_kv_cache_spec.storage_block_size,
                                current_kv_cache_spec.num_kv_heads,
                                current_kv_cache_spec.head_size
                                + current_kv_cache_spec.scale_dim
                                * get_dtype_size(current_kv_cache_spec.scale_dtype))
                            kv_cache_shape_list = [
                                indexer_k_shape, indexer_scale_shape, indexer_full_shape
                            ]
                            kv_cache_dtype_list = [
                                current_kv_cache_spec.dtype,
                                current_kv_cache_spec.scale_dtype,
                                current_kv_cache_spec.dtype,
                            ]
                            overlap_full_kv_cache = True
                        else:
                            kv_cache_shape_list = [indexer_k_shape, indexer_scale_shape]
                            kv_cache_dtype_list = [
                                current_kv_cache_spec.dtype, current_kv_cache_spec.scale_dtype
                            ]
                            overlap_full_kv_cache = False

                    kv_cache = self._adjust_kv_layout(kv_tensor,
                                           kv_cache_shape_list,
                                           kv_cache_dtype_list,
                                           current_kv_cache_spec.page_size_bytes,
                                           overlap_full_kv_cache=overlap_full_kv_cache,
                                           )

                    kv_caches[layer_name] = kv_cache
                elif isinstance(current_kv_cache_spec, AscendSFAIndexerCacheSpec):
                    raw_cache = kv_cache_raw_tensors[layer_name]
                    assert isinstance(raw_cache, tuple)
                    if current_kv_cache_spec.scale_dim:
                        raw_k_tensor, raw_scale_tensor = raw_cache
                        sum_page_size_bytes = raw_k_tensor.numel() + raw_scale_tensor.numel()
                    else:
                        (raw_k_tensor,) = raw_cache
                        raw_scale_tensor = None
                        sum_page_size_bytes = raw_k_tensor.numel()

                    assert sum_page_size_bytes % current_kv_cache_spec.page_size_bytes == 0
                    num_blocks = sum_page_size_bytes // current_kv_cache_spec.page_size_bytes
                    assert num_blocks >= kv_cache_config.num_blocks

                    kv_cache_shape = attn_backend.get_kv_cache_shape(
                        num_blocks * current_kv_cache_spec.sfa_dcp_replicated_indexer_size,
                        current_kv_cache_spec.block_size,
                        current_kv_cache_spec.num_kv_heads,
                        current_kv_cache_spec.head_size,
                    )
                    indexer_k_cache = raw_k_tensor.view(current_kv_cache_spec.dtype).view(kv_cache_shape)
                    if raw_scale_tensor is None:
                        kv_caches[layer_name] = (indexer_k_cache,)
                    else:
                        indexer_scale_cache_shape = attn_backend.get_kv_cache_shape(
                            num_blocks * current_kv_cache_spec.sfa_dcp_replicated_indexer_size,
                            current_kv_cache_spec.block_size,
                            current_kv_cache_spec.num_kv_heads,
                            current_kv_cache_spec.scale_dim,
                        )
                        indexer_scale_cache = (
                            raw_scale_tensor
                            .view(current_kv_cache_spec.scale_dtype)
                            .view(indexer_scale_cache_shape)
                        )
                        kv_caches[layer_name] = (indexer_k_cache, indexer_scale_cache)
                elif self._is_glm5_next_kpool_layer(layer_name, current_kv_cache_spec):
                    # glm5_next_kpool_reshape: indexer is K-only; tail is packed K||score.
                    raw_tensor = kv_cache_raw_tensors[layer_name]
                    if isinstance(raw_tensor, tuple):
                        raw_tensor = raw_tensor[0] if len(raw_tensor) == 1 else torch.cat(
                            [t.reshape(-1) for t in raw_tensor if t is not None]
                        )
                    assert raw_tensor is not None
                    page_size_bytes = current_kv_cache_spec.page_size_bytes
                    assert raw_tensor.numel() % page_size_bytes == 0, (
                        f"kpool cache numel {raw_tensor.numel()} not divisible by "
                        f"page_size_bytes {page_size_bytes} for {layer_name}"
                    )
                    num_blocks = raw_tensor.numel() // page_size_bytes
                    assert num_blocks >= kv_cache_config.num_blocks
                    storage_block_size = getattr(
                        current_kv_cache_spec, "storage_block_size", current_kv_cache_spec.block_size
                    )
                    try:
                        kv_cache_shape = attn_backend.get_kv_cache_shape(
                            num_blocks,
                            storage_block_size,
                            current_kv_cache_spec.num_kv_heads,
                            current_kv_cache_spec.head_size,
                            cache_dtype_str=getattr(current_kv_cache_spec, "cache_dtype_str", "auto") or "auto",
                        )
                    except TypeError:
                        kv_cache_shape = attn_backend.get_kv_cache_shape(
                            num_blocks,
                            storage_block_size,
                            current_kv_cache_spec.num_kv_heads,
                            current_kv_cache_spec.head_size,
                        )
                    raw_typed = raw_tensor.view(current_kv_cache_spec.dtype)
                    page_size_padded = getattr(current_kv_cache_spec, "page_size_padded", None)
                    if page_size_padded is not None:
                        dtype_size = get_dtype_size(current_kv_cache_spec.dtype)
                        page_stride = page_size_padded // dtype_size
                        strides = [1] * len(kv_cache_shape)
                        for dim_idx in range(len(kv_cache_shape) - 2, -1, -1):
                            strides[dim_idx] = strides[dim_idx + 1] * kv_cache_shape[dim_idx + 1]
                        strides[0] = page_stride
                        kv_caches[layer_name] = torch.as_strided(
                            raw_typed, size=kv_cache_shape, stride=tuple(strides)
                        )
                    else:
                        kv_caches[layer_name] = raw_typed.view(kv_cache_shape)
                    continue
                elif isinstance(current_kv_cache_spec, AttentionSpec):
                    # cache_only_layers (extract_hidden_states) are allocated
                    # as a single tensor by the branch at the top of
                    # _allocate_kv_cache_tensors; route them to the dedicated
                    # elif branch below before the sparse branch tries to
                    # unpack them as a K/V tuple.
                    current_sparse_sfa_c8 = self.use_sparse and kv_cache_spec_uses_sparse_sfa_c8(
                        current_kv_cache_spec
                    )
                    if self.sparse_kv_offload_enabled:
                        assert self.use_sparse, "Sparse KV offload only support sparse attention."
                        assert not current_sparse_sfa_c8, "Sparse KV offload do not support sparse SFA C8."
                        reshaped_tensors = reshape_kv_cache_tensors_for_sparse_kv_offload(
                            kv_cache_raw_tensors[layer_name],
                            current_kv_cache_spec,
                            attn_backend,
                            self.tp_rank,
                            self.vllm_config,
                            self.sparse_kv_offload_config,
                        )
                        kv_caches[layer_name] = reshaped_tensors
                        continue
                    if self.use_sparse and "cache_only_layers" not in layer_name:
                        raw_cache = kv_cache_raw_tensors[layer_name]
                        if not isinstance(raw_cache, tuple):
                            raw_k_tensor = raw_v_tensor = raw_cache
                            sum_page_size_bytes = raw_k_tensor.numel()
                        elif current_sparse_sfa_c8:
                            (raw_k_tensor,) = raw_cache
                            raw_v_tensor = None
                            sum_page_size_bytes = raw_k_tensor.numel()
                        else:
                            raw_k_tensor, raw_v_tensor = raw_cache
                            sum_page_size_bytes = raw_k_tensor.numel() + raw_v_tensor.numel()
                    elif (
                        self.use_hybrid_blocks
                        and self.hybrid_with_attn_and_mamba
                        and "cache_only_layers" not in layer_name
                        and not is_hidden_state_cache_spec(current_kv_cache_spec)
                    ):
                        # Currently, we ensure that the same kvcache format is used even if there
                        # is no shared layer, such as the full attention mtp layer of qwen3.5, etc.
                        raw_k_tensor, raw_v_tensor = kv_cache_raw_tensors[layer_name], kv_cache_raw_tensors[layer_name]
                        sum_page_size_bytes = raw_k_tensor.numel()
                    elif (
                        "cache_only_layers" in layer_name
                        or is_hidden_state_cache_spec(current_kv_cache_spec)
                    ):
                        # Single tensor for extract_hidden_states (no K/V split)
                        raw_tensor = kv_cache_raw_tensors[layer_name]
                        assert raw_tensor is not None
                        assert raw_tensor.numel() % current_kv_cache_spec.page_size_bytes == 0
                        num_blocks = raw_tensor.numel() // current_kv_cache_spec.page_size_bytes
                        assert num_blocks >= kv_cache_config.num_blocks
                        kv_cache_shape = attn_backend.get_kv_cache_shape(
                            num_blocks,
                            current_kv_cache_spec.block_size,
                            current_kv_cache_spec.num_kv_heads,
                            current_kv_cache_spec.head_size,
                        )
                        raw_tensor = raw_tensor.view(current_kv_cache_spec.dtype)
                        page_size_padded = getattr(
                            current_kv_cache_spec, "page_size_padded", None
                        )
                        if page_size_padded is not None:
                            # The cache-only page is aligned to the hybrid common
                            # page, so each block has trailing padding. Stride the
                            # block dim (dim 0) by the full padded page to skip it
                            # (cf. upstream GPUModelRunner page_size_padded view).
                            dtype_size = get_dtype_size(current_kv_cache_spec.dtype)
                            page_stride = page_size_padded // dtype_size
                            strides = [1] * len(kv_cache_shape)
                            for dim_idx in range(len(kv_cache_shape) - 2, -1, -1):
                                strides[dim_idx] = strides[dim_idx + 1] * kv_cache_shape[dim_idx + 1]
                            strides[0] = page_stride
                            k_cache = torch.as_strided(
                                raw_tensor, size=kv_cache_shape, stride=tuple(strides)
                            )
                        else:
                            k_cache = raw_tensor.view(kv_cache_shape)
                        kv_caches[layer_name] = k_cache
                        continue  # Skip the rest of the AttentionSpec handling
                    else:
                        raw_k_tensor, raw_v_tensor = kv_cache_raw_tensors[  # type: ignore
                            layer_name
                        ]
                        sum_page_size_bytes = raw_k_tensor.numel() + raw_v_tensor.numel()
                    assert raw_k_tensor is not None
                    assert sum_page_size_bytes % current_kv_cache_spec.page_size_bytes == 0
                    num_blocks = sum_page_size_bytes // current_kv_cache_spec.page_size_bytes

                    # `num_blocks` is the number of blocks the model runner can use.
                    # `kv_cache_config.num_blocks` is the number of blocks that
                    # KVCacheManager may allocate.
                    # Since different GPUs may have different number of layers and
                    # different memory capacities, `num_blocks` can be different on
                    # different GPUs, and `kv_cache_config.num_blocks` is set to
                    # the min of all `num_blocks`. Verify it here.
                    assert num_blocks >= kv_cache_config.num_blocks

                    if hasattr(attn_backend, "get_supported_kernel_block_sizes") and self.use_hybrid_blocks:
                        block_size = attn_backend.get_supported_kernel_block_sizes()[0]

                        block_size_chunk = current_kv_cache_spec.block_size // block_size
                        kv_cache_shape = attn_backend.get_kv_cache_shape(
                            num_blocks * block_size_chunk,
                            block_size,
                            current_kv_cache_spec.num_kv_heads,
                            current_kv_cache_spec.head_size,
                        )
                        if self.hybrid_with_attn_and_mamba:
                            if not isinstance(current_kv_cache_spec, AscendMLAAttentionSpec):
                                attn_tensor_page_size = int(np.prod(kv_cache_shape[1:])) * get_dtype_size(
                                    current_kv_cache_spec.dtype
                                )
                                conv_block_padding_size = raw_k_tensor.numel() - attn_tensor_page_size * 2
                                raw_kv_tensor = raw_k_tensor[conv_block_padding_size:]
                                raw_k_tensor = raw_kv_tensor[:attn_tensor_page_size]
                                raw_v_tensor = raw_kv_tensor[attn_tensor_page_size:]
                            else:
                                k_dim, v_dim = self._get_attention_kv_cache_dims(layer_name, current_kv_cache_spec)
                                nope_page_size = int(np.prod(kv_cache_shape[:-1])) * k_dim * get_dtype_size(
                                    current_kv_cache_spec.dtype
                                )
                                rope_page_size = int(np.prod(kv_cache_shape[:-1])) * v_dim * get_dtype_size(
                                    current_kv_cache_spec.dtype
                                )
                                conv_block_padding_size = raw_k_tensor.numel() - nope_page_size - rope_page_size
                                raw_kv_tensor = raw_k_tensor[conv_block_padding_size:]
                                raw_k_tensor = raw_kv_tensor[:nope_page_size]
                                raw_v_tensor = raw_kv_tensor[nope_page_size:]
                    else:
                        kv_cache_shape = attn_backend.get_kv_cache_shape(
                            num_blocks,
                            current_kv_cache_spec.block_size,
                            current_kv_cache_spec.num_kv_heads,
                            current_kv_cache_spec.head_size,
                        )
                    if not isinstance(current_kv_cache_spec, AscendMLAAttentionSpec):
                        k_shape = kv_cache_shape[1:]
                        if hasattr(current_kv_cache_spec, "head_size_v"):
                            v_shape = (*kv_cache_shape[1:-1], current_kv_cache_spec.head_size_v)
                        else:
                            v_shape = k_shape
                    else:
                        # k_cache: nope_cache    v_cache: rope_cache
                        mla_num_blocks, mla_block_size, num_kv_heads, _ = kv_cache_shape
                        k_dim, v_dim = self._get_attention_kv_cache_dims(layer_name, current_kv_cache_spec)
                        k_shape = (
                            mla_num_blocks,
                            mla_block_size,
                            num_kv_heads,
                            k_dim,
                        )
                        if current_sparse_sfa_c8:
                            k_shape = (
                                mla_num_blocks,
                                mla_block_size,
                                num_kv_heads,
                                current_kv_cache_spec.head_size,
                            )
                            v_dim = 0
                        v_shape = (
                            mla_num_blocks,
                            mla_block_size,
                            num_kv_heads,
                            v_dim,
                        )
                    k_cache_dtype = v_cache_dtype = current_kv_cache_spec.dtype
                    if enable_fa_quant(self.vllm_config):
                        k_cache_dtype, v_cache_dtype = self.vllm_config.quant_config.get_kv_quant_dtype(
                            layer_name, current_kv_cache_spec.dtype, self.model_config
                        )

                    if current_sparse_sfa_c8:
                        k_cache_dtype = self.c8_k_cache_dtype

                    k_cache = raw_k_tensor.view(k_cache_dtype).view(k_shape)
                    if current_sparse_sfa_c8:
                        v_cache = None
                    else:
                        assert raw_v_tensor is not None
                        v_cache = raw_v_tensor.view(v_cache_dtype).view(v_shape)

                    if current_sparse_sfa_c8:
                        kv_caches[layer_name] = (k_cache,)
                    else:
                        assert v_cache is not None
                        kv_caches[layer_name] = (k_cache, v_cache)
                elif isinstance(current_kv_cache_spec, MambaSpec):
                    raw_tensor = kv_cache_raw_tensors[layer_name]
                    assert raw_tensor is not None
                    assert raw_tensor.numel() % current_kv_cache_spec.page_size_bytes == 0
                    num_blocks = raw_tensor.numel() // current_kv_cache_spec.page_size_bytes
                    assert num_blocks >= kv_cache_config.num_blocks

                    # `num_blocks` is the number of blocks the model runner can use.
                    # `kv_cache_config.num_blocks` is the number of blocks that
                    # KVCacheManager may allocate.
                    # Since different GPUs may have different number of layers and
                    # different memory capacities, `num_blocks` can be different on
                    # different GPUs, and `kv_cache_config.num_blocks` is set to
                    # the min of all `num_blocks`. Verify it here.

                    state_tensors = []
                    target_idx = 0
                    start_idx = 0
                    # NOTE(zxr): in order to keep all tensor contiguous, we align ssm and kv block
                    # with same page size, so have to add extra padding block for kv, the overall
                    # layout of hybrid kv_cache on Ascend is:
                    # tensor1: [(kv_padding), conv           , ...]
                    # tensor2: [k           , ssm            , ...]
                    # tensor3: [v           , (mamba_padding), ...]
                    for shape, dtype in zip(current_kv_cache_spec.shapes, current_kv_cache_spec.dtypes):
                        # normally, there is conv state and ssm state in this loop. And there is only
                        # a conv state in some special models.
                        target_shape = (num_blocks, *shape)

                        target_idx += math.prod(target_shape) * get_dtype_size(dtype)
                        tensor = raw_tensor[start_idx:target_idx].view(dtype).view(target_shape)
                        start_idx = target_idx
                        state_tensors.append(tensor)
                    kv_caches[layer_name] = state_tensors
                else:
                    raise ValueError("Unknown KV cache spec type.")

        return kv_caches

    def may_reinitialize_input_batch(self, kv_cache_config: KVCacheConfig) -> None:
        """
        Re-initialize the input batch if the block sizes are different from
        `[self.cache_config.block_size]`. This usually happens when there
        are multiple KV cache groups.

        Args:
            kv_cache_config: The KV cache configuration.
        """
        non_encoder_groups = [
            group
            for group in kv_cache_config.kv_cache_groups
            if not isinstance(group.kv_cache_spec, EncoderOnlyAttentionSpec)
        ]
        block_sizes = [group.kv_cache_spec.block_size for group in non_encoder_groups]

        # Generate kernel_block_sizes that matches each block_size
        # For attention backends that support virtual block splitting,
        # use the supported block sizes from the backend
        # For other backends (like Mamba), use [0] (no splitting)
        self.kernel_block_sizes = []
        for kv_cache_group_id, kv_cache_group in enumerate(kv_cache_config.kv_cache_groups):
            kv_cache_spec = kv_cache_group.kv_cache_spec
            if isinstance(kv_cache_spec, UniformTypeKVCacheSpecs):
                # All layers in the UniformTypeKVCacheSpecs have the same type,
                # Pick an arbitrary one to dispatch.
                kv_cache_spec = next(iter(kv_cache_spec.kv_cache_specs.values()))
            if isinstance(kv_cache_spec, EncoderOnlyAttentionSpec):
                continue
            elif is_circular_spec(kv_cache_spec):
                self.kernel_block_sizes.append([kv_cache_spec.block_size])
            elif isinstance(kv_cache_spec, AttentionSpec):
                # This is an attention backend that supports virtual
                # block splitting. Get the supported block sizes from
                # the backend.
                attn_groups = self.attn_groups[kv_cache_group_id]
                backends = [attn_group.backend for attn_group in attn_groups]
                kv_manager_block_size = kv_cache_group.kv_cache_spec.block_size
                selected_kernel_size = select_common_block_size(
                    kv_manager_block_size, backends
                )
                self.kernel_block_sizes.append([selected_kernel_size])
            else:
                # This is likely Mamba or other non-attention cache,
                # no splitting.
                # NOTE: set kernel_block_sizes to 0 to disable slotmapping computation
                # of mamba block. In this case, BlockTable.block_size will never equal
                # to kernel_block_sizes[0]
                self.kernel_block_sizes.append([0])

        max_num_blocks = []
        max_model_len = max(self.max_model_len, self.max_encoder_len)
        for kv_cache_group in non_encoder_groups:
            max_num_blocks_per_req = kv_cache_group.kv_cache_spec.max_num_blocks_per_req(
                self.vllm_config,
                max_model_len,
            )
            max_num_blocks.append(max_num_blocks_per_req)

        if (block_sizes != [self.cache_config.block_size]
                or self.kernel_block_sizes != [[self.cache_config.block_size]]
                or len(kv_cache_config.kv_cache_groups) > 1):
            assert self.offload_config.uva.cpu_offload_gb == 0, (
                "Cannot re-initialize the input batch when CPU weight "
                "offloading is enabled. See https://github.com/vllm-project/vllm/pull/18298 "  # noqa: E501
                "for more details."
            )
            self.input_batch = NPUInputBatch(
                max_num_reqs=self.max_num_reqs,
                max_model_len=max_model_len,
                max_num_batched_tokens=self.max_num_tokens,
                device=self.device,
                pin_memory=self.pin_memory,
                vocab_size=self.model_config.get_vocab_size(),
                block_sizes=block_sizes,
                is_spec_decode=bool(self.vllm_config.speculative_config),
                logitsprocs=self.input_batch.logitsprocs,
                is_pooling_model=self.is_pooling_model,
                num_speculative_tokens=(
                    self.vllm_config.speculative_config.num_speculative_tokens
                    if self.vllm_config.speculative_config
                    else 0
                ),
                kernel_block_sizes=self.kernel_block_sizes,
                max_num_blocks_per_req=max_num_blocks,
                kv_cache_groups=kv_cache_config.kv_cache_groups,
                cp_kv_cache_interleave_size=self.parallel_config.cp_kv_cache_interleave_size,
                reasoning_config = getattr(self.vllm_config, "reasoning_config", None),
            )

    def initialize_attn_backend(self, kv_cache_config: KVCacheConfig) -> None:
        """
        Initialize the attention backends and attention metadata builders.
        """
        assert len(self.attn_groups) == 0, "Attention backends are already initialized"

        class AttentionGroupKey(NamedTuple):
            attn_backend: type[AttentionBackend]
            kv_cache_spec: KVCacheSpec
            use_mla_rope: bool | None

        def get_attn_backends_for_group(
            kv_cache_group_spec: KVCacheGroupSpec,
        ) -> tuple[dict[AttentionGroupKey, list[str]], set[type[AttentionBackend]]]:
            layers = get_layers_from_vllm_config(self.vllm_config, AttentionLayerBase, kv_cache_group_spec.layer_names)
            attn_backends = {}
            attn_backend_layers = defaultdict(list)

            def backend_supports_kernel_block_size(
                attn_backend: type[AttentionBackend],
                block_size: int,
            ) -> bool:
                for supported_size in attn_backend.get_supported_kernel_block_sizes():
                    if isinstance(supported_size, int):
                        if block_size == supported_size:
                            return True
                    elif isinstance(supported_size, MultipleOf):
                        if block_size % supported_size.base == 0:
                            return True
                    else:
                        raise ValueError(f"Unknown supported size: {supported_size}")
                return False

            # Dedupe based on full class name; this is a bit safer than
            # using the class itself as the key because when we create dynamic
            # attention backend subclasses (e.g. ChunkedLocalAttention) unless
            # they are cached correctly, there will be different objects per
            # layer.
            for layer_name in kv_cache_group_spec.layer_names:
                layer = layers[layer_name]
                layer_kv_cache_spec = kv_cache_group_spec.kv_cache_spec
                if isinstance(layer_kv_cache_spec, UniformTypeKVCacheSpecs):
                    layer_kv_cache_spec = layer_kv_cache_spec.kv_cache_specs[layer_name]
                # Prefer the backend declared by the layer itself. Some
                # indexer-cache layers require their own metadata builder.
                attn_backend = layer.get_attn_backend()
                if (
                    isinstance(layer_kv_cache_spec, AscendSFAIndexerCacheSpec)
                    and not backend_supports_kernel_block_size(
                        attn_backend,
                        layer_kv_cache_spec.block_size,
                    )
                ):
                    from vllm_ascend.attention.indexer import AscendSFAIndexerBackend

                    attn_backend = AscendSFAIndexerBackend
                full_cls_name = attn_backend.full_cls_name()
                use_mla_rope = (
                    layer.impl.use_mla_rope
                    if issubclass(attn_backend, AscendMLABackend)
                    else None
                )
                key = (full_cls_name, layer_kv_cache_spec, use_mla_rope)
                attn_backends[key] = AttentionGroupKey(
                    attn_backend,
                    layer_kv_cache_spec,
                    use_mla_rope,
                )
                attn_backend_layers[key].append(layer_name)
            return (
                {attn_backends[k]: v for k, v in attn_backend_layers.items()},
                set(group_key.attn_backend for group_key in attn_backends.values()),
            )

        def create_attn_groups(
            attn_backends_map: dict[AttentionGroupKey, list[str]],
            kv_cache_group_id: int,
        ) -> list[AttentionGroup]:
            attn_groups: list[AttentionGroup] = []
            for group_key, layer_names in attn_backends_map.items():
                attn_backend = group_key.attn_backend
                kv_cache_spec = group_key.kv_cache_spec
                attn_metadata_builders = []
                attn_metadata_builders.append(
                    attn_backend.get_builder_cls()(
                        kv_cache_spec,
                        layer_names,
                        self.vllm_config,
                        self.device,
                    )
                )
                attn_group = AttentionGroup(
                    attn_backend, layer_names, kv_cache_spec, kv_cache_group_id, attn_metadata_builders
                )
                attn_groups.append(attn_group)
            return attn_groups

        attention_backend_maps = []
        attention_backend_list = []
        for kv_cache_group_spec in kv_cache_config.kv_cache_groups:
            attn_backends = get_attn_backends_for_group(kv_cache_group_spec)
            attention_backend_maps.append(attn_backends[0])
            attention_backend_list.append(attn_backends[1])

        self._check_and_update_cudagraph_mode(
            attention_backend_list,
            kv_cache_config.kv_cache_groups,
        )

        for i, attn_backend_map in enumerate(attention_backend_maps):
            self.attn_groups.append(create_attn_groups(attn_backend_map, i))

        device_metadata_providers = {
            id(builder): builder
            for attn_groups in self.attn_groups
            for attn_group in attn_groups
            for builder in attn_group.metadata_builders
            if isinstance(builder, DeviceMetadataTaskProvider)
        }
        if device_metadata_providers:
            self.device_metadata_executor = DeviceMetadataExecutor()
            self.device_metadata_providers = device_metadata_providers
            for provider in device_metadata_providers.values():
                provider.enable_device_metadata()

        # Calculate reorder batch threshold (if needed)
        self.calculate_reorder_batch_threshold()

    def get_kv_cache_spec(self) -> dict[str, KVCacheSpec]:
        """
        Generates the KVCacheSpec by parsing the kv cache format from each
        Attention module in the static forward context.
        Returns:
            KVCacheSpec: A dictionary mapping layer names to their KV cache
            format. Layers that do not need KV cache are not included.
        """

        if has_ec_transfer() and not get_ec_transfer().is_consumer:
            return {}

        kv_cache_spec: dict[str, KVCacheSpec] = {}
        attn_layers = get_layers_from_vllm_config(self.vllm_config, AttentionLayerBase)
        from vllm.model_executor.models.deepseek_v2 import DeepseekV32IndexerCache

        # NOTE: Must process Attention/MLAAttention before MambaBase to maintain
        # ordering expected by graph parameter update logic in attention backends.
        mamba_layers: dict[str, MambaBase] = {}
        attn_layer_names = set()
        for layer_name, attn_module in attn_layers.items():
            if (isinstance(attn_module, Attention)
                    and (kv_tgt_layer := attn_module.kv_sharing_target_layer_name) is not None):
                # The layer doesn't need its own KV cache and will use that of
                # the target layer. We skip creating a KVCacheSpec for it, so
                # that KV cache management logic will act as this layer does
                # not exist, and doesn't allocate KV cache for the layer. This
                # enables the memory saving of cross-layer kv sharing, allowing
                # a given amount of memory to accommodate longer context lengths
                # or enable more requests to be processed simultaneously.
                self.shared_kv_cache_layers[layer_name] = kv_tgt_layer
                continue
            elif isinstance(attn_module, DeepseekV41CacheLayer):
                kv_cache_spec[layer_name] = attn_module.get_kv_cache_spec(self.vllm_config)
            elif self.use_compress:
                # Skip modules that don't need KV cache (eg encoder-only attention)
                if spec := attn_module.get_kv_cache_spec(self.vllm_config):
                    kv_cache_spec[layer_name] = spec
            elif isinstance(attn_module, Attention):
                if spec := attn_module.get_kv_cache_spec(self.vllm_config):
                    kv_cache_spec[layer_name] = spec
                    attn_layer_names.add(layer_name)

            elif isinstance(attn_module, MLAAttention):
                if self.use_sparse:
                    impl = attn_module.impl
                    cache_sparse_sfa_c8 = bool(
                        getattr(impl, "enable_sparse_sfa_c8", False)
                    )
                    if cache_sparse_sfa_c8:
                        head_size = get_sfa_qsfa_packed_head_dim(
                            self.model_config.hf_text_config.kv_lora_rank,
                            self.model_config.hf_text_config.qk_rope_head_dim,
                        )
                        dtype = self.c8_k_cache_dtype
                    else:
                        head_size = (
                            self.model_config.hf_text_config.kv_lora_rank
                            + self.model_config.hf_text_config.qk_rope_head_dim
                        )
                        dtype = self.kv_cache_dtype
                    kv_cache_spec[layer_name] = AscendMLAAttentionSpec(
                        block_size=self.block_size,
                        num_kv_heads=1,
                        head_size=head_size,
                        dtype=dtype,
                        cache_dtype_str=self.vllm_config.cache_config.cache_dtype,
                        cache_sparse_sfa_c8=cache_sparse_sfa_c8,
                        store_on_host=self.sparse_kv_offload_enabled,
                    )
                elif spec := attn_module.get_kv_cache_spec(self.vllm_config):
                    if getattr(attn_module.impl, "fa_quant_layer", False):
                        head_size = attn_module.head_size + attn_module.qk_rope_head_dim
                        dtype, cache_dtype_str = attn_module.impl.dtype, None
                    else:
                        head_size, dtype, cache_dtype_str = spec.head_size, spec.dtype, spec.cache_dtype_str
                    kv_cache_spec[layer_name] = AscendMLAAttentionSpec(
                        block_size=spec.block_size,
                        num_kv_heads=spec.num_kv_heads,
                        head_size=head_size,
                        dtype=dtype,
                        cache_dtype_str=cache_dtype_str,
                        non_causal_multi_token_decode=spec.non_causal_multi_token_decode,
                        # GLM-5.3-Flash pages (MLA + KDA/Mamba + kpool) do not
                        # evenly divide. Ascend binds KV as block-first views
                        # and indexes padded pages by runtime block stride, so
                        # unify_kv_cache_spec_page_size may pad them.
                        indexes_kv_by_block_stride=model_uses_kpool_indexer(self.model_config),
                    )
                    attn_layer_names.add(layer_name)

            elif isinstance(attn_module, DeepseekV32IndexerCache):
                # GLM-5.3-Flash kpool indexer/tail caches subclass the DeepSeek
                # V3.2 indexer cache but keep compress_ratio / KpoolTailSpec.
                if is_glm5_next_kpool_cache(attn_module):
                    if spec := attn_module.get_kv_cache_spec(self.vllm_config):
                        # Indexer/tail pages do not evenly divide the MLA page.
                        # Ascend indexes KV by block stride, so opt in to padding.
                        if isinstance(spec, AttentionSpec):
                            spec = replace(spec, indexes_kv_by_block_stride=True)
                        kv_cache_spec[layer_name] = spec
                    continue
                # TODO: This mirrors upstream's separated KV/indexer specs for
                # SFA, but keeps Ascend-specific shape/block-size accounting.
                # Remove this special case once the generic vLLM spec/backend
                # path can describe the Ascend SFA indexer layout directly.
                cache_sparse_li_c8 = self.ascend_config.is_sparse_li_c8_layer(layer_name)
                kv_cache_spec[layer_name] = AscendSFAIndexerCacheSpec(
                    block_size=self.block_size,
                    num_kv_heads=1,
                    head_size=self.model_config.hf_text_config.index_head_dim,
                    dtype=self.c8_k_cache_dtype if cache_sparse_li_c8 else self.kv_cache_dtype,
                    cache_dtype_str=self.vllm_config.cache_config.cache_dtype,
                    scale_dim=1 if cache_sparse_li_c8 else 0,
                    scale_dtype=self.c8_k_scale_cache_dtype if cache_sparse_li_c8 else torch.int8,
                    cache_sparse_li_c8=cache_sparse_li_c8,
                    sfa_dcp_replicated_indexer_size=self.sfa_dcp_replicated_indexer_size,
                )

            elif isinstance(attn_module, MambaBase):
                mamba_layers[layer_name] = attn_module

            elif isinstance(attn_module, CacheOnlyAttentionLayer):
                # Only CacheOnlyAttentionLayer (extract_hidden_states draft model)
                # is handled here.
                if spec := attn_module.get_kv_cache_spec(self.vllm_config):
                    # Rebuild to a fresh, picklable spec (the returned one
                    # references a stale MLAAttentionSpec class shadowed by
                    # patch_kv_cache_interface.py). Keep the HiddenStateCacheSpec
                    # type so get_kv_cache_groups isolates this cache-only layer
                    # into its own group; downgrading to MLAAttentionSpec would
                    # break page-size unification on hybrid models (e.g. Qwen3.5).
                    kv_cache_spec[layer_name] = HiddenStateCacheSpec(
                        block_size=spec.block_size,
                        num_kv_heads=spec.num_kv_heads,
                        head_size=spec.head_size,
                        dtype=spec.dtype,
                        cache_dtype_str=spec.cache_dtype_str,
                    )
                    attn_layer_names.add(layer_name)

            elif spec := attn_module.get_kv_cache_spec(self.vllm_config):
                kv_cache_spec[layer_name] = spec
                if isinstance(spec, AttentionSpec):
                    attn_layer_names.add(layer_name)

        if len(mamba_layers) > 0:
            mamba_page_size_padded = 0
            for layer_name, mamba_module in mamba_layers.items():
                if spec := mamba_module.get_kv_cache_spec(self.vllm_config):
                    kv_cache_spec[layer_name] = spec
                    mamba_page_size_padded = spec.page_size_bytes
            # align attn_page_size to mamba_page_size_padded
            for layer_name in attn_layer_names:
                if kv_cache_spec[layer_name].page_size_bytes < mamba_page_size_padded:  # type: ignore[attr-defined]
                    object.__setattr__(kv_cache_spec[layer_name], "page_size_padded", mamba_page_size_padded)

        if self.sparse_kv_offload_enabled:
            self.kv_cache_spec = kv_cache_spec # reserve for Sparse KV offload usage
        return kv_cache_spec

    def _check_and_update_cudagraph_mode(
        self,
        attention_backends: list[set[type[AttentionBackend]]],
        kv_cache_groups: list[KVCacheGroupSpec],
    ) -> None:
        min_cg_support = AttentionCGSupport.ALWAYS
        min_cg_attn_backend = None

        for attn_backend_set, kv_cache_group in zip(
            attention_backends, kv_cache_groups
        ):
            for attn_backend in attn_backend_set:
                builder_cls = attn_backend.get_builder_cls()
                cg_support = builder_cls.get_cudagraph_support(
                    self.vllm_config, kv_cache_group.kv_cache_spec
                )
                if cg_support.value < min_cg_support.value:
                    min_cg_support = cg_support
                    min_cg_attn_backend = attn_backend.__name__

        with update_pass_config(self):
            tensor_parallel_size = self.parallel_config.tensor_parallel_size
            resolver_tensor_parallel_size = tensor_parallel_size
            if (
                self.compilation_config.pass_config.enable_sp
                and self.uniform_decode_query_len > 1
                and tensor_parallel_size > 1
            ):
                graph_alignment = math.lcm(
                    self.uniform_decode_query_len,
                    tensor_parallel_size,
                )
                capture_sizes = self.compilation_config.cudagraph_capture_sizes
                # vLLM 0.27 has no path for explicit capture sizes that are
                # already aligned to both speculative steps and SP. Skip its
                # redundant TP adjustment only for that exact case.
                if (
                    graph_alignment
                    > max(self.uniform_decode_query_len, tensor_parallel_size)
                    and capture_sizes
                    and all(size % graph_alignment == 0 for size in capture_sizes)
                ):
                    resolver_tensor_parallel_size = 1
            cudagraph_mode = self.compilation_config.resolve_cudagraph_mode_and_sizes(
                min_cg_support=min_cg_support,
                min_cg_attn_backend=min_cg_attn_backend,
                uniform_decode_query_len=self.uniform_decode_query_len,
                use_v2_model_runner=False,
                tensor_parallel_size=resolver_tensor_parallel_size,
                kv_cache_config=self.kv_cache_config,
                max_num_reqs=self.max_num_reqs,
            )
            self.cudagraph_dispatcher.initialize_cudagraph_keys(
                cudagraph_mode, self.uniform_decode_query_len
            )

        if (
            self.speculative_config
            and self.drafter is not None
            and (
                self.speculative_config.use_eagle()
                or self.speculative_config.uses_extract_hidden_states()
            )
        ):
            assert isinstance(
                self.drafter,
                AscendEagleProposer | AscendDflashProposer | AscendExtractHiddenStatesProposer,
            )
            self.drafter.initialize_cudagraph_keys(cudagraph_mode)

        capture_descs = self.cudagraph_dispatcher.get_capture_descs()
        capture_sizes = sorted({
            desc.num_tokens
            for _, descs in capture_descs
            for desc in descs
        })

        # NOTE: Since aclgraph_batch_sizes cannot be determined until here,
        # we set the graph params right before initializing the keys.
        if self.use_aclgraph:
            set_graph_params(capture_sizes)
            if self.speculative_config:
                set_draft_graph_params(capture_sizes)

    def capture_model(self) -> int:
        """Capture NPU graphs and return actual graph pool memory bytes consumed."""
        parent_module_name = _get_gpu_model_runner_module_name(self)
        with _torch_cuda_wrapper(), _replace_gpu_model_runner_function_wrapper(parent_module_name):
            cuda_graph_size = GPUModelRunner.capture_model(self)

        mgr = self.encoder_cudagraph_manager
        if mgr is not None and self.update_stream is not None:
            mgr.update_stream = self.update_stream

        return cuda_graph_size

    def _prepare_multimodal_fields(self):
        """
        Ensures specific multimodal tensors are on CPU.
        This is necessary for fields like 'grid_thw' which are converted to numpy
        inside the model's forward pass.
        """
        if not self.multimodal_cpu_fields:
            return

        req_ids = self.input_batch.req_ids
        for req_id in req_ids:
            req = self.requests.get(req_id)
            if req is None:
                continue

            mm_data = getattr(req, "multimodal_data", None)
            if not mm_data:
                continue

            for field in self.multimodal_cpu_fields:
                if field in mm_data:
                    tensor = mm_data[field]
                    if isinstance(tensor, torch.Tensor) and tensor.device.type != "cpu":
                        mm_data[field] = tensor.cpu()

    def _init_kv_zero_meta(self) -> None:
        """One-time precomputation for _zero_block_ids.

        Delegates to KVBlockZeroer.init_meta with the runner's state.
        Called from gpu_worker.py outside the CuMem pool context.
        """
        self._kv_block_zeroer = AscendKVBlockZeroer(self.device, self.pin_memory)
        self._kv_block_zeroer.init_meta(
            attn_groups_iter=self._kv_cache_spec_attn_group_iterator(),
            kernel_block_sizes=self.kernel_block_sizes,
            cache_dtype=self.cache_config.cache_dtype,
            runner_only_attn_layers=self.runner_only_attn_layers,
            static_forward_context=(self.compilation_config.static_forward_context),
        )


def _post_process_cudagraph_mode(tensor: torch.Tensor, active_dp_mask: torch.Tensor | None = None) -> int:
    """
    Synchronize cudagraph_mode across DP ranks by taking the minimum.
    If any rank has NONE (0), all ranks use NONE.
    This ensures all ranks send consistent values (all padded or all unpadded).
    """
    cudagraph_modes = tensor[DP_METADATA_CUDAGRAPH_MODE, :]
    if active_dp_mask is not None:
        cudagraph_modes = cudagraph_modes[active_dp_mask]
    return int(cudagraph_modes.min().item())


def _get_gpu_model_runner_module_name(model_runner) -> str:
    """Return the module name of GPUModelRunner found in the MRO."""
    gpu_model_runner_cls = next(
        (cls for cls in model_runner.__class__.__mro__ if cls.__name__ == "GPUModelRunner"),
        None,
    )
    if gpu_model_runner_cls is None:
        raise TypeError(
            "Could not find GPUModelRunner in the MRO. "
            "The class hierarchy may have changed."
        )
    return gpu_model_runner_cls.__module__


@contextmanager
def _torch_cuda_wrapper():
    class _EventPlaceholder:
        def __init__(self, *args, **kwargs) -> None:
            self.record = lambda *a, **kw: None
            self.synchronize = lambda *a, **kw: None
            self.wait = lambda *a, **kw: None
            self.query = lambda *a, **kw: True

    class _StreamPlaceholder:
        def __init__(self, *args, **kwargs) -> None:
            pass

    try:
        # replace cuda APIs with xpu APIs, this should work by default
        torch.Event = torch.npu.Event
        torch.cuda.Event = torch.npu.Event
        torch.cuda.Stream = torch.npu.Stream
        torch.cuda.default_stream = torch.npu.default_stream
        torch.cuda.current_stream = torch.npu.current_stream
        torch.cuda.stream = torch.npu.stream
        torch.cuda.synchronize = torch.npu.synchronize
        torch.cuda.mem_get_info = torch.npu.mem_get_info
        torch.cuda.is_current_stream_capturing = torch.npu.is_current_stream_capturing
        torch.cuda.CUDAGraph = torch.npu.NPUGraph
        breakable_cudagraph.weak_ref_tensor = weak_ref_tensor
        breakable_cudagraph.weak_ref_tensors = weak_ref_tensors
        yield
    except Exception as e:
        torch.cuda.Event = _EventPlaceholder
        torch.cuda.Stream = _StreamPlaceholder
        torch.cuda.default_stream = _StreamPlaceholder
        torch.cuda.current_stream = _StreamPlaceholder
        torch.cuda.stream = _StreamPlaceholder
        torch.cuda.synchronize = _StreamPlaceholder
        torch.cuda.mem_get_info = _StreamPlaceholder
        torch.cuda.is_current_stream_capturing = lambda: False
        raise RuntimeError(f"NPUModelRunner init failed, error is {e}")
    finally:
        # Async model-runner outputs are created after runner initialization.
        # Keep the CUDA compatibility entry point backed by a real NPU event so
        # their non-blocking device-to-host copies retain synchronization.
        torch.cuda.Event = torch.npu.Event
        torch.cuda.Stream = torch.cuda.Stream
        torch.cuda.default_stream = torch.npu.default_stream
        torch.cuda.current_stream = torch.npu.current_stream
        torch.cuda.stream = torch.npu.stream
        torch.cuda.synchronize = torch.npu.synchronize
        torch.cuda.mem_get_info = torch.npu.mem_get_info
        torch.cuda.is_current_stream_capturing = torch.npu.is_current_stream_capturing
        torch.cuda.CUDAGraph = torch.npu.NPUGraph
        breakable_cudagraph.weak_ref_tensor = weak_ref_tensor
        breakable_cudagraph.weak_ref_tensors = weak_ref_tensors


# TODO: This method will be removed subsequently and implemented in platform.
@contextmanager
def _replace_gpu_model_runner_function_wrapper(target_module_name):
    import vllm.v1.worker.encoder_cudagraph as _vllm_encoder_cudagraph

    from vllm_ascend.worker.encoder_acl_graph import EncoderAclGraphManager

    _encoder_mgr_orig = _vllm_encoder_cudagraph.EncoderCudaGraphManager
    _vllm_encoder_cudagraph.EncoderCudaGraphManager = EncoderAclGraphManager
    target_module = None
    try:
        target_module = sys.modules[target_module_name]
        setattr(target_module, "graph_capture", graph_capture)  # noqa: B010
        yield
    except Exception as e:
        raise RuntimeError(f"NPUModelRunner failed, error is {e}")
    finally:
        _vllm_encoder_cudagraph.EncoderCudaGraphManager = _encoder_mgr_orig
        if target_module is not None:
            setattr(target_module, "graph_capture", graph_capture)  # noqa: B010


@contextmanager
def update_pass_config(model_runner):
    try:
        original_pass_config_sp = model_runner.compilation_config.pass_config.enable_sp
        model_runner.compilation_config.pass_config.enable_sp = enable_sp(model_runner.vllm_config)
        yield
    finally:
        model_runner.compilation_config.pass_config.enable_sp = original_pass_config_sp
