#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# This file is mainly Adapted from vllm-project/vllm/vllm/envs.py
# Copyright 2023 The vLLM team.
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

import os
from collections.abc import Callable
from typing import Any

# The begin-* and end* here are used by the documentation generator
# to extract the used env vars.

# begin-env-vars-definition

env_variables: dict[str, Callable[[], Any]] = {
    # Opt-in V4.1 single-request TP decode metadata fusion. 0=legacy, 1=fused.
    # Default off pending deployment-specific Ascend validation. Not sensitive.
    "VLLM_ASCEND_FUSE_V41_STEP_METADATA": lambda: bool(
        int(os.getenv("VLLM_ASCEND_FUSE_V41_STEP_METADATA", "0"))
    ),
    # max compile thread number for package building. Usually, it is set to
    # the number of CPU cores. If not set, the default value is None, which
    # means all number of CPU cores will be used.
    "MAX_JOBS": lambda: os.getenv("MAX_JOBS", None),
    # The build type of the package. It can be one of the following values:
    # Release, Debug, RelWithDebugInfo. If not set, the default value is Release.
    "CMAKE_BUILD_TYPE": lambda: os.getenv("CMAKE_BUILD_TYPE"),
    # Whether to compile custom kernels. If not set, the default value is True.
    # If set to False, the custom kernels will not be compiled.
    # This configuration option should only be set to False when running UT
    # scenarios in an environment without an NPU. Do not set it to False in
    # other scenarios.
    "COMPILE_CUSTOM_KERNELS": lambda: bool(int(os.getenv("COMPILE_CUSTOM_KERNELS", "1"))),
    # The CXX compiler used for compiling the package. If not set, the default
    # value is None, which means the system default CXX compiler will be used.
    "CXX_COMPILER": lambda: os.getenv("CXX_COMPILER", None),
    # The C compiler used for compiling the package. If not set, the default
    # value is None, which means the system default C compiler will be used.
    "C_COMPILER": lambda: os.getenv("C_COMPILER", None),
    # The version of the Ascend chip. It's used for package building.
    # If not set, we will query chip info through `npu-smi`.
    # Please make sure that the version is correct.
    "SOC_VERSION": lambda: os.getenv("SOC_VERSION", None),
    # If set, vllm-ascend will print verbose logs during compilation
    "VERBOSE": lambda: bool(int(os.getenv("VERBOSE", "0"))),
    # The home path for CANN toolkit. If not set, the default value is
    # /usr/local/Ascend/ascend-toolkit/latest
    "ASCEND_HOME_PATH": lambda: os.getenv("ASCEND_HOME_PATH", None),
    # The path for HCCL library, it's used by pyhccl communicator backend. If
    # not set, the default value is libhccl.so.
    "HCCL_SO_PATH": lambda: os.getenv("HCCL_SO_PATH", None),
    # The version of vllm is installed. This value is used for developers who
    # installed vllm from source locally. In this case, the version of vllm is
    # usually changed. For example, if the version of vllm is "0.9.0", but when
    # it's installed from source, the version of vllm is usually set to "0.9.1".
    # In this case, developers need to set this value to "0.9.0" to make sure
    # that the correct package is installed.
    "VLLM_VERSION": lambda: os.getenv("VLLM_VERSION", None),
    # Whether to anbale dynamic EPLB
    "DYNAMIC_EPLB": lambda: os.getenv("DYNAMIC_EPLB", "false").lower(),
    # Control the aclrtMemcpyBatchAsync compile path for KV cache offloading.
    # "1": force enable, "0": force disable, None: auto-detect from CANN headers.
    "VLLM_ASCEND_ENABLE_BATCH_MEMCPY": lambda: os.getenv("VLLM_ASCEND_ENABLE_BATCH_MEMCPY", None),
    # Whether to enable the experimental DeepSeek-V4 private circle pool.
    # Valid values: 0 (default, original pool/prefix-cache flow) or 1
    # (compact private pool plus prefix-hit bounded replay by configured SWA window).
    # Non-sensitive; read on scheduler/runner initialization and hot paths.
    "VLLM_ASCEND_ENABLE_PRIVATE_CIRCLE_POOL": lambda: bool(
        int(os.getenv("VLLM_ASCEND_ENABLE_PRIVATE_CIRCLE_POOL", "0"))
    ),
    # Whether to enable the experimental DeepSeek-V4.1 tail-window prefill:
    # the last KV-source layer (layer 20) writes its KV for every row in
    # store-only mode (cut-layer trim), and it together with the layers after
    # it run only on each request's trailing SWA-window rows. Valid values
    # are 0 (default, full-chunk compute) and 1. Works with or without
    # VLLM_ASCEND_ENABLE_PRIVATE_CIRCLE_POOL: pooled steps run the
    # workspace/ring flow, pool-less steps write paged slots directly and
    # mask this chunk's never-written rows in the FA windows. Silently stays
    # inert on steps without prefill rows or on identity layouts.
    # Non-sensitive; read on the model forward and attention hot paths.
    "VLLM_ASCEND_ENABLE_TAIL_WINDOW_PREFILL": lambda: bool(
        int(os.getenv("VLLM_ASCEND_ENABLE_TAIL_WINDOW_PREFILL", "0"))
    ),
    # Whether to fuse DeepSeek-V4.1's inverse RoPE + wo_a/wo_b O projection
    # through the fused ``attn_epilogue`` operator (A5 FP8 attention only).
    # Valid values: 0 (disabled) or 1 (default, enabled when the operator is
    # importable and the O-projection weights are MXFP8).
    # Non-sensitive; read on the attention hot path.
    "VLLM_ASCEND_ENABLE_ATTN_EPILOGUE": lambda: bool(
        int(os.getenv("VLLM_ASCEND_ENABLE_ATTN_EPILOGUE", "1"))
    ),
    # Whether to run the DeepSeek-V4.1 indexer query/weight prologue through the
    # fused ``indexer_prologue_qw`` operator (MXFP8 Q projection + partial RoPE +
    # MXFP4 Q quantization, plus the BF16 head-weight projection). Valid values
    # are 0 (default, the eager projection chain) and 1 (fused operator).
    # Enabling it also makes the DS linear scheme keep ``indexer.wq_b``
    # output-major for the operator. Requires the A5 net-ops wheel providing
    # ``indexer_prologue_qw``. Non-sensitive.
    "VLLM_ASCEND_ENABLE_INDEXER_PROLOGUE_QW": lambda: bool(
        int(os.getenv("VLLM_ASCEND_ENABLE_INDEXER_PROLOGUE_QW", "0"))
    ),
    # Whether to enable lightweight request timeline tracing. Valid values are
    # 0 (default, disabled) and 1 (enabled). This value is non-sensitive and is
    # read during platform and worker patch initialization.
    "VLLM_ASCEND_TRACE": lambda: bool(int(os.getenv("VLLM_ASCEND_TRACE", "0"))),
    # Role attached to trace records. Expected values are "prefill" or
    # "decode"; the default identifies an unspecified role. Non-sensitive.
    "ROLE": lambda: os.getenv("ROLE", "unknown_role"),
    # Directory for per-process trace logs. Non-sensitive and read when the
    # trace utility module is initialized.
    "TRACE_OUTPUT_DIRECTORY": lambda: os.getenv("TRACE_OUTPUT_DIRECTORY", "/tmp/trace_output_directory"),
    # Optional custom trace namelist path. Non-sensitive and read when trace
    # patches are initialized.
    "PROFILING_NAMELIST": lambda: os.getenv("PROFILING_NAMELIST", None),
    # Whether to enable AutoFuse-compiled sampling micro-ops on the speculative
    # decoding boundary between the target and draft models (greedy argmax
    # segments, spec-decode logits gather, draft vocab remap). Valid values are
    # 0 (default, eager single-op kernels) and 1 (torch.compile + inductor
    # AscendC kernels so AutoFuse can fuse their reduce/gather/slice chains;
    # requires the AutoFuse toolchain, e.g. autofuse_enable_pass=reduce,concat,
    # slice,transpose,gather,split and --enable-autofuse=true). Falls back to
    # the eager path automatically if compiled execution fails. Non-sensitive;
    # read on the sampling hot paths.
    "VLLM_ASCEND_ENABLE_AUTOFUSE_SAMPLING": lambda: bool(int(os.getenv("VLLM_ASCEND_ENABLE_AUTOFUSE_SAMPLING", "0"))),
    # Whether to keep the single in-place all_reduce in separate-MLA
    # global_reduce instead of the reduce_scatter + all_gather decomposition.
    # The decomposition keeps every collective out-of-place so the CCU
    # expansion mode can engage (CCU_SCHED rejects in-place all_reduce).
    # Valid values are 0 (default, decomposition) and 1 (legacy all_reduce).
    # Non-sensitive; read on the separate-MLA forward hot path.
    "VLLM_ASCEND_SEPARATE_MLA_LEGACY_ALL_REDUCE": lambda: bool(
        int(os.getenv("VLLM_ASCEND_SEPARATE_MLA_LEGACY_ALL_REDUCE", "0"))
    ),
    # Size threshold (in MB) below which separate-MLA global_reduce replaces
    # the reduction with one CCU AllGather plus a local sum. CCU AllGather is
    # the only production-enabled CCU collective on this CANN build; raising
    # the threshold moves the prefill reduce_scatter half off the
    # launch-overhead-bound AICPU engine at the cost of tp-x gather traffic.
    # Valid values: 0 (never, always reduce_scatter+all_gather) and up to
    # model-dependent tensor sizes. Non-sensitive; read on the separate-MLA
    # forward hot path.
    "VLLM_ASCEND_SEPARATE_MLA_ALLGATHER_REDUCE_MAX_MB": lambda: int(
        os.getenv("VLLM_ASCEND_SEPARATE_MLA_ALLGATHER_REDUCE_MAX_MB", "2")
    ),
    # Decompose every all_reduce dispatched through NPUCommunicator (i.e.
    # all GroupCoordinator.all_reduce / torch.ops.vllm.all_reduce calls)
    # into out-of-place collectives so the CCU expansion mode can engage:
    # small tensors use one CCU AllGather plus a local sum, large tensors
    # use reduce_scatter + all_gather. Set 0 to fall back to the legacy
    # in-place dist.all_reduce. Non-sensitive; read on every hot-path
    # all_reduce. Valid values: 0 (legacy) and 1 (default, decomposed).
    "VLLM_ASCEND_DECOMPOSED_ALL_REDUCE": lambda: bool(
        int(os.getenv("VLLM_ASCEND_DECOMPOSED_ALL_REDUCE", "1"))
    ),
    # Size threshold (in MB) below which the decomposed all_reduce uses
    # one CCU AllGather plus a local sum instead of reduce_scatter +
    # all_gather. CCU AllGather is the only production-enabled CCU
    # collective on this CANN build, and AICPU reduction cost is
    # launch-overhead-bound, so gathering small tensors and summing
    # locally wins. Valid values: 0 (never) up to model-dependent tensor
    # sizes; values well above per-rank HBM headroom are unsafe (Run E
    # crashed with 64). Non-sensitive; fixed at module import time.
    "VLLM_ASCEND_DECOMPOSED_ALL_REDUCE_MAX_MB": lambda: int(
        os.getenv("VLLM_ASCEND_DECOMPOSED_ALL_REDUCE_MAX_MB", "2")
    ),
}



# end-env-vars-definition


def __getattr__(name: str):
    # lazy evaluation of environment variables
    if name in env_variables:
        return env_variables[name]()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return list(env_variables.keys())
