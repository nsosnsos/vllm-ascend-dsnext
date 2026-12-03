#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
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
# This file is a part of the vllm-ascend project.
#
"""Separate-MLA: per-rank role state and pair/global communication primitives.

Design contract (see dsv_separate_mla/20261013_1544-vllm_DSV4.1_MLA分卡方案设计.md):
- Even ranks (MLA) run the attention main path with a half-size TP shard.
- Odd ranks (LI) run the head-independent Compressor/Indexer work.
- pair_exchange carries the compressed KV and top-512 indices from LI to the
  paired MLA rank: point-to-point send/recv on the decode latency path and a
  symmetric broadcast on prefill/mixed steps, matching the recipe.
- global_reduce merges wo_b partial sums (LI contributes zeros) so hidden
  states are identical across all ranks before mHC post-processing.
- pair_stream/join_pair_exchange put those transfers on a side stream so the
  MLA rank overlaps them with its own prolog, which is where the split pays
  for itself: the pair communication disappears behind local compute.
- compressor_stream/join_compressor do the same for the LI rank's compressor
  branch, which is independent of its Q/W path. Together with the exchange
  stream that gives the LI rank the recipe's three-stream decode shape.

Graph-mode safety (three disciplines, OTP production precedent):
1. Static buffers keyed by (kind, layer), padded to potential max tokens.
2. Fixed exchange shapes across all graph buckets.
3. Warm-up (profiling run) executes the full communication sequence.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass

import torch
import torch.distributed as dist
from vllm.distributed.parallel_state import get_tp_group

from vllm_ascend import envs
from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.distributed.parallel_state import get_separate_mla_pair_group
from vllm_ascend.utils import npu_stream_switch

# ---------------------------------------------------------------------------
# D3: role state singleton
# ---------------------------------------------------------------------------

_STATE: SeparateMLAState | None = None


@dataclass(frozen=True)
class SeparateMLAState:
    """Per-process role derived from the global rank.

    ``mla_tp_rank = global_rank // 2``: both ranks in a pair share the same
    shard index.  The odd rank placeholder-loads the same weight shard as its
    even partner but never executes it, keeping the checkpoint loader and
    weight-loading path unchanged on every rank.
    """

    global_rank: int
    is_mla_rank: bool  # tp_rank % 2 == 0
    mla_tp_size: int  # tp_size // 2
    mla_tp_rank: int  # tp_rank // 2 — same shard within a pair
    peer_rank: int  # global rank of the paired partner (broadcast src)


def init_separate_mla_state(global_rank: int, tp_rank: int, tp_size: int) -> SeparateMLAState:
    """Build and cache the process-level role singleton.

    Called after ``init_ascend_model_parallel`` has created the pair/even
    groups (worker init, before load_model).

    Args:
        global_rank: rank in the full world (DP x PP x TP). Required as the
            ``src`` argument of ``dist.broadcast`` on the pair group.
        tp_rank: rank within this process's TP slice. Roles and shard
            indices are derived from TP-scope parity so DP > 1 works.
        tp_size: tensor-parallel size of one DP slice (must be even).
    """
    global _STATE
    assert tp_size > 1 and tp_size % 2 == 0, (
        f"separate_mla requires an even tp_size > 1, got {tp_size}."
    )
    _STATE = SeparateMLAState(
        global_rank=global_rank,
        is_mla_rank=tp_rank % 2 == 0,
        mla_tp_size=tp_size // 2,
        mla_tp_rank=tp_rank // 2,
        # Valid global peer: dp_offset = global_rank - tp_rank is a multiple
        # of the even tp_size, so its LSB is 0 and ^1 stays inside the pair.
        peer_rank=global_rank ^ 1,
    )
    return _STATE


def get_separate_mla_state() -> SeparateMLAState:
    assert _STATE is not None, (
        "separate_mla state is not initialized; "
        "init_separate_mla_state() must be called during worker init "
        "(after init_ascend_model_parallel)."
    )
    return _STATE


def destroy_separate_mla_state():
    global _STATE
    _STATE = None


# ---------------------------------------------------------------------------
# D4: communication primitives
# ---------------------------------------------------------------------------

_COMM: SeparateMLAComm | None = None


def _get_potential_max_tokens() -> int:
    """Maximum padded token count for static buffer allocation."""
    from vllm_ascend.utils import get_potential_max_tokens

    return get_potential_max_tokens()


def _get_prefill_max_tokens() -> int:
    """Token ceiling of the prefill/mixed for static buffer allocation.

    ``potential_max_tokens`` only covers the decode ceiling (max_num_seqs
    decode query rows), but the prefill branch of ``pair_exchange`` carries
    chunked-prefill chunks up to the scheduler's token budget. Both pair
    ranks read the same config, so the broadcast shapes still match by
    construction.
    """
    from vllm.config import get_current_vllm_config

    return int(get_current_vllm_config().scheduler_config.max_num_batched_tokens)


def _v41_exchange_geometry() -> tuple[int, int]:
    """(head_dim, index_topk) of the loaded V4.1 model, from the config.

    Both pair ranks allocate their static buffers from the same config
    values, so the broadcast shapes match by construction — no lazy
    resize is possible on the receiving side (it has no reference tensor).
    """
    from vllm.config import get_current_vllm_config

    config = get_current_vllm_config().model_config.hf_text_config
    return int(config.head_dim), int(config.index_topk)


# One tag per (layer, payload) so an out-of-order send can never be matched
# to the wrong receive. Both payloads of a layer travel in this fixed order.
_PAYLOAD_TAGS = {"kv": 0, "indices": 1}


# Tensors at or below this size take the AllGather-based reduction: CCU
# AllGather is the only production-enabled CCU collective on this CANN
# build, and AICPU reduction cost is launch-overhead-bound (~ms per call
# regardless of size), so re-reducing locally after a CCU gather wins.
# Tune via VLLM_ASCEND_SEPARATE_MLA_ALLGATHER_REDUCE_MAX_MB (e.g. 64 to
# route prefill-sized tensors through the gather as well).
_ALLGATHER_REDUCE_MAX_BYTES = (
    envs.VLLM_ASCEND_SEPARATE_MLA_ALLGATHER_REDUCE_MAX_MB * 1024 * 1024
)


class SeparateMLAComm:
    """Pair-exchange and full-world reduction primitives.

    All calls must be issued inside the ``dsa_v41_forward`` custom op with a
    static sequence: exactly one exchange per (layer, kind) per step, plus one
    global_reduce per layer — identical on all ranks.
    """

    def __init__(self):
        pair_group = get_separate_mla_pair_group()
        if pair_group.world_size != 2:
            raise RuntimeError(
                "separate_mla pair group must hold exactly 2 ranks, got "
                f"{pair_group.world_size}."
            )
        self._pair_group = pair_group.device_group
        # Pair-local ranks: the group is built as [even (MLA), odd (LI)], so
        # the peer is simply the other member. Derived from the group rather
        # than from rank parity so the pairing stays in one place.
        self._peer_group_rank = 1 - pair_group.rank_in_group
        self._static_buffers: dict[tuple[str, int, bool], torch.Tensor] = {}
        self._overlap = get_ascend_config().multistream_separate_mla_overlap
        self._stream: torch.npu.Stream | None = None
        # One "inputs staged / buffer free" event per payload so two transfers
        # can be in flight without sharing an event, plus one completion event
        # the main stream joins on. Decoder layers run serially, so this pool
        # is reused by every layer (the recipe does the same).
        self._ready_events: dict[str, torch.npu.Event] = {}
        self._done_event: torch.npu.Event | None = None
        # The LI rank's compressor branch gets a stream of its own rather than
        # sharing the exchange stream: the KV send is issued from inside that
        # branch, and on one stream the branch's completion event would come
        # to include the transfer — so join_compressor, which the lightning
        # indexer needs, would block the main stream on HCCL.
        self._compressor_stream_handle: torch.npu.Stream | None = None
        self._compressor_ready: torch.npu.Event | None = None
        self._compressor_done: torch.npu.Event | None = None

    def _side_resources(self, kind: str):
        """Lazily create the exchange stream and its event pool."""
        if self._stream is None:
            self._stream = torch.npu.Stream()
            self._done_event = torch.npu.Event()
        if kind not in self._ready_events:
            self._ready_events[kind] = torch.npu.Event()
        return self._stream, self._ready_events[kind], self._done_event

    @contextmanager
    def pair_stream(self, kind: str):
        """Run the enclosed exchange (and its local cache writes) off the main stream.

        The main stream records where it has got to, the side stream waits for
        that point, and the completion event is re-recorded on every exit — so
        a single ``join_pair_exchange`` covers however many payloads a layer
        issued. Callers that enter this must join before reading the results.
        """
        if not self._overlap:
            yield
            return
        stream, ready, done = self._side_resources(kind)
        ready.record(torch.npu.current_stream())
        with npu_stream_switch(stream):
            stream.wait_event(ready)
            yield
            done.record(stream)

    def join_pair_exchange(self):
        """Main stream waits for the side-stream exchanges of this layer."""
        if not self._overlap or self._done_event is None:
            return
        torch.npu.current_stream().wait_event(self._done_event)

    @contextmanager
    def compressor_stream(self, *keep_alive: torch.Tensor):
        """Run the LI rank's compressor branch off the main stream.

        Everything the branch touches — the compressor projection, the fused
        indexer-K prologue that scatters into the K cache, and the KV send it
        nests inside ``pair_stream`` — is independent of the Q/W path the main
        stream runs next, so the whole branch hides behind it. The main stream
        must ``join_compressor`` before the lightning indexer reads the K
        cache this branch writes.

        ``keep_alive`` names main-stream tensors the branch reads (hidden
        states, the gathered RoPE rows). Recording them against the side
        stream stops the caching allocator handing their memory to a later
        main-stream allocation while the branch is still reading it.
        """
        if not self._overlap:
            yield
            return
        if self._compressor_stream_handle is None:
            self._compressor_stream_handle = torch.npu.Stream()
            self._compressor_ready = torch.npu.Event()
            self._compressor_done = torch.npu.Event()
        stream = self._compressor_stream_handle
        self._compressor_ready.record(torch.npu.current_stream())
        for tensor in keep_alive:
            tensor.record_stream(stream)
        with npu_stream_switch(stream):
            stream.wait_event(self._compressor_ready)
            yield
            self._compressor_done.record(stream)

    def join_compressor(self):
        """Main stream waits for the LI compressor branch of this layer."""
        if not self._overlap or self._compressor_done is None:
            return
        torch.npu.current_stream().wait_event(self._compressor_done)

    def _static_buffer(
        self, kind: str, layer_idx: int, device: torch.device, *, is_prefill: bool = False
    ) -> torch.Tensor:
        """Get or lazily allocate the address-stable buffer for (kind, layer, step type).

        Discipline 1: static buffer — allocated once, address never changes.
        Discipline 2: fixed shape — padded to the step type's token ceiling,
        with the trailing dim sized from the model config so both pair ranks
        agree without any sender-side shape negotiation.

        Decode buffers keep the ``potential_max_tokens`` ceiling so the
        per-step send/recv payload stays minimal. Prefill buffers are sized
        by the chunked-prefill token budget: the broadcast branch carries
        chunks up to ``max_num_batched_tokens``, far beyond the decode
        ceiling. Each (kind, layer) keeps one HCCL shape per step type.
        """
        key = (kind, layer_idx, is_prefill)
        if key not in self._static_buffers:
            max_tokens = _get_prefill_max_tokens() if is_prefill else _get_potential_max_tokens()
            head_dim, index_topk = _v41_exchange_geometry()
            if kind == "indices":
                # top-k indices from the indexer select: [max_tokens, topk] int32
                shape = (max_tokens, index_topk)
                self._static_buffers[key] = torch.zeros(shape, dtype=torch.int32, device=device)
            else:  # "kv"
                # compressed KV (post-RoPE latent): [max_tokens, head_dim]
                shape = (max_tokens, head_dim)
                self._static_buffers[key] = torch.zeros(shape, dtype=torch.bfloat16, device=device)
        return self._static_buffers[key]

    def stage(
        self, kind: str, tensor: torch.Tensor, layer_idx: int, *, is_prefill: bool = False
    ):
        """Sender-side: write tensor into the static buffer (local copy)."""
        device = tensor.device
        buf = self._static_buffer(kind, layer_idx, device, is_prefill=is_prefill)
        if tensor.shape[0] > buf.shape[0] or tensor.shape[1:] != buf.shape[1:]:
            raise ValueError(
                f"separate_mla {kind} exchange buffer shape mismatch: got "
                f"{tuple(tensor.shape)}, buffer is {tuple(buf.shape)}. The "
                "buffer is sized from head_dim/index_topk and "
                f"{'max_num_batched_tokens' if is_prefill else 'potential_max_tokens'} "
                "at first use — check the model config."
            )
        buf[: tensor.shape[0]].copy_(tensor)
        # Zero the padding tail so stale data is never broadcast.
        if buf.shape[0] > tensor.shape[0]:
            buf[tensor.shape[0] :].zero_()

    def pair_exchange(
        self, *, kind: str, layer_idx: int, device: torch.device, is_prefill: bool
    ) -> torch.Tensor:
        """Carry one payload from the LI rank to the paired MLA rank.

        Decode uses point-to-point send/recv: for a two-rank transfer it skips
        the collective's rendezvous, which is what the low-latency path needs.
        Prefill/mixed steps keep the symmetric broadcast. Both ranks select the
        same branch because ``is_prefill`` comes from the step metadata, which
        the two builders construct identically. Each branch exchanges through
        its own static buffer, sized for that step type's token ceiling.
        """
        buf = self._static_buffer(kind, layer_idx, device, is_prefill=is_prefill)
        if is_prefill:
            state = get_separate_mla_state()
            # src = the LI rank of this pair, named by its global rank.
            src = state.peer_rank if state.is_mla_rank else state.global_rank
            dist.broadcast(buf, src=src, group=self._pair_group)
            return buf
        if kind not in _PAYLOAD_TAGS:
            raise ValueError(f"separate_mla exchange has no tag for kind {kind!r}")
        tag = layer_idx * len(_PAYLOAD_TAGS) + _PAYLOAD_TAGS[kind]
        if get_separate_mla_state().is_mla_rank:
            dist.recv(buf, group=self._pair_group, group_src=self._peer_group_rank, tag=tag)
        else:
            dist.send(buf, group=self._pair_group, group_dst=self._peer_group_rank, tag=tag)
        return buf

    def global_reduce(self, out: torch.Tensor) -> torch.Tensor:
        """Full-TP reduction: MLA contributes partial sums, LI contributes zeros.

        Same semantics as a full-TP all_reduce — (a) sums the half-size-shard
        partial results and (b) broadcasts the full result to every rank —
        keeping the collective sequence identical on all ranks.

        Decomposed into CCU-capable out-of-place collectives instead of one
        all_reduce: torch's all_reduce is always in-place (HcclAllReduce with
        src == dst) and this CANN build gates every CCU AllReduce/ReduceScatter
        algorithm behind isSupportProd=0, so any reduction collective lands on
        the launch-overhead-bound AICPU engine. CCU AllGather is the only
        production-enabled CCU collective here, so:

        * small tensors: one CCU AllGather + local sum (tp-x traffic, but the
          gather runs on the CCU engine while AICPU costs ~ms per call);
        * large tensors: reduce_scatter + all_gather (ring all_reduce
          volume; the gather half runs on CCU).

        The result is written back into ``out`` to keep the caller's
        static-buffer contract intact.
        """
        group = get_tp_group()
        tp_size = group.world_size
        num_tokens = out.shape[0]

        if tp_size == 1 or num_tokens == 0:
            return out

        if envs.VLLM_ASCEND_SEPARATE_MLA_LEGACY_ALL_REDUCE:
            dist.all_reduce(out, group=group.device_group)
            return out

        if out.numel() * out.element_size() <= _ALLGATHER_REDUCE_MAX_BYTES:
            gathered = group.all_gather(out, dim=0)
            torch.sum(gathered.view(tp_size, *out.shape), dim=0, out=out)
            return out

        if num_tokens % tp_size == 0:
            chunk = group.reduce_scatter(out, dim=0)
            # ``chunk`` is freshly allocated by reduce_scatter, so gathering
            # straight back into ``out`` stays an out-of-place collective.
            dist.all_gather_into_tensor(out, chunk, group=group.device_group)
            return out

        # Zero-pad to a tp_size multiple: zero rows add nothing to the sum,
        # the same invariant the LI ranks already rely on.
        padded = out.new_zeros(num_tokens + -num_tokens % tp_size, *out.shape[1:])
        padded[:num_tokens].copy_(out)
        chunk = group.reduce_scatter(padded, dim=0)
        dist.all_gather_into_tensor(padded, chunk, group=group.device_group)
        out.copy_(padded[:num_tokens])
        return out


def init_separate_mla_comm() -> SeparateMLAComm:
    """Build and cache the communication singleton."""
    global _COMM
    _COMM = SeparateMLAComm()
    return _COMM


def get_separate_mla_comm() -> SeparateMLAComm:
    assert _COMM is not None, (
        "separate_mla comm is not initialized; "
        "init_separate_mla_comm() must be called during worker init."
    )
    return _COMM


def destroy_separate_mla_comm():
    global _COMM
    _COMM = None
