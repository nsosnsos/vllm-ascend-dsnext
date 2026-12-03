import torch
import torch_npu
import vllm.envs as envs
from vllm.distributed.parallel_state import get_tp_group
from vllm.logger import logger
from vllm.triton_utils import HAS_TRITON
from vllm.v1.sample.metadata import SamplingMetadata
from vllm.v1.sample.ops.topk_topp_sampler import TopKTopPSampler
from vllm.v1.sample.sampler import Sampler

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.sample.autofuse_sampling import (
    sample_from_candidates,
    softmax_div_argmax,
    top_k_top_p_mask,
    top_k_top_p_mask_reduce,
    tp_greedy_sample,
)
from vllm_ascend.sample.penalties import apply_all_penalties
from vllm_ascend.utils import AscendDeviceType, get_ascend_device_type, global_stream, npu_stream_switch

DEFAULT_LOGPROBS_MODE = "raw_logprobs"

_SAMPLING_EPS = 1e-5


def _draw_exponential_q(shape, device, generators: dict[int, torch.Generator]) -> torch.Tensor:
    """Draw Gumbel noise on the side stream (RNG stays outside every
    compiled region)."""
    # NOTE(woosuk): To batch-process the requests without their own seeds,
    # which is the common case, we first assume that every request does
    # not have its own seed. Then, we overwrite the values for the requests
    # that do have their own seeds.
    with npu_stream_switch(global_stream()):
        q = torch.empty(shape, dtype=torch.float32, device=device)
        if len(generators) != shape[0]:
            q.exponential_()
        if generators:
            # TODO(woosuk): This can be slow because we handle each request
            # one by one. Optimize this.
            for i, generator in generators.items():
                q[i].exponential_(generator=generator)
    torch.npu.current_stream().wait_stream(global_stream())
    q.record_stream(torch.npu.current_stream())
    return q


def random_sample(
    logits: torch.Tensor,
    generators: dict[int, torch.Generator],
) -> torch.Tensor:
    """Randomly sample from the logits (Gumbel-max over the softmax probs).

    We use this function instead of torch.multinomial because torch.multinomial
    causes CPU-NPU synchronization. The softmax + div + argmax tail is
    AutoFuse-compiled as one region.
    """
    return softmax_div_argmax(logits, _draw_exponential_q(logits.shape, logits.device, generators))


def random_sample_candidates(
    cand_logits: torch.Tensor,
    cand_idx: torch.Tensor,
    generators: dict[int, torch.Generator],
) -> torch.Tensor:
    """Randomly sample from the gathered reduce-sample candidates.

    The softmax + div + argmax tail and the candidate-id gather are fused
    into one compiled region.
    """
    q = _draw_exponential_q(cand_logits.shape, cand_logits.device, generators)
    return sample_from_candidates(cand_logits, cand_idx, q)


class AscendSampler(Sampler):
    @staticmethod
    def apply_penalties(
        logits: torch.Tensor,
        sampling_metadata: SamplingMetadata,
        output_token_ids: list[list[int]],
    ) -> torch.Tensor:
        """Use Triton-Ascend penalties on NPU when Triton is available; else vLLM default."""
        if not HAS_TRITON:
            logger.warning_once(
                "[sample/sampler] Triton not available, falling back to vLLM default "
                "penalty implementation. Penalty performance may be degraded on NPU. "
            )
            return Sampler.apply_penalties(logits, sampling_metadata, output_token_ids)

        if sampling_metadata.no_penalties:
            return logits
        assert sampling_metadata.prompt_token_ids is not None
        return apply_all_penalties(
            logits,
            sampling_metadata.prompt_token_ids,
            sampling_metadata.presence_penalties,
            sampling_metadata.frequency_penalties,
            sampling_metadata.repetition_penalties,
            output_token_ids,
        )

    def __init__(self, logprobs_mode=DEFAULT_LOGPROBS_MODE):
        # TODO: support logprobs_mode in vllm-ascend
        super().__init__(logprobs_mode=logprobs_mode)
        self.topk_topp_sampler = AscendTopKTopPSampler(logprobs_mode=logprobs_mode)
        logger.debug(
            "[sample/sampler] AscendSampler initialized. logprobs_mode=%s, triton_available=%s",
            logprobs_mode,
            HAS_TRITON,
        )

    def prepare_sampling(self, top_k):
        self.topk_topp_sampler.prepare_sampling(top_k)

    @staticmethod
    def greedy_sample(logits: torch.Tensor) -> torch.Tensor:
        if get_ascend_config().enable_reduce_sample:
            logger.debug_once(
                "[sample/sampler] Using reduce-sample greedy sampling. "
                "TP all-gather will be performed to find global argmax.",
            )
            return tp_greedy_sample(logits)
        else:
            return logits.argmax(dim=-1).view(-1)


class AscendTopKTopPSampler(TopKTopPSampler):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.apply_top_k_top_p = apply_top_k_top_p
        self.top_k = None

    def prepare_sampling(self, top_k):
        if top_k is not None:
            self.top_k = top_k
        else:
            self.top_k = None

    def forward_native(self, logits, generators, k, p):
        """Override pytorch native implementation to torch_npu"""
        # when batch_invariant mode is enabled, we should use vllm's implementation.
        # or it will make batch_invariant mode not working.
        if envs.VLLM_BATCH_INVARIANT:
            logger.debug_once(
                "[sample/sampler] BATCH_INVARIANT mode enabled, "
                "falling back to vLLM native top-k/top-p implementation.",
            )
            return super().forward_native(logits, generators, k, p)

        if get_ascend_config().enable_reduce_sample:
            logger.debug_once(
                "[sample/sampler] Using reduce-sample path in forward_native. "
                "top-k/top-p with TP all-gather for distributed sampling.",
            )
            cand_logits, cand_idx = self.apply_top_k_top_p(logits, k, p, self.top_k)
            logits_to_return = None
            if self.logprobs_mode == "processed_logits":
                logits_to_return = cand_logits
            elif self.logprobs_mode == "processed_logprobs":
                logits_to_return = cand_logits.log_softmax(dim=-1, dtype=torch.float32)

            # The sampling tail and the candidate-id gather are fused into
            # one compiled region (only active with enable_reduce_sample).
            return random_sample_candidates(cand_logits, cand_idx, generators), logits_to_return
        else:
            logits = self.apply_top_k_top_p(logits, k, p)
            logits_to_return = None
            if self.logprobs_mode == "processed_logits":
                logits_to_return = logits
            elif self.logprobs_mode == "processed_logprobs":
                logits_to_return = logits.log_softmax(dim=-1, dtype=torch.float32)

            return random_sample(logits, generators), logits_to_return


def _apply_top_k_top_p_pytorch(
    logits: torch.Tensor,  # [B, V_local]
    k: torch.Tensor,  # [B] or None
    p: torch.Tensor,  # [B] or None
    top_k: int | None = None,
) -> torch.Tensor:
    if get_ascend_config().enable_reduce_sample:
        tp_group = get_tp_group()
        B, V_local = logits.shape
        rank = tp_group.rank_in_group

        if top_k is None or (p is None and k is None):
            k_for_topk = V_local
        else:
            k_for_topk = min(top_k, V_local)

        local_vals, local_idx = torch.topk(logits, k=k_for_topk, dim=-1)
        local_global_idx = local_idx + rank * V_local
        gathered_vals = tp_group.all_gather(local_vals, dim=-1)
        gathered_idx = tp_group.all_gather(local_global_idx, dim=-1)

        if p is None and k is None:
            return gathered_vals, gathered_idx
        # The post-all-gather cutoff chain runs as one AutoFuse-compiled
        # region (sort stays an extern call inside it); the eager fallback
        # keeps the historical in-place fills.
        gathered_vals = top_k_top_p_mask_reduce(gathered_vals, k, p, V_local)
        return gathered_vals, gathered_idx
    else:
        if p is None and k is None:
            return logits

        # The whole softmax + sort + gather + masked_fill cutoff chain runs
        # as one AutoFuse-compiled region (sort stays an extern call inside
        # it); the eager fallback keeps the historical in-place fills.
        return top_k_top_p_mask(logits, k, p)


def _apply_top_k_top_p_torch_npu(
    logits: torch.Tensor,
    k: torch.Tensor,
    p: torch.Tensor,
    top_k: int | None = None,
) -> torch.Tensor:
    if get_ascend_config().enable_reduce_sample:
        tp_group = get_tp_group()
        B, V_local = logits.shape
        rank = tp_group.rank_in_group

        if top_k is None or (p is None and k is None):
            k_for_topk = V_local
        else:
            k_for_topk = min(top_k, V_local)

        local_vals, local_idx = torch.topk(logits, k=k_for_topk, dim=-1)
        local_global_idx = local_idx + rank * V_local
        gathered_vals = tp_group.all_gather(local_vals, dim=-1)
        gathered_idx = tp_group.all_gather(local_global_idx, dim=-1)

        if not (p is None and k is None):
            gathered_vals = torch_npu.npu_top_k_top_p(gathered_vals, k=k, p=p)
        return gathered_vals, gathered_idx

    # Non-reduce_sample mode: use sort-based pytorch implementation.
    # npu_top_k_top_p degrades severely (5-28ms) when k is large or batch
    # contains mixed k values, while sort+mask is consistently ~1ms.
    if p is None and k is None:
        return logits
    return _apply_top_k_top_p_pytorch(logits, k, p)


apply_top_k_top_p = (
    _apply_top_k_top_p_torch_npu
    if get_ascend_device_type() in [AscendDeviceType.A2, AscendDeviceType.A3]
    else _apply_top_k_top_p_pytorch
)
