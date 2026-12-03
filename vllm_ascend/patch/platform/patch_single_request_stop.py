# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Batch-one speculative output fast path for request stop checks."""

from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.request import Request, RequestStatus

_original_update_request_with_output = Scheduler._update_request_with_output


def _update_request_with_output_batch_one(
    self: Scheduler,
    request: Request,
    new_token_ids: list[int],
    is_stale: bool = False,
) -> tuple[list[int], bool]:
    sampling_params = request.sampling_params
    if (
        self.scheduler_config.max_num_seqs != 1
        or not new_token_ids
        or sampling_params is None
        or request.pooling_params is not None
        or request.num_output_tokens < sampling_params.min_tokens
        or sampling_params.stop_token_ids
        or sampling_params.repetition_detection is not None
    ):
        return _original_update_request_with_output(self, request, new_token_ids, is_stale)

    eos_token_id = sampling_params.eos_token_id
    if eos_token_id is not None and eos_token_id in new_token_ids:
        # The original path finds the first EOS and trims the draft suffix.
        return _original_update_request_with_output(self, request, new_token_ids, is_stale)

    remaining = min(
        self.max_model_len - request.num_tokens,
        request.max_tokens - request.num_output_tokens,
    )
    if remaining <= 0:
        return _original_update_request_with_output(self, request, new_token_ids, is_stale)

    stopped = len(new_token_ids) >= remaining
    if stopped:
        del new_token_ids[remaining:]
    # Request's block hasher computes all newly completed blocks from its
    # current hash count, so one append gives the same hashes as token appends.
    request.append_output_token_ids(new_token_ids)
    if stopped:
        request.status = RequestStatus.FINISHED_LENGTH_CAPPED
    return new_token_ids, stopped


Scheduler._update_request_with_output = _update_request_with_output_batch_one
