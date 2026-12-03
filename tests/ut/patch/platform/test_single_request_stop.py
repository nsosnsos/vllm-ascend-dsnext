from types import SimpleNamespace

import pytest
from vllm.v1.request import RequestStatus

from vllm_ascend.patch.platform.patch_single_request_stop import (
    _original_update_request_with_output,
    _update_request_with_output_batch_one,
)


class FakeRequest:
    def __init__(self, *, max_tokens=10, min_tokens=0, eos_token_id=1, stop_token_ids=None):
        self.sampling_params = SimpleNamespace(
            min_tokens=min_tokens,
            eos_token_id=eos_token_id,
            stop_token_ids=stop_token_ids,
            repetition_detection=None,
        )
        self.pooling_params = None
        self.output_token_ids = []
        self.max_tokens = max_tokens
        self.status = RequestStatus.RUNNING
        self.stop_reason = None
        self.append_calls = 0

    @property
    def num_output_tokens(self):
        return len(self.output_token_ids)

    @property
    def num_tokens(self):
        return 10 + self.num_output_tokens

    def append_output_token_ids(self, tokens):
        self.append_calls += 1
        if isinstance(tokens, int):
            self.output_token_ids.append(tokens)
        else:
            self.output_token_ids.extend(tokens)


@pytest.mark.parametrize(
    "tokens, max_tokens, min_tokens, eos, stops, expected_calls",
    [
        ([2, 3, 4], 10, 0, 1, None, 1),
        ([2, 3, 4], 2, 0, 1, None, 1),
        ([2, 1, 4], 10, 0, 1, None, 2),
        ([2, 5, 4], 10, 0, 1, {5}, 2),
        ([1, 2, 3], 10, 2, 1, None, 3),
        ([2, 3, 4], 10, 0, None, None, 1),
    ],
)
def test_batch_one_stop_matches_upstream(tokens, max_tokens, min_tokens, eos, stops, expected_calls):
    scheduler = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=1),
        max_model_len=100,
    )
    fast_request = FakeRequest(
        max_tokens=max_tokens,
        min_tokens=min_tokens,
        eos_token_id=eos,
        stop_token_ids=stops,
    )
    upstream_request = FakeRequest(
        max_tokens=max_tokens,
        min_tokens=min_tokens,
        eos_token_id=eos,
        stop_token_ids=stops,
    )
    fast_tokens, fast_stopped = _update_request_with_output_batch_one(
        scheduler, fast_request, tokens.copy()
    )
    upstream_tokens, upstream_stopped = _original_update_request_with_output(
        scheduler, upstream_request, tokens.copy()
    )
    assert fast_tokens == upstream_tokens
    assert fast_stopped == upstream_stopped
    assert fast_request.output_token_ids == upstream_request.output_token_ids
    assert fast_request.status == upstream_request.status
    assert fast_request.stop_reason == upstream_request.stop_reason
    assert fast_request.append_calls == expected_calls


def test_multi_request_falls_back_to_upstream():
    scheduler = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=2),
        max_model_len=100,
    )
    request = FakeRequest()
    _update_request_with_output_batch_one(scheduler, request, [2, 3, 4])
    assert request.append_calls == 3


def test_batch_one_model_length_boundary():
    scheduler = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=1),
        max_model_len=12,
    )
    request = FakeRequest(max_tokens=10)
    tokens, stopped = _update_request_with_output_batch_one(scheduler, request, [2, 3, 4])
    assert tokens == [2, 3]
    assert stopped
    assert request.status == RequestStatus.FINISHED_LENGTH_CAPPED
    assert request.append_calls == 1
