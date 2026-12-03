# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Real NPU checks for graph-external single-request metadata operations."""

import pytest
import torch

from vllm_ascend.ops.triton.spec_decode.utils import single_request_draft_results
from vllm_ascend.ops.triton.v41_metadata import build_c2_decode_metadata


@pytest.fixture(scope="module")
def device():
    torch.npu.set_device(0)
    return torch.device("npu:0")


@pytest.mark.parametrize("width", range(2, 7))
def test_single_request_results_npu(device, width):
    for count in range(1, width + 1):
        host_tokens = torch.full((1, width), -1, dtype=torch.int32)
        host_tokens[0, :count] = torch.arange(count - 1, -1, -1)
        tokens = host_tokens.to(device)
        seed, valid, rejected = single_request_draft_results(tokens, 100, width - 1)
        assert seed.dtype == rejected.dtype == torch.int32
        assert valid.dtype == torch.int64
        assert seed.cpu().tolist() == [0]
        assert valid.cpu().tolist() == [count]
        assert rejected.cpu().tolist() == [width - count]
        torch.testing.assert_close(tokens.cpu(), host_tokens, rtol=0, atol=0)


@pytest.mark.parametrize("count_dtype", [torch.int32, torch.int64])
def test_device_length_recurrence_preserves_integer_values_and_storage(device, count_dtype):
    computed = torch.tensor([7], dtype=torch.int32, device=device)
    accepted = torch.zeros(1, dtype=torch.int32, device=device)
    ramp = torch.arange(6, dtype=torch.int64, device=device)
    computed_address = computed.data_ptr()
    expected = 7
    for count in [1, 6, 3, 2, 6, 1]:
        valid = torch.tensor([count], dtype=count_dtype, device=device)
        torch.add(computed[:1], valid, out=computed[:1])
        accepted[:1].copy_(valid)
        expected += count
        assert computed.cpu().tolist() == [expected]
        assert accepted.cpu().tolist() == [count]
        assert (computed[:1] + ramp).cpu().tolist() == list(range(expected, expected + 6))
        assert (computed[:1] + 6).cpu().tolist() == [expected + 6]
        assert computed.data_ptr() == computed_address


@pytest.mark.parametrize("compact", [False, True])
@pytest.mark.parametrize("rope_dim", [4, 64])
def test_c2_npu_matches_cumsum_scatter_and_gather(device, compact, rope_dim):
    positions = torch.empty(6, dtype=torch.int64, device=device)
    block = torch.tensor([[7]], dtype=torch.int32, device=device)
    ring = torch.empty((5, 1), dtype=torch.int32, device=device)
    complete = torch.empty(6, dtype=torch.bool, device=device)
    ranks = torch.empty(6, dtype=torch.int64, device=device)
    source = torch.full((6,), -9, dtype=torch.int64, device=device)
    # A strided source also checks that the fused gather honors table strides.
    table = torch.arange(4096 * rope_dim, dtype=torch.float32).reshape(4096, 1, 1, rope_dim)
    full_cos = table.to(device)[::2]
    full_sin = (-table).to(device)[::2]
    cos = torch.empty((6, 1, 1, rope_dim), dtype=torch.float32, device=device)
    sin = torch.empty_like(cos)
    addresses = tuple(x.data_ptr() for x in (ring, complete, ranks, source, cos, sin))
    metadata_stream = torch.npu.Stream()
    for start in [0, 1, 2, 15, 127, 128, 129, 1021]:
        positions.copy_(torch.arange(start, start + 6, dtype=torch.int64))
        # A previous fallback may have populated the pad and sink rows.
        source.fill_(77)
        metadata_stream.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(metadata_stream):
            build_c2_decode_metadata(
                positions,
                block,
                ring,
                complete,
                ranks,
                source,
                compact=compact,
                full_cos=full_cos,
                full_sin=full_sin,
                source_cos=cos,
                source_sin=sin,
            )
        torch.npu.current_stream().wait_stream(metadata_stream)
        p = torch.arange(start, start + 6)
        mask = p.remainder(2) == 1
        rank = (mask.long().cumsum(0) - 1).clamp_min(0)
        if compact:
            index = torch.where(mask, rank, 4)
            expected_source = torch.zeros(5, dtype=torch.int64)
            expected_source.scatter_(0, index, torch.where(mask, p - 1, 0))
            rows = 4
        else:
            expected_source = torch.where(mask, p - 1, 0)
            rows = 6
        assert ring.cpu().flatten().tolist() == [start, 6, 0, 0, 7]
        torch.testing.assert_close(complete.cpu(), mask, rtol=0, atol=0)
        torch.testing.assert_close(ranks.cpu(), rank, rtol=0, atol=0)
        torch.testing.assert_close(source[: expected_source.numel()].cpu(), expected_source, rtol=0, atol=0)
        torch.testing.assert_close(cos[:rows].cpu(), table[::2][expected_source[:rows]], rtol=0, atol=0)
        torch.testing.assert_close(sin[:rows].cpu(), -table[::2][expected_source[:rows]], rtol=0, atol=0)
        assert addresses == tuple(x.data_ptr() for x in (ring, complete, ranks, source, cos, sin))


def test_packed_results_survive_next_step_and_async_count_copy(device):
    first = torch.tensor([[9, 0, -1, -1, -1, -1]], dtype=torch.int32, device=device)
    second = torch.tensor([[9, 8, 7, 6, 5, 4]], dtype=torch.int32, device=device)
    first_seed, first_count, first_rejected = single_request_draft_results(first, 100, 5)
    host_count = torch.empty(1, dtype=torch.int64, pin_memory=True)
    assert first_count.dtype == host_count.dtype
    copy_stream = torch.npu.Stream()
    ready = torch.npu.Event()
    copy_stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(copy_stream):
        host_count.copy_(first_count, non_blocking=True)
        ready.record()
    second_seed, second_count, second_rejected = single_request_draft_results(second, 100, 5)
    ready.synchronize()
    assert host_count.tolist() == [2]
    assert first_count.data_ptr() != second_count.data_ptr()
    assert first_seed.cpu().tolist() == [0]
    assert first_rejected.cpu().tolist() == [4]
    assert second_count.cpu().tolist() == [6]
    assert second_seed.cpu().tolist() == [4]
    assert second_rejected.cpu().tolist() == [0]


def test_c2_metadata_updates_are_visible_to_captured_consumer(device):
    positions = torch.arange(6, dtype=torch.int64, device=device)
    block = torch.tensor([[7]], dtype=torch.int32, device=device)
    ring = torch.empty(5, 1, dtype=torch.int32, device=device)
    complete = torch.empty(6, dtype=torch.bool, device=device)
    rank = torch.empty(6, dtype=torch.int64, device=device)
    source = torch.empty(5, dtype=torch.int64, device=device)
    table = torch.arange(8192, dtype=torch.float32).reshape(2048, 1, 1, 4)
    full_cos, full_sin = table.to(device), (-table).to(device)
    cos, sin = torch.empty(4, 1, 1, 4, device=device), torch.empty(4, 1, 1, 4, device=device)
    output = torch.empty_like(cos)
    producer, consumer = torch.npu.Stream(), torch.npu.Stream()
    ready = torch.npu.Event()

    def produce():
        build_c2_decode_metadata(
            positions,
            block,
            ring,
            complete,
            rank,
            source,
            compact=True,
            full_cos=full_cos,
            full_sin=full_sin,
            source_cos=cos,
            source_sin=sin,
        )

    produce()
    consumer.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(consumer):
        for _ in range(3):
            torch.add(cos, 1, out=output)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=consumer):
        torch.add(cos, 1, out=output)
    for start in [100, 101, 202, 203]:
        positions.copy_(torch.arange(start, start + 6, dtype=torch.int64))
        producer.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(producer):
            produce()
            ready.record()
        consumer.wait_event(ready)
        with torch.npu.stream(consumer):
            graph.replay()
        torch.npu.current_stream().wait_stream(consumer)
        expected_positions = torch.tensor([start // 2 * 2 + i * 2 for i in range(3)] + [0])
        torch.testing.assert_close(output.cpu(), table[expected_positions] + 1, rtol=0, atol=0)
