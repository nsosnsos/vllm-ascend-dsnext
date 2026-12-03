# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Real Ascend checks. Select a free card and run with pytest --noconftest."""

import importlib.util
from pathlib import Path

import pytest
import torch

pytest.importorskip("torch_npu")
ROOT = Path(__file__).resolve().parents[4]


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def modules():
    torch.npu.set_device(0)
    ops = load(ROOT / "vllm_ascend/ops/triton/v41_step_metadata.py", "real_v41_step_ops")
    cases = load(ROOT / "tests/ut/ops/test_v41_step_metadata.py", "v41_step_cases")
    return ops, cases


def move(value):
    return tuple(move(x) for x in value) if isinstance(value, tuple) else value.to("npu:0")


def equal(actual, expected):
    if isinstance(expected, tuple):
        for a, e in zip(actual, expected):
            equal(a, e)
    else:
        torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("start", [0, 1, 120, 122, 127, 506, 511, 636, 1048564])
@pytest.mark.parametrize("count", range(1, 7))
def test_real_input_kernel(modules, start, count):
    ops, cases = modules
    expected, options = cases.input_case(start, count, 128, 8192)
    actual = move(expected)
    rng = torch.npu.get_rng_state().clone()
    addresses = [v.data_ptr() for v in actual[:6]]
    ops.build_input_metadata(*expected, **options)
    ops.build_input_metadata(*actual, **options)
    torch.npu.synchronize()
    equal(actual, expected)
    assert addresses == [v.data_ptr() for v in actual[:6]]
    assert torch.equal(rng, torch.npu.get_rng_state())


@pytest.mark.parametrize("start", [0, 1, 122, 127, 511, 8191])
def test_real_builder_kernel(modules, start):
    ops, cases = modules
    expected, options = cases.builder_case(start)
    actual = move(expected)
    rng = torch.npu.get_rng_state().clone()
    ops.build_builder_metadata(*expected, **options)
    ops.build_builder_metadata(*actual, **options)
    torch.npu.synchronize()
    equal(actual, expected)
    assert torch.equal(rng, torch.npu.get_rng_state())


def test_builder_producer_and_captured_consumer(modules):
    ops, cases = modules
    expected, options = cases.builder_case(122)
    actual = move(expected)
    producer, consumer = torch.npu.Stream(), torch.npu.Stream()
    ready, reusable = torch.npu.Event(), torch.npu.Event()
    output = torch.empty(6, dtype=torch.int32, device="npu:0")
    with torch.npu.stream(producer):
        ops.build_builder_metadata(*actual, **options)
        ready.record()
    consumer.wait_event(ready)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=consumer):
        output.copy_(actual[11][0][:6])
    for start in [127, 128, 511, 512]:
        with torch.npu.stream(producer):
            actual[0].copy_(torch.arange(start, start + 6, device="npu:0"))
            actual[1].fill_(start + 6)
            actual[3][0].copy_(torch.arange(start, start + 6, dtype=torch.int32, device="npu:0"))
            ops.build_builder_metadata(*actual, **options)
            ready.record()
        with torch.npu.stream(consumer):
            consumer.wait_event(ready)
            graph.replay()
            reusable.record()
        producer.wait_event(reusable)
        torch.npu.synchronize()
        assert output.cpu().tolist() == list(range(start, start + 6))
