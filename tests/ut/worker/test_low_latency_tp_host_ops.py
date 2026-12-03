# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Equivalence and fallback coverage for the low-latency TP host path."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch

from vllm_ascend.attention import dsa_v41
from vllm_ascend.attention.attention_v1 import AscendAttentionState
from vllm_ascend.attention.utils import AscendCommonAttentionMetadata
from vllm_ascend.core.deepseek_v41 import DeepseekV41CompressorStateSpec
from vllm_ascend.ops.triton.spec_decode.utils import single_request_draft_results
from vllm_ascend.spec_decode.dspark_proposer import AscendDSparkProposer
from vllm_ascend.spec_decode.llm_base_proposer import AscendSpecDecodeBaseProposer
from vllm_ascend.utils import AscendDeviceType
from vllm_ascend.worker.model_runner_v1 import NPUModelRunner


@pytest.mark.parametrize("width", range(1, 7))
def test_next_token_uses_valid_prefix_without_backup_upload(width):
    proposer = AscendDSparkProposer.__new__(AscendDSparkProposer)
    proposer._low_latency_tp = True
    batch = SimpleNamespace(num_reqs=1, vocab_size=100)
    for count in range(1, width + 1):
        tokens = torch.full((1, width), -1, dtype=torch.int32)
        tokens[0, :count] = torch.arange(count - 1, -1, -1)
        with patch.object(AscendSpecDecodeBaseProposer, "prepare_next_token_ids_padded", side_effect=AssertionError):
            next_ids, counts = proposer.prepare_next_token_ids_padded(tokens, {}, batch, torch.empty(0), 0)
        assert next_ids.tolist() == [0]
        assert counts.tolist() == [count]
        assert tokens[0, count:].tolist() == [-1] * (width - count)


@pytest.mark.parametrize("low_latency,batch_size,discarded", [(False, 1, 0), (True, 2, 0), (True, 1, 1)])
def test_next_token_keeps_general_fallback(low_latency, batch_size, discarded):
    proposer = AscendDSparkProposer.__new__(AscendDSparkProposer)
    proposer._low_latency_tp = low_latency
    tokens = torch.full((batch_size, 6), -1, dtype=torch.int32)
    args = (tokens, {}, SimpleNamespace(num_reqs=batch_size), torch.tensor([0]), discarded)
    with patch.object(
        AscendSpecDecodeBaseProposer, "prepare_next_token_ids_padded", return_value="fallback"
    ) as fallback:
        assert proposer.prepare_next_token_ids_padded(*args) == "fallback"
    fallback.assert_called_once_with(*args)


@pytest.mark.parametrize("length", [1, 5, 6, 128, 129])
@pytest.mark.parametrize("low_latency", [False, True])
def test_tail_clamp_short_context_needs_no_device_mask(length, low_latency):
    slots = torch.arange(length, dtype=torch.int32)
    proposer = SimpleNamespace(
        _low_latency_tp=low_latency,
        _private_ring_window={0: 128},
        _dflash_num_context=length,
        arange_dflash=torch.arange(length, dtype=torch.int32),
        _per_group_context_slot_mapping_buffers={0: slots},
    )
    if low_latency and length <= 128:
        # The fast path needs no device query boundaries at all.
        cad = SimpleNamespace(query_start_loc=MagicMock(side_effect=AssertionError))
    else:
        cad = SimpleNamespace(query_start_loc=torch.tensor([0, length], dtype=torch.int32))
    AscendDSparkProposer._clamp_private_context_slots_to_tail_window(proposer, cad, 1)
    expected = list(range(length))
    expected[: max(0, length - 128)] = [-1] * max(0, length - 128)
    assert slots.tolist() == expected


def _buffer(size, dtype):
    cpu = torch.zeros(size, dtype=dtype)
    gpu = torch.full_like(cpu, -1)
    buffer = SimpleNamespace(cpu=cpu, gpu=gpu, np=cpu.numpy())

    def copy_to_gpu(n=None):
        n = size if n is None else n
        gpu[:n].copy_(cpu[:n])

    buffer.copy_to_gpu = MagicMock(side_effect=copy_to_gpu)
    return buffer


def _runner_for_input_prep(use_templates, start, count):
    runner = NPUModelRunner.__new__(NPUModelRunner)
    runner.engram_enabled = False
    runner.pin_memory = False
    runner.max_num_reqs = 1
    runner._private_circle_active = False
    runner._has_gdn = False
    runner.dcp_size = 1
    runner.use_async_scheduling = False
    runner.use_async_spec_decode = False
    runner.speculative_config = None
    runner.enable_prompt_embeds = False
    runner.is_multimodal_model = False
    runner.uses_mrope = False
    runner.uses_xdrope_dim = 0
    runner._needs_seq_lens_cpu_sync = False
    runner._dsv41_target = True
    runner.num_accepted_tokens_event = None
    runner.valid_sampled_token_count_gpu = None
    runner.arange_np = np.arange(32, dtype=np.int64)
    runner._positions_np_buf = np.empty(32, dtype=np.int64)
    runner._build_attn_state = MagicMock(return_value=AscendAttentionState.DecodeOnly)
    runner._compute_prev_positions = MagicMock()
    runner._prepare_input_ids = MagicMock()
    runner._require_device_correction_stash = MagicMock()
    for name, size, dtype in [
        ("req_indices", 32, torch.int64),
        ("query_pos", 32, torch.int64),
        ("num_scheduled_tokens", 1, torch.int32),
        ("query_start_loc", 3, torch.int32),
        ("discard_request_indices", 1, torch.int64),
        ("discard_request_mask", 1, torch.bool),
        ("num_accepted_tokens", 1, torch.int32),
    ]:
        setattr(runner, name, _buffer(size, dtype))
    runner._single_req_input_indices = (torch.zeros(32, dtype=torch.int64), torch.arange(32)) if use_templates else None
    runner.positions = torch.full((32,), -1, dtype=torch.int64)
    runner.num_computed_tokens = torch.zeros(1, dtype=torch.int32)
    runner.seq_lens = torch.zeros(1, dtype=torch.int32)
    runner.optimistic_seq_lens_cpu = torch.zeros(1, dtype=torch.int32)
    runner.input_ids = _buffer(32, torch.int32)
    runner.requests = {"request": SimpleNamespace(num_tokens=start + count)}
    runner.input_batch = SimpleNamespace(
        num_reqs=1,
        req_ids=["request"],
        req_prompt_embeds={},
        num_computed_tokens_cpu=np.array([start], dtype=np.int32),
        num_prompt_tokens=np.array([0], dtype=np.int32),
        prev_req_id_to_index={},
        prev_sampled_token_ids=None,
        token_ids_cpu_tensor=torch.arange(32, dtype=torch.int32).reshape(1, -1),
        block_table=SimpleNamespace(
            commit_block_table=MagicMock(),
            compute_slot_mapping=MagicMock(side_effect=RuntimeError("positions ready")),
        ),
    )
    return runner


@pytest.mark.parametrize("start,count", [(0, 1), (7, 6), (13, 4)])
def test_single_request_device_indices_preserve_positions_and_skip_uploads(start, count):
    results = []
    for use_templates in (False, True):
        runner = _runner_for_input_prep(use_templates, start, count)
        output = SimpleNamespace(
            total_num_scheduled_tokens=count,
            scheduled_spec_decode_tokens={},
            num_scheduled_tokens={"request": count},
        )
        with pytest.raises(RuntimeError, match="positions ready"):
            runner._prepare_inputs(output, np.array([count], dtype=np.int32))
        results.append((runner.positions[:count].clone(), runner.seq_lens.clone()))
        for name in ("req_indices", "query_pos", "num_scheduled_tokens"):
            assert getattr(runner, name).copy_to_gpu.call_count == (0 if use_templates else 1)
    for fast, reference in zip(results[1], results[0]):
        torch.testing.assert_close(fast, reference)
    assert results[1][0].tolist() == list(range(start, start + count))


@pytest.mark.parametrize("enabled", [False, True])
def test_count_d2h_fence_is_reused_only_until_next_copy(enabled):
    runner = NPUModelRunner.__new__(NPUModelRunner)
    runner._low_latency_tp_host_opt = enabled
    runner._valid_sampled_token_count_cpu_ready = False
    runner.valid_sampled_token_count_event = MagicMock()
    runner.valid_sampled_token_count_cpu = torch.tensor([3], dtype=torch.int32)
    runner.input_batch = SimpleNamespace(prev_sampled_token_ids=torch.tensor([[4]], dtype=torch.int32))
    runner.optimistic_seq_lens_cpu = torch.tensor([20], dtype=torch.int32)
    runner.prev_positions = SimpleNamespace(np=np.array([0], dtype=np.int32))
    runner.prev_num_draft_tokens = SimpleNamespace(np=np.array([5], dtype=np.int32))
    assert runner._get_valid_sampled_token_count() == [3]
    runner._correct_optimistic_seq_lens_cpu(1)
    assert runner.optimistic_seq_lens_cpu.tolist() == [17]
    assert runner.valid_sampled_token_count_event.synchronize.call_count == (1 if enabled else 2)

    runner.valid_sampled_token_count_copy_stream = SimpleNamespace(wait_stream=MagicMock())
    runner.use_async_spec_decode = True
    with patch.object(torch.npu, "stream", return_value=nullcontext()), patch.object(torch.npu, "current_stream"):
        runner._copy_valid_sampled_token_count(torch.tensor([9]), torch.tensor([2]))
    assert runner._valid_sampled_token_count_cpu_ready is False
    assert runner._get_valid_sampled_token_count() == [2]
    assert runner.valid_sampled_token_count_event.synchronize.call_count == (2 if enabled else 3)


def _compressor_builder(low_latency, compact):
    config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=1, max_num_batched_tokens=16),
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(head_dim=8, qk_rope_head_dim=4)),
        speculative_config=None,
    )
    spec = DeepseekV41CompressorStateSpec(block_size=16, num_kv_heads=1, head_size=8, dtype=torch.float32)
    with (
        patch.object(dsa_v41, "get_ascend_config", return_value=SimpleNamespace(low_latency_tp=low_latency)),
        patch.object(
            dsa_v41, "get_ascend_device_type", return_value=AscendDeviceType.A5 if compact else AscendDeviceType.A3
        ),
        patch.object(dsa_v41, "_candidate_plane_ratio", return_value=1),
        patch.object(dsa_v41, "_v41_metadata_geometry", return_value=(128, 32, 8, 2048)),
        patch.object(dsa_v41, "_qli_static_attrs", return_value={}),
    ):
        return dsa_v41.DeepseekV41MetadataBuilder(spec, ["layer.compressor.state_cache"], config, torch.device("cpu"))


@pytest.mark.parametrize("compact", [False, True])
@pytest.mark.parametrize("skip", [False, True])
@pytest.mark.parametrize("start,actual,padded", [(0, 1, 6), (1, 6, 6), (2, 5, 6), (15, 1, 1), (3, 0, 6)])
def test_c2_buffers_match_with_padding_and_skipped_state(compact, skip, start, actual, padded):
    results = []
    for low_latency in (False, True):
        builder = _compressor_builder(low_latency, compact)
        qsl = torch.tensor([0, padded], dtype=torch.int32)
        common = SimpleNamespace(
            num_reqs=1,
            num_input_tokens=padded,
            num_actual_tokens=actual,
            seq_lens=torch.tensor([start + padded], dtype=torch.int32),
            query_start_loc=qsl,
            query_start_loc_cpu=qsl.clone(),
            block_table_tensor=torch.tensor([[7]], dtype=torch.int32),
            slot_mapping=torch.arange(padded, dtype=torch.int64),
            positions=torch.arange(start, start + padded),
            single_request_contiguous_positions=True,
        )
        metadata = builder.build(0, common, skip_ring_state_update=skip)
        results.append(
            [
                getattr(metadata, name).clone()
                for name in (
                    "c2_ring_metadata",
                    "c2_complete_mask",
                    "c2_compact_rank",
                    "c2_compact_source_positions" if compact else "c2_source_positions",
                )
            ]
        )
    for fast, reference in zip(results[1], results[0]):
        torch.testing.assert_close(fast, reference, rtol=0, atol=0)


def _async_single_request_runner(enabled):
    runner = _runner_for_input_prep(True, 7, 6)
    runner._low_latency_tp_host_opt = enabled
    runner.use_async_scheduling = True
    runner.use_async_spec_decode = True
    runner.device = torch.device("cpu")
    runner.prev_positions = _buffer(1, torch.int32)
    runner.prev_num_draft_tokens = _buffer(1, torch.int32)
    runner.prev_num_draft_tokens.np[0] = 5
    runner._draft_token_ids = torch.arange(5, dtype=torch.int32).reshape(1, 5)
    runner.valid_sampled_token_count_gpu = torch.tensor([3], dtype=torch.int64)
    runner.input_batch.prev_req_id_to_index = {"request": 0}
    runner.input_batch.prev_sampled_token_ids = torch.tensor([[7]], dtype=torch.int32)
    runner.input_batch.token_ids_cpu_tensor = torch.arange(1024, dtype=torch.int32).reshape(1, -1)
    output = SimpleNamespace(
        total_num_scheduled_tokens=6,
        num_scheduled_tokens={"request": 6},
        scheduled_spec_decode_tokens={"request": [-1] * 5},
        scheduled_new_reqs=[],
        scheduled_cached_reqs=SimpleNamespace(resumed_req_ids=set()),
    )
    return runner, output


def test_continuing_request_device_lengths_match_general_correction():
    runners = [_async_single_request_runner(enabled) for enabled in (False, True)]
    for runner, _ in runners:
        runner.num_computed_tokens.fill_(7)
    true_start = 7
    for count in [1, 6, 3, 2, 6, 1]:
        expected_start = true_start + count
        for runner, output in runners:
            # Host scheduling assumes all six previous outputs were valid.
            runner.input_batch.num_computed_tokens_cpu[0] = true_start + 6
            runner.valid_sampled_token_count_gpu.fill_(count)
            with pytest.raises(RuntimeError, match="positions ready"):
                runner._prepare_inputs(output, np.array([6], dtype=np.int32))
            assert runner.num_computed_tokens.tolist() == [expected_start]
            assert runner.positions[:6].tolist() == list(range(expected_start, expected_start + 6))
            assert runner.seq_lens.tolist() == [expected_start + 6]
            assert runner.num_accepted_tokens.gpu.tolist() == [count]
        true_start = expected_start
    base, fast = (r for r, _ in runners)
    assert base.prev_positions.copy_to_gpu.call_count == 6
    assert base.prev_num_draft_tokens.copy_to_gpu.call_count == 6
    fast.prev_positions.copy_to_gpu.assert_not_called()
    fast.prev_num_draft_tokens.copy_to_gpu.assert_not_called()


@pytest.mark.parametrize(
    "reason",
    [
        "disabled",
        "new_request",
        "resumed",
        "different_request",
        "no_previous_drafts",
        "no_count",
        "prefill",
        "bounded_replay",
        "prompt_embeds",
        "mrope",
        "xdrope",
        "partial_draft",
    ],
)
def test_single_request_length_recurrence_falls_back(reason):
    runner, output = _async_single_request_runner(True)
    prefill = bounded = False
    if reason == "disabled":
        runner._low_latency_tp_host_opt = False
    elif reason == "new_request":
        output.scheduled_new_reqs = [SimpleNamespace(req_id="request")]
    elif reason == "resumed":
        output.scheduled_cached_reqs.resumed_req_ids.add("request")
    elif reason == "different_request":
        runner.input_batch.prev_req_id_to_index = {"old": 0}
    elif reason == "no_previous_drafts":
        runner.prev_num_draft_tokens.np[0] = 0
    elif reason == "no_count":
        runner.valid_sampled_token_count_gpu = None
    elif reason == "prefill":
        prefill = True
    elif reason == "bounded_replay":
        bounded = True
    elif reason == "prompt_embeds":
        runner.enable_prompt_embeds = True
    elif reason == "mrope":
        runner.uses_mrope = True
    elif reason == "xdrope":
        runner.uses_xdrope_dim = 2
    elif reason == "partial_draft":
        output.scheduled_spec_decode_tokens["request"] = [1, 2]
    assert not runner._can_advance_single_request_lengths(output, 1, 6, prefill, bounded)


@pytest.mark.parametrize("compact", [False, True])
@pytest.mark.parametrize("start", [0, 1, 2, 15, 127, 128, 129, 139994])
def test_c2_six_position_formula_matches_general_buffers(compact, start):
    results = []
    for proven_contiguous in (False, True):
        builder = _compressor_builder(True, compact)
        # Fallbacks may have populated the fourth capacity row and sink.
        if compact:
            builder._c2_compact_source_positions.fill_(77)
        common = SimpleNamespace(
            num_reqs=1,
            num_input_tokens=6,
            num_actual_tokens=6,
            seq_lens=torch.tensor([start + 6], dtype=torch.int32),
            query_start_loc=torch.tensor([0, 6], dtype=torch.int32),
            query_start_loc_cpu=torch.tensor([0, 6], dtype=torch.int32),
            block_table_tensor=torch.tensor([[7]], dtype=torch.int32),
            slot_mapping=torch.arange(6, dtype=torch.int64),
            positions=torch.arange(start, start + 6),
            single_request_contiguous_positions=proven_contiguous,
        )
        metadata = builder.build(0, common)
        results.append(
            [
                metadata.c2_ring_metadata.clone(),
                metadata.c2_complete_mask.clone(),
                metadata.c2_compact_rank.clone(),
                (builder._c2_compact_source_positions[:5] if compact else metadata.c2_source_positions).clone(),
            ]
        )
    for fast, reference in zip(results[1], results[0]):
        torch.testing.assert_close(fast, reference, rtol=0, atol=0)


@pytest.mark.parametrize("compact", [False, True])
def test_c2_decode_gathers_rope_without_changing_table_or_output_address(compact):
    from vllm_ascend.ops.triton.v41_metadata import build_c2_decode_metadata

    full_cos = torch.arange(512, dtype=torch.float32).reshape(128, 1, 1, 4)
    full_sin = -full_cos
    cos, sin = torch.empty(6, 1, 1, 4), torch.empty(6, 1, 1, 4)
    source = torch.full((6,), -9, dtype=torch.int64)
    original_address = cos.data_ptr()
    for start in [0, 1, 2, 15]:
        build_c2_decode_metadata(
            torch.arange(start, start + 6),
            torch.tensor([[7]], dtype=torch.int32),
            torch.empty(5, 1, dtype=torch.int32),
            torch.empty(6, dtype=torch.bool),
            torch.empty(6, dtype=torch.int64),
            source,
            compact=compact,
            full_cos=full_cos,
            full_sin=full_sin,
            source_cos=cos,
            source_sin=sin,
        )
        rows = 4 if compact else 6
        assert cos.data_ptr() == original_address
        torch.testing.assert_close(cos[:rows], full_cos[source[:rows]], rtol=0, atol=0)
        torch.testing.assert_close(sin[:rows], full_sin[source[:rows]], rtol=0, atol=0)


@pytest.mark.parametrize("width", range(2, 7))
def test_fused_draft_results_preserve_seed_count_rejections_and_input(width):
    proposer = AscendDSparkProposer.__new__(AscendDSparkProposer)
    proposer._low_latency_tp = True
    batch = SimpleNamespace(num_reqs=1, vocab_size=100)
    for count in range(1, width + 1):
        tokens = torch.full((1, width), -1, dtype=torch.int32)
        tokens[0, :count] = torch.arange(count - 1, -1, -1)
        original = tokens.clone()
        reference_seed, reference_count = proposer.prepare_next_token_ids_padded(tokens, {}, batch, torch.empty(0), 0)
        seed, valid_count, rejected_count = single_request_draft_results(tokens, batch.vocab_size, width - 1)
        torch.testing.assert_close(seed, reference_seed, rtol=0, atol=0)
        torch.testing.assert_close(valid_count, reference_count, rtol=0, atol=0)
        assert rejected_count.tolist() == [width - count]
        torch.testing.assert_close(tokens, original)


@pytest.mark.parametrize(
    "enabled,contiguous,padded", [(True, True, False), (False, True, False), (True, False, False), (True, True, True)]
)
def test_target_sample_hidden_states_only_alias_proven_contiguous_rows(enabled, contiguous, padded):
    runner = NPUModelRunner.__new__(NPUModelRunner)
    runner._low_latency_tp_host_opt = enabled
    hidden = torch.arange(32).reshape(8, 4)
    indices = torch.tensor([0, 1, 2, 0] if padded else ([0, 1, 2] if contiguous else [2, 0, 1]))
    metadata = SimpleNamespace(single_request_contiguous_logits=contiguous)
    result = runner._select_sample_hidden_states(hidden, indices, metadata, 3)
    torch.testing.assert_close(result, hidden[indices])
    assert (result.data_ptr() == hidden.data_ptr()) == (enabled and contiguous and not padded)


def test_dspark_padded_preparation_reuses_fused_rejected_count_and_cpu_mirror():
    proposer = AscendDSparkProposer.__new__(AscendDSparkProposer)
    proposer.method = "dspark"
    proposer.arange = torch.arange(6, dtype=torch.int32)
    proposer.runner = SimpleNamespace(
        actual_seq_lengths_q=[6], attn_state=AscendAttentionState.SpecDecoding, decode_token_per_req=6
    )
    qsl = torch.tensor([0, 6], dtype=torch.int32)
    cpu_lengths = torch.tensor([13], dtype=torch.int32)
    common = AscendCommonAttentionMetadata(
        query_start_loc=qsl,
        query_start_loc_cpu=qsl.clone(),
        seq_lens=torch.tensor([16], dtype=torch.int32),
        _seq_lens_cpu=cpu_lengths,
        num_reqs=1,
        num_actual_tokens=6,
        num_input_tokens=6,
        max_query_len=6,
        max_seq_len=16,
        block_table_tensor=torch.tensor([[0]], dtype=torch.int32),
        slot_mapping=torch.arange(6, dtype=torch.int64),
        positions=torch.arange(10, 16),
        causal=True,
    )
    rejected = torch.tensor([3], dtype=torch.int32)
    # There is no need to inspect draft-count device metadata or launch the
    # generic padded-input kernel when the result has already been produced.
    metadata = SimpleNamespace(cu_num_draft_tokens=MagicMock(side_effect=AssertionError))
    with patch("vllm_ascend.spec_decode.llm_base_proposer.prepare_inputs_padded_kernel") as kernel:
        prepared, indices, sample_indices, returned_rejected = proposer.prepare_inputs_padded(
            common, metadata, torch.tensor([3]), num_rejected_tokens_gpu=rejected
        )
    kernel.assert_not_called()
    assert returned_rejected is rejected
    assert prepared._seq_lens_cpu is cpu_lengths
    assert prepared.seq_lens is common.seq_lens
    assert indices.tolist() == list(range(6))
    assert sample_indices.tolist() == [0]  # Replaced by DSpark's first-pass layout.


@pytest.mark.parametrize("mode", ["fast", "disabled", "discarded", "padded_requests", "unproven_layout"])
def test_runner_passes_fused_results_to_dspark_without_delaying_count_copy(mode):
    runner = NPUModelRunner.__new__(NPUModelRunner)
    runner._low_latency_tp_host_opt = mode != "disabled"
    runner._log_propose_draft_token_ids_entry = MagicMock()
    runner.speculative_config = SimpleNamespace(
        method="dspark",
        uses_extract_hidden_states=lambda: False,
        use_eagle=lambda: False,
        uses_draft_model=lambda: True,
    )
    runner.vllm_config = SimpleNamespace(speculative_config=SimpleNamespace(disable_padded_drafter_batch=False))
    runner.input_batch = SimpleNamespace(num_reqs=1, vocab_size=100)
    runner.num_discarded_requests = int(mode == "discarded")
    runner.discard_request_indices = SimpleNamespace(gpu=torch.tensor([0]))
    runner.requests = {}
    runner.dcp_size = 1
    runner.use_aux_hidden_state_outputs = False
    runner.input_ids = SimpleNamespace(gpu=torch.arange(6, dtype=torch.int32))
    runner._get_positions = lambda n: torch.arange(n)
    runner.get_model = lambda: SimpleNamespace()
    order = []
    runner._copy_valid_sampled_token_count = MagicMock(side_effect=lambda *_: order.append("copy_count"))
    drafter = AscendDSparkProposer.__new__(AscendDSparkProposer)
    drafter.prepare_next_token_ids_padded = MagicMock(return_value=(torch.tensor([0]), torch.tensor([3])))

    def prepare(common, metadata, counts, **kwargs):
        return common, torch.arange(6), torch.tensor([0]), kwargs.get("num_rejected_tokens_gpu")

    drafter.prepare_inputs_padded = MagicMock(side_effect=prepare)
    drafts = torch.zeros((1, 5), dtype=torch.int64)
    drafter._propose = MagicMock(side_effect=lambda **_: (order.append("proposal"), drafts)[1])
    drafter.take_last_draft_probs = MagicMock(return_value=None)
    runner.drafter = drafter
    common = SimpleNamespace(num_reqs=2 if mode == "padded_requests" else 1)
    metadata = SimpleNamespace(max_spec_len=5, single_request_contiguous_logits=mode != "unproven_layout")
    output = SimpleNamespace(num_spec_tokens_to_schedule=5, num_scheduled_tokens={"request": 6})
    result = runner.propose_draft_token_ids(
        torch.tensor([[5, 4, 0, -1, -1, -1]], dtype=torch.int32),
        SimpleNamespace(),
        output,
        metadata,
        common,
        torch.arange(6),
        6,
        torch.zeros(6, 4),
    )
    assert result is drafts
    assert order == ["copy_count", "proposal"]
    assert drafter.prepare_next_token_ids_padded.call_count == int(mode != "fast")
    reused = drafter.prepare_inputs_padded.call_args.kwargs.get("num_rejected_tokens_gpu")
    if mode == "fast":
        assert reused.tolist() == [3]
    else:
        assert reused is None
    seed, count = runner._copy_valid_sampled_token_count.call_args.args
    assert seed.tolist() == [0]
    assert count.tolist() == [3]
