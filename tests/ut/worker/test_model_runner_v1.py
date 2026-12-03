import unittest
from collections import deque
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, call, patch

import numpy as np
import torch
from vllm.config import CUDAGraphMode
from vllm.model_executor.layers.attention import MLAAttention
from vllm.model_executor.models.deepseek_v2 import DeepseekV32IndexerCache
from vllm.sampling_params import SamplingParams
from vllm.v1.attention.backends.utils import reorder_batch_to_split_decodes_and_prefills
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    KVCacheTensor,
    UniformTypeKVCacheSpecs,
)
from vllm.v1.utils import CpuGpuBuffer
from vllm.v1.worker.gpu_input_batch import CachedRequestState, InputBatch
from vllm.v1.worker.gpu_model_runner import GPUModelRunner

from vllm_ascend.attention.mla_v1 import AscendMLABackend
from vllm_ascend.attention.utils import get_sfa_qsfa_packed_head_dim
from vllm_ascend.core.kv_cache_interface import AscendMLAAttentionSpec, AscendSFAIndexerCacheSpec
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.utils import AscendDeviceType
from vllm_ascend.worker.model_runner_v1 import NPUModelRunner


class TestSingleRequestPrepareInputs(unittest.TestCase):
    def test_contiguous_async_spec_tokens_avoid_scatter(self):
        for draft_count in (1, 5):
            with self.subTest(draft_count=draft_count):
                runner = NPUModelRunner.__new__(NPUModelRunner)
                runner.enable_prompt_embeds = False
                runner.input_batch = SimpleNamespace(
                    req_ids=["request"],
                    prev_req_id_to_index={"request": 0},
                    prev_sampled_token_ids=torch.tensor([[41]], dtype=torch.int32),
                )
                runner._draft_token_ids = torch.arange(10, 10 + draft_count, dtype=torch.int64).reshape(1, -1)
                runner.input_ids = SimpleNamespace(gpu=torch.full((draft_count + 1,), -1, dtype=torch.int32))
                scheduler_output = SimpleNamespace(
                    scheduled_spec_decode_tokens={"request": list(range(draft_count))}
                )

                with patch.object(GPUModelRunner, "_prepare_input_ids", side_effect=AssertionError("fallback")):
                    runner._prepare_input_ids(
                        scheduler_output,
                        1,
                        draft_count + 1,
                        np.array([draft_count + 1], dtype=np.int32),
                    )
                torch.testing.assert_close(
                    runner.input_ids.gpu,
                    torch.tensor([41, *range(10, 10 + draft_count)], dtype=torch.int32),
                )

    def test_request_replacement_uses_general_async_path(self):
        runner = NPUModelRunner.__new__(NPUModelRunner)
        runner.enable_prompt_embeds = False
        runner.input_batch = SimpleNamespace(
            req_ids=["new_request"],
            prev_req_id_to_index={},
            prev_sampled_token_ids=torch.tensor([[41]], dtype=torch.int32),
        )
        runner._draft_token_ids = torch.arange(5, dtype=torch.int32).reshape(1, -1)
        scheduler_output = SimpleNamespace(scheduled_spec_decode_tokens={"new_request": list(range(5))})
        with patch.object(GPUModelRunner, "_prepare_input_ids") as fallback:
            runner._prepare_input_ids(scheduler_output, 1, 6, np.array([6], dtype=np.int32))
        fallback.assert_called_once()

    def test_contiguous_tokens_and_indices_before_device_copy(self):
        cases = (
            (0, 1, False, False),
            (7, 6, False, True),
            (13, 4, True, False),
        )
        for start, count, prompt_embeds, spec_decode in cases:
            with self.subTest(start=start, count=count, prompt_embeds=prompt_embeds, spec_decode=spec_decode):
                runner = NPUModelRunner.__new__(NPUModelRunner)
                runner.engram_enabled = False
                runner.pin_memory = False
                runner.max_num_reqs = 1
                runner._private_circle_active = False
                runner._private_circle_compute_starts_cpu = torch.zeros(1, dtype=torch.int32)
                runner._has_gdn = False
                runner.dcp_size = 1
                runner.use_async_scheduling = True
                runner.speculative_config = None
                runner.enable_prompt_embeds = prompt_embeds
                runner.is_multimodal_model = False
                runner.arange_np = np.arange(32, dtype=np.int64)
                runner._positions_np_buf = np.empty(32, dtype=np.int64)
                runner.req_indices = SimpleNamespace(np=np.full(32, -1, dtype=np.int64))
                runner.query_pos = SimpleNamespace(np=np.full(32, -1, dtype=np.int64))
                runner._get_cumsum_and_arange = MagicMock(side_effect=AssertionError("batch path"))
                runner._build_attn_state = MagicMock(return_value=None)
                runner._compute_prev_positions = MagicMock()
                token_ids = torch.arange(32, dtype=torch.int32).reshape(1, 32)
                token_flags = (token_ids % 2 == 0)
                runner.input_batch = SimpleNamespace(
                    num_reqs=1,
                    num_computed_tokens_cpu=np.array([start], dtype=np.int32),
                    num_prompt_tokens=np.array([0], dtype=np.int32),
                    req_ids=["request"],
                    prev_req_id_to_index={},
                    req_prompt_embeds={},
                    token_ids_cpu_tensor=token_ids,
                    token_ids_cpu=token_ids.numpy(),
                    is_token_ids_tensor=token_flags,
                    block_table=SimpleNamespace(commit_block_table=MagicMock()),
                )
                runner.requests = {"request": SimpleNamespace(num_tokens=32)}
                runner.input_ids = SimpleNamespace(cpu=torch.full((32,), -1, dtype=torch.int32))
                runner.is_token_ids = SimpleNamespace(cpu=torch.zeros(32, dtype=torch.bool))
                runner.query_start_loc = SimpleNamespace(
                    np=np.zeros(2, dtype=np.int32),
                    copy_to_gpu=MagicMock(side_effect=RuntimeError("staged")),
                )
                scheduler_output = SimpleNamespace(
                    total_num_scheduled_tokens=count,
                    scheduled_spec_decode_tokens={"request": list(range(count - 1))} if spec_decode else {},
                    num_scheduled_tokens={"request": count},
                )
                with self.assertRaisesRegex(RuntimeError, "staged"):
                    runner._prepare_inputs(scheduler_output, np.array([count], dtype=np.int32))

                np.testing.assert_array_equal(runner.req_indices.np[:count], 0)
                np.testing.assert_array_equal(runner.query_pos.np[:count], np.arange(count))
                np.testing.assert_array_equal(runner._positions_np_buf[:count], np.arange(start, start + count))
                torch.testing.assert_close(runner.input_ids.cpu[:count], token_ids[0, start:start + count])
                if prompt_embeds:
                    torch.testing.assert_close(runner.is_token_ids.cpu[:count], token_flags[0, start:start + count])


class TestZeroTokenKVCompletion(unittest.TestCase):
    def test_kv_completion_poll_does_not_start_a_dp_model_step(self):
        # A finished P request can leave a zero-token cleanup step on just
        # one DP rank. EngineCore schedules the matching full dummy forward
        # separately; polling the connector must not add a metadata collective.
        for async_scheduling in (False, True):
            for role in ("kv_producer", "kv_consumer"):
                for dp_size in (1, 4):
                    with self.subTest(async_scheduling=async_scheduling, role=role, dp_size=dp_size):
                        self._check_completion_poll(async_scheduling, role, dp_size, "mp")

    def test_external_launcher_keeps_its_existing_dummy_step(self):
        self._check_completion_poll(False, "kv_producer", 4, "external_launcher")

    def _check_completion_poll(self, async_scheduling, role, dp_size, backend):
        runner = NPUModelRunner.__new__(NPUModelRunner)
        runner.ascend_config = SimpleNamespace(
            scheduler_config=SimpleNamespace(profiling_chunk_config=SimpleNamespace(enabled=False))
        )
        runner.execute_model_state = None
        runner.speculative_config = SimpleNamespace(use_ngram_gpu=lambda: False)
        runner.use_async_scheduling = async_scheduling
        runner.num_spec_tokens = 5
        runner.input_batch = SimpleNamespace(prev_req_id_to_index={})
        runner.is_kv_producer = role == "kv_producer"
        runner.is_kv_consumer = role == "kv_consumer"
        runner.parallel_config = SimpleNamespace(
            data_parallel_size=dp_size, distributed_executor_backend=backend
        )
        runner.vllm_config = SimpleNamespace(parallel_config=runner.parallel_config)
        runner.synchronize_input_prep = MagicMock(return_value=nullcontext())
        runner._update_states = MagicMock(return_value=None)
        runner._dummy_run = MagicMock()
        runner._sync_metadata_across_dp = MagicMock()
        runner._prepare_inputs = MagicMock()
        completion_output = object()
        runner.kv_connector_no_forward = MagicMock(return_value=completion_output)
        scheduler_output = SimpleNamespace(
            total_num_scheduled_tokens=0,
            num_scheduled_tokens={},
            scheduled_cached_reqs=SimpleNamespace(req_ids=[]),
            finished_req_ids={"first-request"},
            kv_connector_metadata=object(),
        )
        connector = MagicMock()
        module = "vllm_ascend.worker.model_runner_v1"
        with (
            patch(f"{module}.vllm_version_is", return_value=False),
            patch(f"{module}.get_pp_group", return_value=SimpleNamespace(world_size=1)),
            patch(f"{module}.has_kv_transfer_group", return_value=True),
            patch(f"{module}.get_kv_transfer_group", return_value=connector),
            patch(f"{module}.has_ec_transfer", return_value=False),
            patch(f"{module}.record_function_or_nullcontext", return_value=nullcontext()),
            patch(f"{module}.should_skip_allreduce_across_dp_group", return_value=False),
        ):
            output = runner.execute_model(scheduler_output)

        self.assertIs(output, completion_output)
        runner._update_states.assert_called_once_with(scheduler_output)
        connector.handle_preemptions.assert_called_once_with(scheduler_output.kv_connector_metadata)
        runner.kv_connector_no_forward.assert_called_once_with(scheduler_output, runner.vllm_config)
        runner._sync_metadata_across_dp.assert_not_called()
        runner._prepare_inputs.assert_not_called()
        if backend == "external_launcher" and dp_size > 1:
            runner._dummy_run.assert_called_once_with(1, skip_gdn_state_update=True)
        else:
            runner._dummy_run.assert_not_called()


class TestPrivateCircleRunnerSizing(unittest.TestCase):
    def test_parent_keeps_scheduler_level_replay_budget(self):
        scheduler_config = SimpleNamespace(
            max_num_batched_tokens=256,
            max_num_seqs=1,
        )
        vllm_config = SimpleNamespace(
            scheduler_config=scheduler_config,
            model_config=SimpleNamespace(
                hf_config=SimpleNamespace(model_type="deepseek_v4.1"),
                hf_text_config=SimpleNamespace(
                    model_type="deepseek_v4.1_text",
                    sliding_window=128,
                ),
            ),
        )
        parent_budgets = []

        def stop_after_observing_budget(_self, config, _device):
            parent_budgets.append(config.scheduler_config.max_num_batched_tokens)
            raise RuntimeError("stop after observing scheduler budget")

        with (
            patch(
                "vllm_ascend.worker.model_runner_v1.envs.VLLM_ASCEND_ENABLE_PRIVATE_CIRCLE_POOL",
                True,
            ),
            patch(
                "vllm_ascend.worker.model_runner_v1._torch_cuda_wrapper",
                return_value=nullcontext(),
            ),
            patch.object(GPUModelRunner, "__init__", stop_after_observing_budget),
            self.assertRaisesRegex(RuntimeError, "observing scheduler budget"),
        ):
            NPUModelRunner(vllm_config, torch.device("cpu"))

        self.assertEqual(parent_budgets, [256])
        self.assertEqual(scheduler_config.max_num_batched_tokens, 256)


class TestDummyRunSlotInvalidation(unittest.TestCase):
    def test_backend_metadata_sees_invalidated_dummy_slots(self):
        runner = NPUModelRunner.__new__(NPUModelRunner)
        runner.uniform_decode_query_len = 1
        runner.scheduler_config = SimpleNamespace(max_num_batched_tokens=8, max_num_seqs=8)
        runner.dynamic_eplb = False
        # use_dcp is a read-only property derived from dcp_size.
        runner.dcp_size = 1
        runner.speculative_config = None
        runner.use_compress = True
        runner._has_gdn = False

        runner._determine_batch_execution_and_padding = MagicMock(
            return_value=(CUDAGraphMode.NONE, SimpleNamespace(num_tokens=1, num_reqs=1), None, None, None)
        )
        runner._should_build_dummy_attn_metadata = MagicMock(return_value=True)
        runner.synchronize_input_prep = MagicMock(return_value=nullcontext())
        runner._get_cumsum_and_arange = MagicMock(return_value=np.array([1], dtype=np.int32))
        runner._pad_query_start_loc_for_fia = MagicMock(return_value=1)

        runner.optimistic_seq_lens_cpu = torch.zeros(8, dtype=torch.int32)
        runner.seq_lens = MagicMock()
        runner.query_pos = SimpleNamespace(np=np.zeros(8, dtype=np.int32))
        runner.query_start_loc = SimpleNamespace(np=np.zeros(9, dtype=np.int32), copy_to_gpu=MagicMock())
        runner.positions = MagicMock()
        runner._dsa_positions_cpu_buf = MagicMock()

        slot_mappings = [torch.tensor([3]), torch.tensor([7])]
        block_tables = MagicMock()
        block_tables.__getitem__.side_effect = lambda index: SimpleNamespace(
            slot_mapping=SimpleNamespace(gpu=slot_mappings[index])
        )
        runner.input_batch = SimpleNamespace(block_table=block_tables)
        runner.kv_cache_config = SimpleNamespace(kv_cache_groups=[object(), object()])

        def check_slots_before_build(**_kwargs):
            for slot_mapping in slot_mappings:
                torch.testing.assert_close(slot_mapping, torch.full_like(slot_mapping, -1))
            raise RuntimeError("metadata checked")

        runner._build_attention_metadata = check_slots_before_build

        with self.assertRaisesRegex(RuntimeError, "metadata checked"):
            runner._dummy_run(1)


class TestDummyRunDPSynchronization(unittest.TestCase):
    def test_dp_dummy_run_rebuilds_metadata_after_token_count_shrinks(self):
        runner = NPUModelRunner.__new__(NPUModelRunner)
        runner.uniform_decode_query_len = 6
        runner.scheduler_config = SimpleNamespace(max_num_batched_tokens=48, max_num_seqs=8)
        runner.dynamic_eplb = False
        runner.dcp_size = 2
        runner.speculative_config = SimpleNamespace(method="deepseek_mtp")
        runner.dcp_manager = MagicMock()
        runner.dcp_manager.query_lens_full = SimpleNamespace(
            cpu=torch.zeros(8, dtype=torch.int32),
            copy_to_gpu=MagicMock(),
        )
        runner.input_batch = SimpleNamespace(
            num_computed_tokens_cpu=np.zeros(8, dtype=np.int32),
            num_prompt_tokens=np.zeros(8, dtype=np.int32),
        )

        synced_tokens = torch.ones(8, dtype=torch.int32)
        runner._determine_batch_execution_and_padding = MagicMock(
            return_value=(
                CUDAGraphMode.NONE,
                SimpleNamespace(num_tokens=1, num_reqs=None),
                None,
                synced_tokens,
                None,
            )
        )
        runner._should_build_dummy_attn_metadata = MagicMock(return_value=False)
        runner.synchronize_input_prep = MagicMock(return_value=nullcontext())
        runner.maybe_dummy_run_with_lora = MagicMock(return_value=nullcontext())
        runner.lora_config = None
        runner.max_num_tokens = 48
        runner.device = torch.device("cpu")
        runner.supports_mm_inputs = False
        runner.model_config = SimpleNamespace(is_encoder_decoder=False)
        runner.enable_prompt_embeds = False
        runner.input_ids = SimpleNamespace(gpu=torch.zeros(48, dtype=torch.int64))
        runner.uses_mrope = False
        runner.uses_xdrope_dim = 0
        runner.positions = torch.zeros(48, dtype=torch.int64)
        runner.drafter = None
        runner.engram_enabled = True

        def check_engram_metadata(num_reqs, num_scheduled_tokens, num_tokens_padded):
            self.assertEqual(num_reqs, 1)
            np.testing.assert_array_equal(num_scheduled_tokens, np.array([1], dtype=np.int32))
            torch.testing.assert_close(runner.query_lens, torch.tensor([1], dtype=torch.int32))
            self.assertEqual(num_tokens_padded, 1)
            raise RuntimeError("engram metadata checked")

        runner._prepare_dummy_engram_history = MagicMock(side_effect=check_engram_metadata)

        with (
            patch(
                "vllm_ascend.worker.model_runner_v1.get_pp_group",
                return_value=SimpleNamespace(is_first_rank=True),
            ),
            patch("vllm_ascend.worker.model_runner_v1.lmhead_tp_enable", return_value=False),
            patch("vllm_ascend.worker.model_runner_v1.update_cos_sin"),
            self.assertRaisesRegex(RuntimeError, "engram metadata checked"),
        ):
            runner._dummy_run(6, uniform_decode=True)

        dcp_scheduled_tokens, dcp_num_reqs, *_ = runner.dcp_manager.init_batch_info.call_args.args
        np.testing.assert_array_equal(dcp_scheduled_tokens, np.array([1], dtype=np.int32))
        self.assertEqual(dcp_num_reqs, 1)
        torch.testing.assert_close(synced_tokens, torch.ones(8, dtype=torch.int32))


class TestDeviceMetadataFullGraphEvents(unittest.TestCase):
    def _make_dummy_runner(self, runtime_mode, events):
        runner = NPUModelRunner.__new__(NPUModelRunner)
        runner.uniform_decode_query_len = 1
        runner.scheduler_config = SimpleNamespace(max_num_batched_tokens=4, max_num_seqs=4)
        runner.dynamic_eplb = False
        runner.dcp_size = 1
        runner._determine_batch_execution_and_padding = MagicMock(
            return_value=(
                runtime_mode,
                SimpleNamespace(num_tokens=4, num_reqs=4),
                None,
                None,
                None,
            )
        )
        runner.synchronize_input_prep = nullcontext
        runner._should_build_dummy_attn_metadata = MagicMock(return_value=False)
        runner.maybe_dummy_run_with_lora = MagicMock(return_value=nullcontext())
        runner.lora_config = None
        runner.max_num_tokens = 4
        runner.device = torch.device("cpu")
        runner.supports_mm_inputs = False
        runner.model_config = SimpleNamespace(is_encoder_decoder=False)
        runner.enable_prompt_embeds = False
        runner.input_ids = SimpleNamespace(gpu=torch.zeros(4, dtype=torch.int64))
        runner.uses_mrope = False
        runner.uses_xdrope_dim = 0
        runner.positions = torch.zeros(4, dtype=torch.int64)
        runner.drafter = None
        runner.vllm_config = MagicMock()
        runner.ascend_config = SimpleNamespace(enable_force_eplb=False)
        runner.model = MagicMock()
        runner._has_sinks = False
        runner.use_aux_hidden_state_outputs = False
        runner.use_compress = False
        runner.engram_enabled = True
        runner._prepare_dummy_engram_history = MagicMock()
        runner._finalize_dump_data = MagicMock()
        runner.device_metadata_executor = None

        def model_forward(*args, **kwargs):
            events.append("forward")
            return torch.zeros((4, 1))

        runner._model_forward = MagicMock(side_effect=model_forward)
        return runner

    def test_full_mode_requires_external_events(self):
        for mode, uses_external_events, should_raise in (
            (CUDAGraphMode.FULL, False, True),
            (CUDAGraphMode.FULL, True, False),
            (CUDAGraphMode.PIECEWISE, False, False),
            (CUDAGraphMode.NONE, False, False),
        ):
            with self.subTest(mode=mode, uses_external_events=uses_external_events):
                runner = NPUModelRunner.__new__(NPUModelRunner)
                executor = SimpleNamespace(
                    submission_in_flight=True,
                    uses_external_events=uses_external_events,
                )
                runner.device_metadata_executor = executor

                if should_raise:
                    with self.assertRaisesRegex(RuntimeError, "requires external events"):
                        runner._prepare_device_metadata_for_forward(mode)
                else:
                    self.assertIs(runner._prepare_device_metadata_for_forward(mode), executor)

    def test_ignores_executor_without_active_submission(self):
        runner = NPUModelRunner.__new__(NPUModelRunner)
        executor = MagicMock(submission_in_flight=False)
        runner.device_metadata_executor = executor

        active_executor = runner._prepare_device_metadata_for_forward(CUDAGraphMode.FULL)

        self.assertIsNone(active_executor)

    def test_dummy_full_uses_external_events_without_global_wait(self):
        events = []
        runner = self._make_dummy_runner(CUDAGraphMode.FULL, events)
        executor = MagicMock(submission_in_flight=True)
        executor.uses_external_events = True
        executor.release.side_effect = lambda: events.append("release")
        runner.device_metadata_executor = executor
        context_kwargs = {}

        @contextmanager
        def forward_context(*args, **kwargs):
            context_kwargs.update(kwargs)
            events.append("context_enter")
            yield
            events.append("context_exit")

        with (
            patch("vllm_ascend.worker.model_runner_v1.get_pp_group", return_value=SimpleNamespace(is_first_rank=True)),
            patch("vllm_ascend.worker.model_runner_v1.lmhead_tp_enable", return_value=False),
            patch("vllm_ascend.worker.model_runner_v1.set_ascend_forward_context", forward_context),
            patch("vllm_ascend.worker.model_runner_v1.update_cos_sin"),
        ):
            runner._dummy_run(4, cudagraph_runtime_mode=CUDAGraphMode.FULL, is_graph_capturing=True)

        self.assertEqual(events, ["context_enter", "forward", "context_exit", "release"])
        self.assertFalse(context_kwargs["skip_compiled"])
        self.assertTrue(runner._model_forward.call_args.kwargs["prepare_engram_outside_model"])

    def test_dummy_engram_compile_warmup_and_profile_use_distinct_compile_modes(self):
        context_kwargs = {}
        for is_profile, expected_skip_compiled in ((False, False), (True, True)):
            with self.subTest(is_profile=is_profile):
                events = []
                runner = self._make_dummy_runner(CUDAGraphMode.NONE, events)
                context_kwargs.clear()

                @contextmanager
                def forward_context(*args, **kwargs):
                    context_kwargs.update(kwargs)
                    yield

                with (
                    patch(
                        "vllm_ascend.worker.model_runner_v1.get_pp_group",
                        return_value=SimpleNamespace(is_first_rank=True),
                    ),
                    patch(
                        "vllm_ascend.worker.model_runner_v1.lmhead_tp_enable",
                        return_value=False,
                    ),
                    patch(
                        "vllm_ascend.worker.model_runner_v1.set_ascend_forward_context",
                        forward_context,
                    ),
                    patch("vllm_ascend.worker.model_runner_v1.update_cos_sin"),
                ):
                    runner._dummy_run(
                        4,
                        cudagraph_runtime_mode=CUDAGraphMode.NONE,
                        is_profile=is_profile,
                    )

                self.assertEqual(context_kwargs["skip_compiled"], expected_skip_compiled)
                self.assertTrue(runner._model_forward.call_args.kwargs["prepare_engram_outside_model"])


class TestEngramForwardLifecycle(unittest.TestCase):
    def _runner(self, model):
        runner = NPUModelRunner.__new__(NPUModelRunner)
        runner.ascend_config = SimpleNamespace(multistream_engram_overlap=False)
        runner.model = model
        runner.engram_enabled = True
        runner._engram_num_reqs = 1
        runner._engram_num_tokens = 2
        runner.query_start_loc = SimpleNamespace(cpu=torch.tensor([0, 2]))
        runner.engram_lookback_token_ids = SimpleNamespace(gpu=torch.zeros((1, 3), dtype=torch.int64))
        runner.engram_lookback_dead_mask = SimpleNamespace(gpu=torch.ones((1, 3), dtype=torch.bool))
        runner.engram_current_dead_mask = SimpleNamespace(gpu=torch.zeros(2, dtype=torch.bool))
        runner._engram_history_advance_pending = False
        runner.enable_enpu = False
        runner._update_full_graph_params_if_needed = MagicMock()
        return runner

    def test_success_releases_engram_buffers(self):
        model = MagicMock(return_value=torch.ones((2, 4)))
        model.prepare_engram_inputs.return_value = {}
        runner = self._runner(model)

        with patch(
            "vllm_ascend.worker.model_runner_v1.get_forward_context",
            return_value=SimpleNamespace(),
        ):
            output = runner._model_forward(
                2,
                input_ids=torch.tensor([1, 2]),
                positions=torch.tensor([0, 1]),
            )

        assert output.shape == (2, 4)
        model.release_engram.assert_called_once_with()
        model.abort_engram.assert_not_called()

    def test_failure_aborts_engram_submission(self):
        model = MagicMock(side_effect=RuntimeError("forward failed"))
        model.prepare_engram_inputs.return_value = {}
        runner = self._runner(model)

        with (
            patch(
                "vllm_ascend.worker.model_runner_v1.get_forward_context",
                return_value=SimpleNamespace(),
            ),
            self.assertRaisesRegex(RuntimeError, "forward failed"),
        ):
            runner._model_forward(
                2,
                input_ids=torch.tensor([1, 2]),
                positions=torch.tensor([0, 1]),
            )

        model.abort_engram.assert_called_once_with()
        model.release_engram.assert_not_called()

    def test_async_history_commits_only_after_successful_forward(self):
        model = MagicMock(return_value=torch.ones((2, 4)))
        runner = self._runner(model)
        runner._engram_history_advance_pending = True
        runner._advance_engram_history = MagicMock()

        with patch(
            "vllm_ascend.worker.model_runner_v1.get_forward_context",
            return_value=SimpleNamespace(cudagraph_runtime_mode=CUDAGraphMode.NONE),
        ):
            runner._model_forward(
                2,
                input_ids=torch.tensor([1, 2]),
                positions=torch.tensor([0, 1]),
            )

        runner._advance_engram_history.assert_called_once_with(1)
        self.assertFalse(runner._engram_history_advance_pending)

    def test_failed_forward_discards_pending_async_history_commit(self):
        model = MagicMock(side_effect=RuntimeError("forward failed"))
        runner = self._runner(model)
        runner._engram_history_advance_pending = True
        runner._advance_engram_history = MagicMock()

        with (
            patch(
                "vllm_ascend.worker.model_runner_v1.get_forward_context",
                return_value=SimpleNamespace(cudagraph_runtime_mode=CUDAGraphMode.NONE),
            ),
            self.assertRaisesRegex(RuntimeError, "forward failed"),
        ):
            runner._model_forward(
                2,
                input_ids=torch.tensor([1, 2]),
                positions=torch.tensor([0, 1]),
            )

        runner._advance_engram_history.assert_not_called()
        self.assertFalse(runner._engram_history_advance_pending)

    def test_failed_release_discards_pending_async_history_commit(self):
        model = MagicMock(return_value=torch.ones((2, 4)))
        model.release_engram.side_effect = RuntimeError("release failed")
        runner = self._runner(model)
        runner._engram_history_advance_pending = True
        runner._advance_engram_history = MagicMock()

        with (
            patch(
                "vllm_ascend.worker.model_runner_v1.get_forward_context",
                return_value=SimpleNamespace(cudagraph_runtime_mode=CUDAGraphMode.NONE),
            ),
            self.assertRaisesRegex(RuntimeError, "release failed"),
        ):
            runner._model_forward(
                2,
                input_ids=torch.tensor([1, 2]),
                positions=torch.tensor([0, 1]),
            )

        model.abort_engram.assert_called_once_with()
        runner._advance_engram_history.assert_not_called()
        self.assertFalse(runner._engram_history_advance_pending)

    def test_full_graph_keeps_lookup_preparation_outside_model_forward(self):
        model = MagicMock(return_value=torch.ones((2, 4)))
        lookup = torch.ones((2, 4))
        mask = torch.ones(2, dtype=torch.bool)
        model.prepare_engram_inputs.return_value = {
            "engram_lookups": {1: lookup},
            "engram_mask": mask,
        }
        runner = self._runner(model)

        with patch(
            "vllm_ascend.worker.model_runner_v1.get_forward_context",
            return_value=SimpleNamespace(cudagraph_runtime_mode=CUDAGraphMode.FULL),
        ):
            runner._model_forward(
                2,
                input_ids=torch.tensor([1, 2]),
                positions=torch.tensor([0, 1]),
            )

        model.prepare_engram_inputs.assert_called_once()
        model.assert_called_once()
        model_kwargs = model.call_args.kwargs
        self.assertEqual(set(model_kwargs["engram_lookups"]), {1})
        self.assertIs(model_kwargs["engram_lookups"][1], lookup)
        self.assertIs(model_kwargs["engram_mask"], mask)
        self.assertNotIn("engram_query_start_loc", model_kwargs)

    def test_dummy_compile_warmup_keeps_lookup_preparation_outside_model_forward(self):
        model = MagicMock(return_value=torch.ones((2, 4)))
        lookup = torch.ones((4, 4))
        mask = torch.ones(4, dtype=torch.bool)
        model.prepare_engram_inputs.return_value = {
            "engram_lookups": {1: lookup},
            "engram_mask": mask,
        }
        runner = self._runner(model)

        with patch(
            "vllm_ascend.worker.model_runner_v1.get_forward_context",
            return_value=SimpleNamespace(cudagraph_runtime_mode=CUDAGraphMode.NONE),
        ):
            runner._model_forward(
                2,
                input_ids=torch.tensor([1, 2]),
                positions=torch.tensor([0, 1]),
                prepare_engram_outside_model=True,
            )

        model.prepare_engram_inputs.assert_called_once()
        model_kwargs = model.call_args.kwargs
        self.assertIs(model_kwargs["engram_lookups"][1], lookup)
        self.assertIs(model_kwargs["engram_mask"], mask)
        self.assertNotIn("engram_query_start_loc", model_kwargs)

    def test_dummy_history_stages_same_padded_request_mapping_as_real_forward(self):
        runner = self._runner(MagicMock())
        buffer = TestEngramAsyncHistory._Buffer
        runner.req_indices = buffer(torch.full((8,), 99, dtype=torch.int32))
        runner.query_pos = buffer(torch.full((8,), 99, dtype=torch.int32))
        runner.query_start_loc = buffer(torch.zeros(5, dtype=torch.int32))
        runner.engram_lookback_token_ids = buffer(torch.zeros((4, 3), dtype=torch.int64))
        runner.engram_lookback_dead_mask = buffer(torch.zeros((4, 3), dtype=torch.bool))
        runner.engram_current_dead_mask = buffer(torch.zeros(8, dtype=torch.bool))
        runner.input_ids = buffer(torch.full((8,), 99, dtype=torch.int64))
        runner._prepare_dummy_engram_history(2, np.array([1, 2], dtype=np.int32), 4)
        self.assertEqual(runner.req_indices.gpu[:4].tolist(), [0, 1, 1, 0])
        self.assertEqual(runner.query_pos.gpu[:4].tolist(), [0, 0, 1, 0])
        self.assertEqual(runner.engram_current_dead_mask.gpu[:4].tolist(), [False, False, False, True])
        self.assertEqual(runner.input_ids.gpu[:4].tolist(), [0, 0, 0, 0])
        self.assertEqual(runner._engram_num_tokens, 3)
        self.assertFalse(runner._engram_history_advance_pending)

    def test_multistream_full_and_dummy_pass_stable_device_inputs_without_pre_hook(self):
        for mode in (CUDAGraphMode.NONE, CUDAGraphMode.FULL):
            for dummy in (False, True):
                model = MagicMock(return_value=torch.ones((4, 4)))
                runner = self._runner(model)
                runner.ascend_config.multistream_engram_overlap = True
                runner.num_spec_tokens = 1
                # Multistream only needs the device mappings, including on replay.
                runner.query_start_loc = None
                runner.req_indices = SimpleNamespace(gpu=torch.tensor([1, 0, 99, 99]))
                runner.query_pos = SimpleNamespace(gpu=torch.tensor([0, 0, 99, 99]))
                runner.engram_lookback_token_ids.gpu = torch.zeros((4, 3), dtype=torch.int64)
                runner.engram_lookback_dead_mask.gpu = torch.zeros((4, 3), dtype=torch.bool)
                runner.engram_current_dead_mask.gpu = torch.zeros(4, dtype=torch.bool)
                runner._engram_num_reqs = 2
                with patch(
                    "vllm_ascend.worker.model_runner_v1.get_forward_context",
                    return_value=SimpleNamespace(cudagraph_runtime_mode=mode),
                ):
                    runner._model_forward(
                        4,
                        input_ids=torch.arange(4),
                        positions=torch.arange(4),
                        prepare_engram_outside_model=dummy,
                    )
                model.prepare_engram_inputs.assert_not_called()
                kwargs = model.call_args.kwargs
                self.assertNotIn("engram_query_start_loc", kwargs)
                self.assertNotIn("engram_lookups", kwargs)
                self.assertIs(kwargs["engram_request_ids"], runner.req_indices.gpu)
                self.assertIs(kwargs["engram_local_positions"], runner.query_pos.gpu)
                self.assertIs(kwargs["engram_lookback_token_ids"], runner.engram_lookback_token_ids.gpu)
                self.assertIs(kwargs["engram_current_dead_mask"], runner.engram_current_dead_mask.gpu)
                self.assertFalse(kwargs["engram_single_token_per_request"])
                self.assertEqual(kwargs["engram_request_ids"].tolist(), [1, 0, 0, 0])
                self.assertEqual(kwargs["engram_local_positions"].tolist(), [0, 0, 0, 0])
                self.assertEqual(kwargs["engram_current_dead_mask"].tolist(), [False, False, True, True])

    def test_multistream_single_token_decode_selects_dense_history_path(self):
        model = MagicMock(return_value=torch.ones((4, 4)))
        runner = self._runner(model)
        runner.ascend_config.multistream_engram_overlap = True
        runner.num_spec_tokens = 0
        runner.req_indices = SimpleNamespace(gpu=torch.tensor([0, 1, 99, 99]))
        runner.query_pos = SimpleNamespace(gpu=torch.tensor([0, 0, 99, 99]))
        runner.engram_lookback_token_ids.gpu = torch.zeros((4, 3), dtype=torch.int64)
        runner.engram_lookback_dead_mask.gpu = torch.zeros((4, 3), dtype=torch.bool)
        runner.engram_current_dead_mask.gpu = torch.zeros(4, dtype=torch.bool)
        runner._engram_num_reqs = 2
        runner._engram_num_tokens = 2

        with patch(
            "vllm_ascend.worker.model_runner_v1.get_forward_context",
            return_value=SimpleNamespace(cudagraph_runtime_mode=CUDAGraphMode.FULL),
        ):
            runner._model_forward(
                4,
                input_ids=torch.arange(4),
                positions=torch.arange(4),
            )

        kwargs = model.call_args.kwargs
        self.assertTrue(kwargs["engram_single_token_per_request"])
        self.assertEqual(kwargs["engram_request_ids"].tolist(), [0, 1, 0, 0])
        self.assertEqual(kwargs["engram_local_positions"].tolist(), [0, 0, 0, 0])
        self.assertEqual(
            kwargs["engram_current_dead_mask"].tolist(),
            [False, False, True, True],
        )


class TestDSparkAuxCaptureMode(unittest.TestCase):
    def _build_runner(
        self,
        *,
        model_type: str,
        architecture: str,
        use_dspark: bool = True,
    ):
        runner = NPUModelRunner.__new__(NPUModelRunner)
        runner.speculative_config = SimpleNamespace(
            use_dspark=MagicMock(return_value=use_dspark),
            draft_model_config=SimpleNamespace(
                hf_config=SimpleNamespace(
                    model_type=model_type,
                    architectures=[architecture],
                )
            ),
        )
        return runner

    def test_qwen3_gqa_dspark_uses_materialized_stream(self):
        runner = self._build_runner(
            model_type="qwen3",
            architecture="Qwen3DSparkModel",
        )

        self.assertTrue(runner._draft_uses_qwen3_gqa_dspark())

    def test_mla_dspark_keeps_raw_stream(self):
        runner = self._build_runner(
            model_type="kimi_k3_dspark",
            architecture="KimiK3DSparkForCausalLM",
        )

        self.assertFalse(runner._draft_uses_qwen3_gqa_dspark())

    def test_non_dspark_keeps_raw_stream(self):
        runner = self._build_runner(
            model_type="qwen3",
            architecture="Qwen3DSparkModel",
            use_dspark=False,
        )

        self.assertFalse(runner._draft_uses_qwen3_gqa_dspark())


class TestAcceptedTokenSnapshot(unittest.TestCase):
    def _build_runner(self):
        runner = NPUModelRunner.__new__(NPUModelRunner)
        runner.use_async_scheduling = True
        runner.speculative_config = object()
        runner.model_config = SimpleNamespace(is_hybrid=True)
        runner.cache_config = SimpleNamespace(mamba_cache_mode="align")
        runner.num_accepted_tokens = CpuGpuBuffer(12, dtype=torch.int32, device=torch.device("cpu"), pin_memory=False)
        runner.prev_positions = CpuGpuBuffer(12, dtype=torch.int32, device=torch.device("cpu"), pin_memory=False)
        batch_counts = torch.ones(12, dtype=torch.int32)
        runner.input_batch = SimpleNamespace(
            num_accepted_tokens_cpu=batch_counts.numpy(),
            num_accepted_tokens_cpu_tensor=batch_counts,
        )
        runner.num_accepted_tokens_event = MagicMock()
        return runner

    def test_snapshot_survives_request_replacement_and_backend_reorder(self):
        runner = self._build_runner()
        with patch("vllm.v1.worker.gpu_input_batch.PIN_MEMORY", False):
            batch = InputBatch(
                max_num_reqs=12,
                max_model_len=32,
                max_num_batched_tokens=32,
                device=torch.device("cpu"),
                vocab_size=128,
                block_sizes=[4],
                kernel_block_sizes=[4],
                max_num_blocks_per_req=[8],
                num_spec_tokens=3,
            )
        runner.input_batch = batch
        for req_id in ("A", "B", "C"):
            batch.add_request(
                CachedRequestState(
                    req_id=req_id,
                    prompt_token_ids=[10, 11],
                    mm_features=[],
                    sampling_params=SamplingParams(temperature=0),
                    generator=None,
                    block_ids=([1],),
                    num_computed_tokens=2,
                    output_token_ids=[],
                )
            )
        batch.refresh_metadata()
        batch.prev_req_id_to_index = dict(batch.req_id_to_index)
        runner._get_mamba_bufs = MagicMock()
        runner.kv_cache_config = object()
        runner.compilation_config = SimpleNamespace(static_forward_context={})
        runner.model = MagicMock()

        # Only replace the device kernel boundary; use real InputBatch mutations.
        def postprocess(**kwargs):
            kwargs["num_accepted_tokens_cpu_tensor"][:3].copy_(kwargs["num_accepted_tokens_gpu"][:3])

        with patch(
            "vllm_ascend.worker.model_runner_v1.mamba_utils.postprocess_mamba_align_gpu",
            side_effect=postprocess,
        ):
            runner._update_states_after_model_execute(
                torch.tensor([[10, 11, -1, -1], [10, 11, 12, -1], [10, 11, 12, 13]]),
                SimpleNamespace(),
            )
        runner.num_accepted_tokens_event.record.assert_called_once()
        np.testing.assert_array_equal(runner.num_accepted_tokens.np[:3], [2, 3, 4])

        batch.remove_request("A")
        batch.add_request(
            CachedRequestState(
                req_id="D",
                prompt_token_ids=[10] * 16,
                mm_features=[],
                sampling_params=SamplingParams(temperature=0),
                generator=None,
                block_ids=([2],),
                num_computed_tokens=0,
                output_token_ids=[],
            )
        )
        batch.condense()
        self.assertTrue(
            reorder_batch_to_split_decodes_and_prefills(
                batch,
                SimpleNamespace(num_scheduled_tokens={"B": 4, "C": 4, "D": 16}),
                decode_threshold=4,
            )
        )
        batch.refresh_metadata()
        runner._compute_prev_positions(batch.num_reqs)
        runner._sync_num_accepted_tokens(batch.num_reqs, has_prev_mapping=True)

        expected = [{"B": 3, "C": 4, "D": 1}[req_id] for req_id in batch.req_ids]
        np.testing.assert_array_equal(runner.num_accepted_tokens.np[:3], expected)
        np.testing.assert_array_equal(batch.num_accepted_tokens_cpu[:3], expected)

    def test_sync_respects_snapshot_and_current_batch_ownership(self):
        for async_scheduling, has_prev_mapping, expected in (
            (True, True, [4, 1, 3]),
            (True, False, [1, 1, 1]),
            (False, True, [5, 6, 7]),
        ):
            with self.subTest(async_scheduling=async_scheduling, has_prev_mapping=has_prev_mapping):
                runner = self._build_runner()
                runner.use_async_scheduling = async_scheduling
                runner.num_accepted_tokens.np[:] = np.arange(12)
                runner.num_accepted_tokens.np[[11, 4]] = [4, 3]
                runner.prev_positions.np[:3] = [11, -1, 4]
                runner.input_batch.num_accepted_tokens_cpu[:3] = [5, 6, 7]

                runner._sync_num_accepted_tokens(3, has_prev_mapping=has_prev_mapping)

                np.testing.assert_array_equal(runner.num_accepted_tokens.np[:3], expected)
                np.testing.assert_array_equal(runner.input_batch.num_accepted_tokens_cpu[:3], expected)

    def test_non_align_postprocess_keeps_an_independent_snapshot(self):
        for mode in ("none", "all"):
            with self.subTest(mode=mode):
                runner = self._build_runner()
                runner.cache_config.mamba_cache_mode = mode
                runner.kv_cache_config = object()
                runner.requests = {}
                runner.mamba_state_idx = {}
                runner.num_spec_tokens = 3
                with patch("vllm_ascend.worker.model_runner_v1.mamba_utils.postprocess_mamba_all") as postprocess_all:
                    runner._update_states_after_model_execute(torch.tensor([[10, -1], [11, 12]]), SimpleNamespace())
                np.testing.assert_array_equal(runner.num_accepted_tokens.np[:2], [1, 2])
                np.testing.assert_array_equal(runner.input_batch.num_accepted_tokens_cpu[:2], [1, 1])
                self.assertEqual(postprocess_all.call_count, int(mode == "all"))
                runner.num_accepted_tokens_event.record.assert_called_once()


class TestNPUModelRunnerKVCache(unittest.TestCase):
    def _build_runner(self):
        runner = NPUModelRunner.__new__(NPUModelRunner)
        runner.device = torch.device("cpu")
        runner.use_sparse = False
        runner.enable_sparse_sfa_c8 = False
        runner.enable_sparse_li_c8 = False
        runner.use_compress = False
        runner.use_hybrid_blocks = False
        runner.hybrid_with_attn_and_mamba = False
        runner.sfa_dcp_replicated_indexer_size = 1
        runner.runner_only_attn_layers = set()
        runner.is_kv_consumer = False
        runner.sparse_kv_offload_enabled = False
        runner.sparse_kv_offload_config = MagicMock()
        runner.tp_rank = 0
        runner.vllm_config = MagicMock()
        runner.vllm_config.kv_transfer_config = None
        runner.model_config = MagicMock()
        runner.model_config.use_mla = True
        backend = MagicMock()
        backend.get_kv_cache_shape.side_effect = lambda num_blocks, block_size, num_kv_heads, head_size: (
            2,
            num_blocks,
            block_size,
            num_kv_heads,
            head_size,
        )
        runner.attn_backend = backend
        return runner

    def test_allocate_kv_cache_uses_layer_spec_for_draft_gqa(self):
        runner = self._build_runner()
        runner.sparse_kv_offload_enabled = False
        kv_cache_spec = FullAttentionSpec(
            block_size=16,
            num_kv_heads=8,
            head_size=64,
            head_size_v=64,
            dtype=torch.float16,
        )
        kv_cache_config = KVCacheConfig(
            num_blocks=2,
            kv_cache_tensors=[KVCacheTensor(size=kv_cache_spec.page_size_bytes * 2, shared_by=["draft_attn"])],
            kv_cache_groups=[KVCacheGroupSpec(layer_names=["draft_attn"], kv_cache_spec=kv_cache_spec)],
        )

        kv_cache_raw_tensors = runner._allocate_kv_cache_tensors(kv_cache_config)
        k_cache_raw, v_cache_raw = kv_cache_raw_tensors["draft_attn"]

        self.assertEqual(k_cache_raw.numel(), kv_cache_spec.page_size_bytes)
        self.assertEqual(v_cache_raw.numel(), kv_cache_spec.page_size_bytes)

    @patch("vllm_ascend.worker.model_runner_v1.get_layers_from_vllm_config")
    def test_mla_rope_modes_and_cache_layers_use_separate_metadata_groups(self, mock_get_layers):
        class FakeBuilder:
            def __init__(self, _spec, layer_names, _config, _device):
                self.layer_names = layer_names

        class FakeMLABackend(AscendMLABackend):
            @classmethod
            def full_cls_name(cls):
                return "test.FakeMLABackend"

            @classmethod
            def get_builder_cls(cls):
                return FakeBuilder

        class FakeCacheBackend:
            @classmethod
            def full_cls_name(cls):
                return "test.FakeCacheBackend"

            @classmethod
            def get_builder_cls(cls):
                return FakeBuilder

        runner = self._build_runner()
        runner.attn_groups = []
        runner._check_and_update_cudagraph_mode = MagicMock()
        runner.calculate_reorder_batch_threshold = MagicMock()

        target_layer = "language_model.model.layers.0.self_attn.attn"
        draft_layer = "model.layers.0.self_attn.attn"
        cache_layer = "language_model.model.layers.0.self_attn.indexer.k_cache"
        target_attn = MagicMock(spec=MLAAttention)
        target_attn.impl = SimpleNamespace(use_mla_rope=False)
        target_attn.get_attn_backend.return_value = FakeMLABackend
        draft_attn = MagicMock(spec=MLAAttention)
        draft_attn.impl = SimpleNamespace(use_mla_rope=True)
        draft_attn.get_attn_backend.return_value = FakeMLABackend
        mock_get_layers.return_value = {
            target_layer: target_attn,
            draft_layer: draft_attn,
            cache_layer: SimpleNamespace(get_attn_backend=lambda: FakeCacheBackend),
        }
        specs = {
            target_layer: AscendMLAAttentionSpec(
                block_size=16,
                num_kv_heads=1,
                head_size=576,
                dtype=torch.bfloat16,
            ),
            draft_layer: AscendMLAAttentionSpec(
                block_size=16,
                num_kv_heads=1,
                head_size=576,
                dtype=torch.bfloat16,
            ),
            cache_layer: AscendMLAAttentionSpec(
                block_size=16,
                num_kv_heads=1,
                head_size=576,
                dtype=torch.bfloat16,
            ),
        }
        group_spec = UniformTypeKVCacheSpecs.from_specs(specs)
        self.assertIsNotNone(group_spec)
        assert group_spec is not None
        kv_cache_config = KVCacheConfig(
            num_blocks=2,
            kv_cache_tensors=[],
            kv_cache_groups=[
                KVCacheGroupSpec(
                    layer_names=[target_layer, draft_layer, cache_layer],
                    kv_cache_spec=group_spec,
                )
            ],
        )

        runner.initialize_attn_backend(kv_cache_config)

        self.assertEqual(len(runner.attn_groups), 1)
        self.assertEqual(
            {tuple(group.layer_names) for group in runner.attn_groups[0]},
            {(target_layer,), (draft_layer,), (cache_layer,)},
        )

    def test_explicit_capture_sizes_must_align_spec_decode_and_sp(self):
        for capture_sizes, expected_tp_size in (([48, 96], 1), ([16, 32], 16)):
            with self.subTest(capture_sizes=capture_sizes):
                runner = self._build_runner()
                compilation_config = SimpleNamespace(
                    pass_config=SimpleNamespace(enable_sp=True),
                    cudagraph_capture_sizes=capture_sizes,
                    resolve_cudagraph_mode_and_sizes=MagicMock(return_value=CUDAGraphMode.FULL_DECODE_ONLY),
                )
                runner.compilation_config = compilation_config
                runner.vllm_config.compilation_config = compilation_config
                runner.parallel_config = SimpleNamespace(tensor_parallel_size=16)
                runner.uniform_decode_query_len = 6
                runner.kv_cache_config = SimpleNamespace()
                runner.max_num_reqs = 16
                runner.cudagraph_dispatcher = MagicMock()
                runner.cudagraph_dispatcher.get_capture_descs.return_value = []
                runner.speculative_config = None
                runner.drafter = None
                runner.use_aclgraph = False

                runner._check_and_update_cudagraph_mode([], [])

                call_kwargs = compilation_config.resolve_cudagraph_mode_and_sizes.call_args.kwargs
                self.assertEqual(
                    call_kwargs["tensor_parallel_size"],
                    expected_tp_size,
                )

    def test_sparse_c8_indexer_reuses_raw_cache_from_shared_descriptor(self):
        runner = self._build_runner()
        layer_names = [
            "model.layers.1.self_attn.indexer.k_cache",
            "model.layers.3.self_attn.indexer.k_cache",
        ]
        indexer_spec = AscendSFAIndexerCacheSpec(
            block_size=2,
            num_kv_heads=1,
            head_size=4,
            dtype=torch.int8,
            scale_dim=1,
            scale_dtype=torch.float16,
            cache_sparse_li_c8=True,
        )
        kv_cache_config = KVCacheConfig(
            num_blocks=2,
            kv_cache_tensors=[
                KVCacheTensor(
                    size=indexer_spec.page_size_bytes * 2,
                    shared_by=layer_names,
                )
            ],
            kv_cache_groups=[
                KVCacheGroupSpec(
                    layer_names=layer_names,
                    kv_cache_spec=indexer_spec,
                )
            ],
        )

        raw_caches = runner._allocate_kv_cache_tensors(kv_cache_config)

        assert raw_caches[layer_names[0]][0] is raw_caches[layer_names[1]][0]
        assert raw_caches[layer_names[0]][1] is raw_caches[layer_names[1]][1]

    def test_reshape_kv_cache_uses_layer_spec_for_draft_gqa(self):
        runner = self._build_runner()
        runner.sparse_kv_offload_enabled = False
        kv_cache_spec = FullAttentionSpec(
            block_size=16,
            num_kv_heads=8,
            head_size=64,
            head_size_v=64,
            dtype=torch.float16,
        )
        kv_cache_config = KVCacheConfig(
            num_blocks=2,
            kv_cache_tensors=[KVCacheTensor(size=kv_cache_spec.page_size_bytes * 2, shared_by=["draft_attn"])],
            kv_cache_groups=[KVCacheGroupSpec(layer_names=["draft_attn"], kv_cache_spec=kv_cache_spec)],
        )
        kv_cache_raw_tensors = runner._allocate_kv_cache_tensors(kv_cache_config)
        runner._kv_cache_spec_attn_group_iterator = lambda: [
            SimpleNamespace(
                kv_cache_spec=kv_cache_spec,
                backend=runner.attn_backend,
                layer_names=["draft_attn"],
            )
        ]

        kv_caches = runner._reshape_kv_cache_tensors(kv_cache_config, kv_cache_raw_tensors)
        k_cache, v_cache = kv_caches["draft_attn"]

        self.assertEqual(k_cache.shape, (2, 16, 8, 64))
        self.assertEqual(v_cache.shape, (2, 16, 8, 64))

    @patch("vllm_ascend.worker.model_runner_v1.get_layers_from_vllm_config")
    def test_hybrid_mla_cache_uses_logical_kernel_block_shape(
        self,
        mock_get_layers,
    ):
        """A 384-token scheduler page is exposed as three 128-token blocks."""
        runner = self._build_runner()
        runner.use_hybrid_blocks = True
        runner.hybrid_with_attn_and_mamba = False
        runner.model_config.hf_text_config = SimpleNamespace(
            kv_lora_rank=512,
            qk_rope_head_dim=64,
        )

        layer_name = "draft_attn"
        attn_module = MLAAttention.__new__(MLAAttention)
        torch.nn.Module.__init__(attn_module)
        attn_module.kv_lora_rank = 512
        attn_module.qk_rope_head_dim = 64
        mock_get_layers.return_value = {layer_name: attn_module}

        physical_block_size = 384
        kernel_block_size = 128
        num_physical_blocks = 2
        kv_cache_spec = AscendMLAAttentionSpec(
            block_size=physical_block_size,
            num_kv_heads=1,
            head_size=512 + 64,
            dtype=torch.bfloat16,
        )
        kv_cache_config = KVCacheConfig(
            num_blocks=num_physical_blocks,
            kv_cache_tensors=[
                KVCacheTensor(
                    size=kv_cache_spec.page_size_bytes * num_physical_blocks,
                    shared_by=[layer_name],
                )
            ],
            kv_cache_groups=[
                KVCacheGroupSpec(
                    layer_names=[layer_name],
                    kv_cache_spec=kv_cache_spec,
                )
            ],
        )

        # Raw cache tensors are byte buffers. Together they contain two
        # physical pages: 512 latent dimensions plus 64 RoPE dimensions.
        raw_k_cache = torch.empty(
            num_physical_blocks * physical_block_size * 512 * 2,
            dtype=torch.uint8,
        )
        raw_v_cache = torch.empty(
            num_physical_blocks * physical_block_size * 64 * 2,
            dtype=torch.uint8,
        )
        backend = MagicMock()
        backend.get_supported_kernel_block_sizes.return_value = [kernel_block_size]
        backend.get_kv_cache_shape.side_effect = lambda num_blocks, block_size, num_kv_heads, head_size: (
            num_blocks,
            block_size,
            num_kv_heads,
            head_size,
        )
        runner._kv_cache_spec_attn_group_iterator = lambda: [
            SimpleNamespace(
                kv_cache_spec=kv_cache_spec,
                backend=backend,
                layer_names=[layer_name],
            )
        ]

        k_cache, v_cache = runner._reshape_kv_cache_tensors(
            kv_cache_config,
            {layer_name: (raw_k_cache, raw_v_cache)},
        )[layer_name]

        num_kernel_blocks = num_physical_blocks * physical_block_size // kernel_block_size
        self.assertEqual(k_cache.shape, (num_kernel_blocks, 128, 1, 512))
        self.assertEqual(v_cache.shape, (num_kernel_blocks, 128, 1, 64))
        self.assertEqual(
            backend.get_kv_cache_shape.call_args.args[:2],
            (num_kernel_blocks, kernel_block_size),
        )

    @patch("vllm_ascend.worker.model_runner_v1.has_ec_transfer", return_value=False)
    @patch("vllm_ascend.worker.model_runner_v1.get_layers_from_vllm_config")
    def test_sparse_layer_without_indexer_allocates_only_mla_kv_cache(
        self,
        mock_get_layers,
        _mock_has_ec_transfer,
    ):
        runner = self._build_runner()
        runner.use_sparse = True
        runner.block_size = 16
        runner.kv_cache_dtype = torch.bfloat16
        runner.shared_kv_cache_layers = {}
        runner.ascend_config = MagicMock()
        runner.model_config.hf_text_config = SimpleNamespace(
            kv_lora_rank=512,
            qk_rope_head_dim=64,
        )
        runner.vllm_config.cache_config.cache_dtype = "auto"
        runner.sparse_kv_offload_enabled = False

        attn_module = MLAAttention.__new__(MLAAttention)
        torch.nn.Module.__init__(attn_module)
        attn_module.impl = SimpleNamespace(
            has_indexer=False,
            enable_sparse_sfa_c8=False,
            enable_sparse_li_c8=False,
        )
        attn_module.kv_lora_rank = 512
        attn_module.qk_rope_head_dim = 64
        layer_name = "model.layers.1.self_attn.attn"
        mock_get_layers.return_value = {layer_name: attn_module}

        specs = runner.get_kv_cache_spec()
        self.assertEqual(set(specs), {layer_name})
        spec = specs[layer_name]
        self.assertEqual(spec.head_size, 512 + 64)
        self.assertFalse(hasattr(spec, "separate_sfa_indexer_cache"))

        kv_cache_config = KVCacheConfig(
            num_blocks=2,
            kv_cache_tensors=[
                KVCacheTensor(
                    size=spec.page_size_bytes * 2,
                    shared_by=[layer_name],
                )
            ],
            kv_cache_groups=[
                KVCacheGroupSpec(
                    layer_names=[layer_name],
                    kv_cache_spec=spec,
                )
            ],
        )

        raw_caches = runner._allocate_kv_cache_tensors(kv_cache_config)
        raw_k_cache, raw_v_cache = raw_caches[layer_name]

        self.assertEqual(raw_k_cache.numel(), 2 * 16 * 512 * 2)
        self.assertEqual(raw_v_cache.numel(), 2 * 16 * 64 * 2)

    @patch("vllm_ascend.worker.model_runner_v1.has_ec_transfer", return_value=False)
    @patch("vllm_ascend.worker.model_runner_v1.get_layers_from_vllm_config")
    def test_sparse_indexer_allocates_separate_replicated_cache_tensor(
        self,
        mock_get_layers,
        _mock_has_ec_transfer,
    ):
        runner = self._build_runner()
        runner.use_sparse = True
        runner.block_size = 16
        runner.sfa_dcp_replicated_indexer_size = 2
        runner.kv_cache_dtype = torch.bfloat16
        runner.shared_kv_cache_layers = {}
        runner.ascend_config = MagicMock()
        runner.ascend_config.is_sparse_li_c8_layer.return_value = False
        runner.model_config.hf_text_config = SimpleNamespace(
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            index_head_dim=128,
        )
        runner.vllm_config.cache_config.cache_dtype = "auto"
        runner.sparse_kv_offload_enabled = False

        attn_module = MLAAttention.__new__(MLAAttention)
        torch.nn.Module.__init__(attn_module)
        attn_module.impl = SimpleNamespace(
            has_indexer=True,
            enable_sparse_sfa_c8=False,
            enable_sparse_li_c8=False,
        )
        attn_module.kv_lora_rank = 512
        attn_module.qk_rope_head_dim = 64
        indexer_module = DeepseekV32IndexerCache.__new__(DeepseekV32IndexerCache)
        torch.nn.Module.__init__(indexer_module)
        attn_layer_name = "model.layers.1.self_attn.attn"
        indexer_layer_name = "model.layers.1.self_attn.indexer.k_cache"
        mock_get_layers.return_value = {
            attn_layer_name: attn_module,
            indexer_layer_name: indexer_module,
        }

        specs = runner.get_kv_cache_spec()
        main_spec = specs[attn_layer_name]
        indexer_spec = specs[indexer_layer_name]
        self.assertIsInstance(indexer_spec, AscendSFAIndexerCacheSpec)
        self.assertEqual(main_spec.page_size_bytes, 16 * (512 + 64) * 2)
        self.assertEqual(indexer_spec.page_size_bytes, 2 * 16 * 128 * 2)

        group_spec = UniformTypeKVCacheSpecs.from_specs(specs)
        self.assertIsNotNone(group_spec)
        kv_cache_config = KVCacheConfig(
            num_blocks=2,
            kv_cache_tensors=[
                KVCacheTensor(
                    size=main_spec.page_size_bytes * 2,
                    shared_by=[attn_layer_name],
                ),
                KVCacheTensor(
                    size=indexer_spec.page_size_bytes * 2,
                    shared_by=[indexer_layer_name],
                ),
            ],
            kv_cache_groups=[
                KVCacheGroupSpec(
                    layer_names=[attn_layer_name, indexer_layer_name],
                    kv_cache_spec=group_spec,
                )
            ],
        )

        raw_caches = runner._allocate_kv_cache_tensors(kv_cache_config)
        raw_k_cache, raw_v_cache = raw_caches[attn_layer_name]
        (raw_indexer_cache,) = raw_caches[indexer_layer_name]

        self.assertEqual(raw_k_cache.numel(), 2 * 16 * 512 * 2)
        self.assertEqual(raw_v_cache.numel(), 2 * 16 * 64 * 2)
        self.assertEqual(raw_indexer_cache.numel(), 2 * 2 * 16 * 128 * 2)

        backend = MagicMock()
        backend.get_kv_cache_shape.side_effect = lambda num_blocks, block_size, num_kv_heads, head_size: (
            num_blocks,
            block_size,
            num_kv_heads,
            head_size,
        )
        runner._kv_cache_spec_attn_group_iterator = lambda: [
            SimpleNamespace(
                kv_cache_spec=main_spec,
                backend=backend,
                layer_names=[attn_layer_name],
            ),
            SimpleNamespace(
                kv_cache_spec=indexer_spec,
                backend=backend,
                layer_names=[indexer_layer_name],
            ),
        ]

        caches = runner._reshape_kv_cache_tensors(kv_cache_config, raw_caches)
        k_cache, v_cache = caches[attn_layer_name]
        (indexer_cache,) = caches[indexer_layer_name]

        self.assertEqual(k_cache.shape, (2, 16, 1, 512))
        self.assertEqual(v_cache.shape, (2, 16, 1, 64))
        self.assertEqual(indexer_cache.shape, (4, 16, 1, 128))

    def test_sparse_c8_indexer_owns_quantized_cache_accounting(self):
        main_spec = AscendMLAAttentionSpec(
            block_size=16,
            num_kv_heads=1,
            head_size=512 + 64,
            dtype=torch.bfloat16,
            cache_sparse_sfa_c8=False,
        )
        indexer_spec = AscendSFAIndexerCacheSpec(
            block_size=16,
            num_kv_heads=1,
            head_size=128,
            dtype=torch.int8,
            scale_dim=1,
            scale_dtype=torch.float16,
            cache_sparse_li_c8=True,
            sfa_dcp_replicated_indexer_size=2,
        )

        self.assertEqual(main_spec.page_size_bytes, 16 * (512 + 64) * 2)
        self.assertEqual(indexer_spec.page_size_bytes, 2 * 16 * (128 + 2))
        self.assertFalse(hasattr(main_spec, "sfa_dcp_replicated_indexer_size"))

    def test_sparse_sfa_and_li_c8_allocate_and_reshape_independently(self):
        runner = self._build_runner()
        runner.use_sparse = True
        runner.block_size = 16
        runner.c8_k_cache_dtype = torch.int8
        runner.c8_k_scale_cache_dtype = torch.float16
        runner._get_attention_kv_cache_dims = lambda _layer_name, _spec: (512, 64)
        runner.sparse_kv_offload_enabled = False

        attn_layer_name = "model.layers.1.self_attn.attn"
        indexer_layer_name = "model.layers.1.self_attn.indexer.k_cache"
        packed_head_dim = get_sfa_qsfa_packed_head_dim(512, 64)

        for enable_sfa_c8, enable_li_c8 in (
            (False, False),
            (True, False),
            (False, True),
            (True, True),
        ):
            with self.subTest(
                enable_sfa_c8=enable_sfa_c8,
                enable_li_c8=enable_li_c8,
            ):
                main_spec = AscendMLAAttentionSpec(
                    block_size=runner.block_size,
                    num_kv_heads=1,
                    head_size=packed_head_dim if enable_sfa_c8 else 512 + 64,
                    dtype=torch.int8 if enable_sfa_c8 else torch.bfloat16,
                    cache_sparse_sfa_c8=enable_sfa_c8,
                )
                indexer_spec = AscendSFAIndexerCacheSpec(
                    block_size=runner.block_size,
                    num_kv_heads=1,
                    head_size=128,
                    dtype=torch.int8 if enable_li_c8 else torch.bfloat16,
                    scale_dim=1 if enable_li_c8 else 0,
                    scale_dtype=torch.float16 if enable_li_c8 else torch.int8,
                    cache_sparse_li_c8=enable_li_c8,
                )
                group_spec = UniformTypeKVCacheSpecs.from_specs(
                    {
                        attn_layer_name: main_spec,
                        indexer_layer_name: indexer_spec,
                    }
                )
                self.assertIsNotNone(group_spec)
                assert group_spec is not None

                kv_cache_config = KVCacheConfig(
                    num_blocks=2,
                    kv_cache_tensors=[
                        KVCacheTensor(
                            size=main_spec.page_size_bytes * 2,
                            shared_by=[attn_layer_name],
                        ),
                        KVCacheTensor(
                            size=indexer_spec.page_size_bytes * 2,
                            shared_by=[indexer_layer_name],
                        ),
                    ],
                    kv_cache_groups=[
                        KVCacheGroupSpec(
                            layer_names=[attn_layer_name, indexer_layer_name],
                            kv_cache_spec=group_spec,
                        )
                    ],
                )
                backend = MagicMock()
                backend.get_kv_cache_shape.side_effect = lambda num_blocks, block_size, num_kv_heads, head_size: (
                    num_blocks,
                    block_size,
                    num_kv_heads,
                    head_size,
                )
                runner._kv_cache_spec_attn_group_iterator = MagicMock(
                    return_value=[
                        SimpleNamespace(
                            kv_cache_spec=main_spec,
                            backend=backend,
                            layer_names=[attn_layer_name],
                        ),
                        SimpleNamespace(
                            kv_cache_spec=indexer_spec,
                            backend=backend,
                            layer_names=[indexer_layer_name],
                        ),
                    ]
                )

                raw_caches = runner._allocate_kv_cache_tensors(kv_cache_config)
                caches = runner._reshape_kv_cache_tensors(kv_cache_config, raw_caches)

                main_cache = caches[attn_layer_name]
                self.assertEqual(len(main_cache), 1 if enable_sfa_c8 else 2)
                if enable_sfa_c8:
                    self.assertEqual(main_cache[0].shape, (2, 16, 1, packed_head_dim))
                    self.assertEqual(main_cache[0].dtype, torch.int8)
                else:
                    self.assertEqual(main_cache[0].shape, (2, 16, 1, 512))
                    self.assertEqual(main_cache[1].shape, (2, 16, 1, 64))
                    self.assertEqual(main_cache[0].dtype, torch.bfloat16)
                    self.assertEqual(main_cache[1].dtype, torch.bfloat16)

                indexer_cache = caches[indexer_layer_name]
                self.assertEqual(len(indexer_cache), 2 if enable_li_c8 else 1)
                self.assertEqual(indexer_cache[0].shape, (2, 16, 1, 128))
                self.assertEqual(
                    indexer_cache[0].dtype,
                    torch.int8 if enable_li_c8 else torch.bfloat16,
                )
                if enable_li_c8:
                    self.assertEqual(indexer_cache[1].shape, (2, 16, 1, 1))
                    self.assertEqual(indexer_cache[1].dtype, torch.float16)

    @patch(
        "vllm_ascend.worker.model_runner_v1.get_current_hardware_profile",
        return_value=get_hardware_profile(AscendDeviceType.A5),
    )
    @patch("vllm_ascend.worker.model_runner_v1.has_ec_transfer", return_value=False)
    @patch("vllm_ascend.worker.model_runner_v1.get_layers_from_vllm_config")
    def test_a5_sparse_c8_specs_keep_main_and_indexer_layouts_separate(
        self,
        mock_get_layers,
        _mock_has_ec_transfer,
        _mock_get_device_type,
    ):
        runner = self._build_runner()
        runner.use_sparse = True
        runner.block_size = 16
        runner.kv_cache_dtype = torch.bfloat16
        runner.c8_k_cache_dtype = torch.float8_e4m3fn
        runner.c8_k_scale_cache_dtype = torch.float32
        runner.shared_kv_cache_layers = {}
        runner.ascend_config = MagicMock()
        runner.model_config.hf_text_config = SimpleNamespace(
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            index_head_dim=128,
        )
        runner.vllm_config.cache_config.cache_dtype = "auto"
        runner.sparse_kv_offload_enabled = False

        attn_module = MLAAttention.__new__(MLAAttention)
        torch.nn.Module.__init__(attn_module)
        attn_module.kv_lora_rank = 512
        attn_module.qk_rope_head_dim = 64
        indexer_module = DeepseekV32IndexerCache.__new__(DeepseekV32IndexerCache)
        torch.nn.Module.__init__(indexer_module)
        attn_layer_name = "model.layers.1.self_attn.attn"
        indexer_layer_name = "model.layers.1.self_attn.indexer.k_cache"
        mock_get_layers.return_value = {
            attn_layer_name: attn_module,
            indexer_layer_name: indexer_module,
        }

        packed_head_dim = get_sfa_qsfa_packed_head_dim(512, 64)
        for enable_sfa_c8, enable_li_c8 in (
            (False, False),
            (True, False),
            (False, True),
            (True, True),
        ):
            with self.subTest(
                enable_sfa_c8=enable_sfa_c8,
                enable_li_c8=enable_li_c8,
            ):
                attn_module.impl = SimpleNamespace(
                    has_indexer=True,
                    enable_sparse_sfa_c8=enable_sfa_c8,
                    enable_sparse_li_c8=enable_li_c8,
                )
                runner.ascend_config.is_sparse_li_c8_layer.return_value = enable_li_c8
                runner.ascend_config.is_sparse_li_c8_layer.reset_mock()

                specs = runner.get_kv_cache_spec()
                main_spec = specs[attn_layer_name]
                indexer_spec = specs[indexer_layer_name]

                self.assertEqual(
                    runner.ascend_config.is_sparse_li_c8_layer.call_args_list,
                    [call(indexer_layer_name)],
                )
                self.assertEqual(
                    main_spec.head_size,
                    packed_head_dim if enable_sfa_c8 else 512 + 64,
                )
                self.assertEqual(
                    main_spec.dtype,
                    torch.float8_e4m3fn if enable_sfa_c8 else torch.bfloat16,
                )
                self.assertEqual(main_spec.cache_sparse_sfa_c8, enable_sfa_c8)
                self.assertEqual(
                    indexer_spec.dtype,
                    torch.float8_e4m3fn if enable_li_c8 else torch.bfloat16,
                )
                self.assertEqual(indexer_spec.scale_dim, 1 if enable_li_c8 else 0)
                self.assertEqual(
                    indexer_spec.scale_dtype,
                    torch.float32 if enable_li_c8 else torch.int8,
                )
                self.assertEqual(indexer_spec.cache_sparse_li_c8, enable_li_c8)

    def test_deepseek_v4_indexer_keeps_compressed_mla_layout(self):
        runner = self._build_runner()
        runner.use_compress = True
        layer_name = "model.layers.1.self_attn.indexer.k_cache"
        indexer_spec = AscendMLAAttentionSpec(
            block_size=16 * 4,
            num_kv_heads=1,
            head_size=128,
            dtype=torch.int8,
            model_version="deepseek_v4",
            compress_ratio=4,
            scale_dim=1,
            scale_dtype=torch.float16,
        )
        kv_cache_config = KVCacheConfig(
            num_blocks=2,
            kv_cache_tensors=[
                KVCacheTensor(
                    size=indexer_spec.page_size_bytes * 2,
                    shared_by=[layer_name],
                )
            ],
            kv_cache_groups=[
                KVCacheGroupSpec(
                    layer_names=[layer_name],
                    kv_cache_spec=indexer_spec,
                )
            ],
        )

        raw_caches = runner._allocate_kv_cache_tensors(kv_cache_config)
        self.assertEqual(raw_caches[layer_name].numel(), 2 * 16 * (128 + 2))

        backend = MagicMock()
        backend.get_kv_cache_shape.side_effect = lambda num_blocks, block_size, num_kv_heads, head_size: (
            num_blocks,
            block_size,
            num_kv_heads,
            head_size,
        )
        runner.attn_backend = backend
        runner._kv_cache_spec_attn_group_iterator = lambda: [
            SimpleNamespace(
                kv_cache_spec=indexer_spec,
                backend=backend,
                layer_names=[layer_name],
            )
        ]

        indexer_k_cache, indexer_scale_cache = runner._reshape_kv_cache_tensors(kv_cache_config, raw_caches)[layer_name]
        self.assertEqual(indexer_k_cache.shape, (2, 16, 1, 128))
        self.assertEqual(indexer_k_cache.dtype, torch.int8)
        self.assertEqual(indexer_scale_cache.shape, (2, 16, 1, 1))
        self.assertEqual(indexer_scale_cache.dtype, torch.float16)


class TestNPUModelRunnerEncoderCacheReset(unittest.TestCase):
    @staticmethod
    def _build_runner():
        runner = NPUModelRunner.__new__(NPUModelRunner)
        runner.encoder_cache = {"device": object()}
        runner.tmp_encoder_cache = {}
        runner.cpu_encoder_cache = {}
        runner.cached = {}
        runner._pending_encoder_cache_copies = deque()
        runner.late_interaction_runner = MagicMock()
        runner._sync_device = MagicMock()
        return runner

    def test_reset_clears_score_encoder_cache_state(self):
        runner = self._build_runner()
        runner.tmp_encoder_cache["tmp"] = object()
        runner.cpu_encoder_cache["cpu"] = object()
        runner.cached["tmp"] = {"request"}
        runner._pending_encoder_cache_copies.append((object(), MagicMock()))

        runner.reset_encoder_cache()

        runner._sync_device.assert_called_once_with()
        self.assertFalse(runner.encoder_cache)
        self.assertFalse(runner.tmp_encoder_cache)
        self.assertFalse(runner.cpu_encoder_cache)
        self.assertFalse(runner.cached)
        self.assertFalse(runner._pending_encoder_cache_copies)
        runner.late_interaction_runner.clear.assert_called_once_with()


class TestNPUModelRunnerScoreEncoderCache(unittest.TestCase):
    @staticmethod
    def _build_runner(use_score_encoder_cache=True):
        runner = NPUModelRunner.__new__(NPUModelRunner)
        runner.encoder_cache = {}
        runner.cpu_encoder_cache = {}
        runner.tmp_encoder_cache = {}
        runner.cached = {}
        runner._pending_encoder_cache_copies = deque()
        runner.use_score_encoder_cache = use_score_encoder_cache
        runner.maybe_save_ec_to_connector = MagicMock()
        return runner

    def test_processes_score_cache_migrations_and_frees(self):
        runner = self._build_runner()
        runner.encoder_cache = {
            "npu-freed": "npu",
            "cpu-freed": "npu",
        }
        runner.cpu_encoder_cache = {
            "npu-freed": "cpu",
            "cpu-freed": "cpu",
            "promote": "promote",
            "temporary": "temporary",
        }
        runner._copy_cpu_encoder_cache_to_device = MagicMock(side_effect=lambda value: f"device-{value}")
        metadata = SimpleNamespace(
            promoting_mm_hashes=["promote"],
            cpu_get_encoder_mm_hashes=["temporary"],
            npu_freed=["npu-freed"],
            cpu_freed=["cpu-freed"],
        )
        scheduler_output = SimpleNamespace(ec_manager_metadata=metadata)

        runner._process_encoder_cache_scheduler_output(scheduler_output)

        self.assertEqual(set(runner.encoder_cache), {"cpu-freed", "promote"})
        self.assertEqual(
            set(runner.cpu_encoder_cache),
            {"npu-freed", "promote", "temporary"},
        )
        self.assertEqual(runner.encoder_cache["promote"], "device-promote")
        self.assertEqual(runner.tmp_encoder_cache["temporary"], "device-temporary")

    def test_score_cache_disabled_delegates_to_upstream(self):
        runner = self._build_runner(use_score_encoder_cache=False)
        scheduler_output = SimpleNamespace()

        with patch.object(
            GPUModelRunner,
            "_process_encoder_cache_scheduler_output",
            autospec=True,
        ) as upstream_process:
            runner._process_encoder_cache_scheduler_output(scheduler_output)

        upstream_process.assert_called_once_with(runner, scheduler_output)

    def test_async_copy_keeps_pinned_source_until_event_completes(self):
        runner = self._build_runner()
        runner.device = "npu"
        cpu_value = MagicMock()
        pinned_source = MagicMock()
        npu_value = MagicMock()
        copy_done = MagicMock()
        cpu_value.is_pinned.return_value = False
        cpu_value.pin_memory.return_value = pinned_source
        fake_npu = SimpleNamespace(
            Event=MagicMock(return_value=copy_done),
            current_stream=MagicMock(),
        )

        with (
            patch.object(torch, "empty_like", return_value=npu_value),
            patch.object(torch, "npu", fake_npu, create=True),
        ):
            runner._copy_cpu_encoder_cache_to_device(cpu_value)

        npu_value.copy_.assert_called_once_with(pinned_source, non_blocking=True)
        self.assertIs(runner._pending_encoder_cache_copies[0][0], pinned_source)
        self.assertIs(runner._pending_encoder_cache_copies[0][1], copy_done)
        copy_done.record.assert_called_once()

        copy_done.query.side_effect = [False, True]
        runner._clear_finished_encoder_cache_copies()
        self.assertEqual(len(runner._pending_encoder_cache_copies), 1)
        runner._clear_finished_encoder_cache_copies()
        self.assertFalse(runner._pending_encoder_cache_copies)

    def test_new_output_is_staged_on_cpu(self):
        runner = self._build_runner()
        output = MagicMock()
        staging = MagicMock()

        with patch.object(torch, "empty_like", return_value=staging):
            runner._cache_encoder_output(
                "image",
                output,
                SimpleNamespace(promoting_mm_hashes=[], npu_freed=[]),
                [],
            )

        self.assertIs(runner.cpu_encoder_cache["image"], staging)
        self.assertIs(runner.tmp_encoder_cache["image"], output)
        self.assertNotIn("image", runner.encoder_cache)
        staging.copy_.assert_called_once_with(
            output.detach.return_value,
            non_blocking=True,
        )

    def test_tmp_cache_is_released_after_last_request_reference(self):
        runner = self._build_runner()
        tmp_output = object()
        runner.tmp_encoder_cache["image"] = tmp_output
        runner.cached["image"] = {"first", "second"}
        req_state = SimpleNamespace(mm_features=[SimpleNamespace(identifier="image")])

        runner._on_request_state_removed("first", req_state)

        self.assertIn("image", runner.tmp_encoder_cache)

        runner._on_request_state_removed("second", req_state)

        self.assertNotIn("image", runner.cached)
        self.assertNotIn("image", runner.tmp_encoder_cache)


class TestNPUModelRunnerOutputTokenIds(unittest.TestCase):
    def _build_runner(self):
        runner = NPUModelRunner.__new__(NPUModelRunner)
        runner.device = torch.device("cpu")
        runner.vllm_config = MagicMock()
        runner.model_config = MagicMock()
        runner.use_compress = False
        return runner

    @patch("vllm_ascend.worker.model_runner_v1.get_ascend_config")
    @patch("vllm_ascend.worker.model_runner_v1.lmhead_tp_enable")
    def test_sample_updates_output_token_ids_before_sampler(self, mock_lmhead_tp_enable, mock_get_ascend_config):
        """Verify output_token_ids are updated before sampler is called"""
        mock_lmhead_tp_enable.return_value = False
        mock_ascend_config = MagicMock()
        mock_ascend_config.enable_reduce_sample = False
        mock_get_ascend_config.return_value = mock_ascend_config

        # Build input batch with historical sampled tokens
        input_batch = MagicMock()
        input_batch.sampling_metadata.output_token_ids = [
            [1, 2, 3, -1],
            [4, 5, -1],
        ]
        input_batch.sampling_metadata.top_k = None
        input_batch.num_reqs = 2
        input_batch.top_k_cpu = None
        input_batch.prev_req_id_to_index = {
            "req0": 0,
            "req1": 1,
        }
        input_batch.sampled_token_ids_cpu = torch.tensor([6, 7])
        input_batch.async_copy_ready_event = MagicMock()
        input_batch.async_copy_ready_event.synchronize = MagicMock()

        # Simulate the real behavior of InputBatch.update_async_output_token_ids
        def mock_update_output_token_ids():
            output_token_ids = input_batch.sampling_metadata.output_token_ids
            sampled_ids = input_batch.sampled_token_ids_cpu.tolist()

            for index, req_id in enumerate(input_batch.prev_req_id_to_index):
                prev_index = input_batch.prev_req_id_to_index[req_id]
                req_output = output_token_ids[index]
                if req_output and req_output[-1] == -1:
                    req_output[-1] = sampled_ids[prev_index]

        input_batch.update_async_output_token_ids.side_effect = mock_update_output_token_ids

        # Build runner and inject dependencies
        runner = self._build_runner()
        runner.input_batch = input_batch
        runner.sampler = MagicMock(return_value=MagicMock())

        # Call sample method
        logits = torch.randn(2, 32000)
        runner._sample(logits=logits, spec_decode_metadata=None)

        # Verify sampler and update_async_output_token_ids were called
        runner.sampler.assert_called_once()
        input_batch.update_async_output_token_ids.assert_called_once()

        # Verify output_token_ids were updated before sampler is called
        call_kwargs = runner.sampler.call_args[1]
        actual_sampling_metadata = call_kwargs["sampling_metadata"]
        actual_output_token_ids = actual_sampling_metadata.output_token_ids
        self.assertEqual(actual_output_token_ids[0], [1, 2, 3, 6])
        self.assertEqual(actual_output_token_ids[1], [4, 5, 7])

    def test_placeholder_spec_tokens_are_sanitized_only_for_forward(self):
        runner = self._build_runner()
        runner.input_ids = SimpleNamespace(
            cpu=torch.tensor([11, -1, 33, -1], dtype=torch.int32),
            gpu=torch.tensor([11, -1, 33, -1], dtype=torch.int32),
        )
        scheduler_output = SimpleNamespace(
            scheduled_spec_decode_tokens={"req0": [-1]},
        )

        runner._sanitize_placeholder_input_ids_for_forward(
            scheduler_output,
            num_forward_tokens=4,
        )

        self.assertEqual(runner.input_ids.gpu.tolist(), [11, 0, 33, 0])
        self.assertEqual(runner.input_ids.cpu.tolist(), [11, -1, 33, -1])

    def test_placeholder_sanitization_is_scoped_to_current_forward(self):
        runner = self._build_runner()
        runner.input_ids = SimpleNamespace(
            cpu=torch.tensor([11, -1, 33, -1], dtype=torch.int32),
            gpu=torch.tensor([11, -1, 33, -1], dtype=torch.int32),
        )
        scheduler_output = SimpleNamespace(
            scheduled_spec_decode_tokens={"req0": [-1]},
        )

        runner._sanitize_placeholder_input_ids_for_forward(
            scheduler_output,
            num_forward_tokens=2,
        )

        self.assertEqual(runner.input_ids.gpu.tolist(), [11, 0, 33, -1])

    def test_engram_snapshots_current_placeholder_mask_before_sanitization(self):
        class _Buffer:
            def __init__(self, shape, dtype):
                self.np = np.empty(shape, dtype=dtype)
                torch_dtype = (
                    torch.bool
                    if np.dtype(dtype) == np.dtype(np.bool_)
                    else torch.int64
                )
                self.gpu = torch.empty(shape, dtype=torch_dtype)

            def copy_to_gpu(self, size):
                self.gpu[:size].copy_(torch.from_numpy(self.np[:size]))

        runner = self._build_runner()
        runner.engram_lookback_depth = 3
        runner.engram_lookback_token_ids = _Buffer((1, 3), np.int64)
        runner.engram_lookback_dead_mask = _Buffer((1, 3), np.bool_)
        runner.engram_current_dead_mask = _Buffer((4,), np.bool_)
        runner.input_ids = SimpleNamespace(
            cpu=torch.tensor([11, -1, 33, -1], dtype=torch.int32),
            gpu=torch.tensor([11, -1, 33, -1], dtype=torch.int32),
        )
        runner.input_batch = SimpleNamespace(
            req_ids=["req0"],
            token_ids_cpu=np.array([[99, 99, 99, 99]], dtype=np.int32),
            num_computed_tokens_cpu=np.array([2], dtype=np.int32),
        )
        runner.requests = {
            "req0": SimpleNamespace(
                prompt_token_ids=[7, 8, 11],
                output_token_ids=[],
                mm_features=[],
            )
        }
        runner.model_config.hf_config = SimpleNamespace(
            image_token_id=4,
            image_pad_token_id=5,
        )
        scheduler_output = SimpleNamespace(
            scheduled_spec_decode_tokens={"req0": [-1]},
        )

        runner._prepare_engram_history(
            num_reqs=1,
            num_tokens=4,
            chunk_starts=np.array([2], dtype=np.int32),
        )
        runner._sanitize_placeholder_input_ids_for_forward(
            scheduler_output,
            num_forward_tokens=4,
        )

        self.assertEqual(
            runner.engram_current_dead_mask.gpu.tolist(),
            [False, True, False, True],
        )
        self.assertEqual(
            runner.engram_lookback_token_ids.gpu.tolist(),
            [[8, 7, -1]],
        )
        self.assertEqual(runner.input_ids.gpu.tolist(), [11, 0, 33, 0])
        self.assertEqual(runner._engram_num_tokens, 4)

    def test_engram_history_uses_private_circle_execution_start(self):
        class _Buffer:
            def __init__(self, shape, dtype):
                self.np = np.empty(shape, dtype=dtype)
                torch_dtype = torch.bool if dtype == np.bool_ else torch.int64
                self.gpu = torch.empty(shape, dtype=torch_dtype)

            def copy_to_gpu(self, size):
                self.gpu[:size].copy_(torch.from_numpy(self.np[:size]))

        runner = self._build_runner()
        runner.engram_lookback_depth = 3
        runner.engram_lookback_token_ids = _Buffer((1, 3), np.int64)
        runner.engram_lookback_dead_mask = _Buffer((1, 3), np.bool_)
        runner.engram_current_dead_mask = _Buffer((6,), np.bool_)
        runner.input_ids = SimpleNamespace(cpu=torch.tensor([7, 8, 9, 10, 11, 12]))
        runner.input_batch = SimpleNamespace(
            req_ids=["req0"],
            num_computed_tokens_cpu=np.array([10], dtype=np.int32),
        )
        runner.requests = {
            "req0": SimpleNamespace(
                prompt_token_ids=list(range(1, 21)),
                output_token_ids=[],
                mm_features=[],
            )
        }
        runner.model_config.hf_config = SimpleNamespace(
            image_token_id=63,
            image_pad_token_id=62,
        )

        runner._prepare_engram_history(
            num_reqs=1,
            num_tokens=6,
            chunk_starts=np.array([6], dtype=np.int32),
        )

        self.assertEqual(
            runner.engram_lookback_token_ids.gpu.tolist(),
            [[6, 5, 4]],
        )
        self.assertEqual(
            runner.engram_lookback_dead_mask.gpu.tolist(),
            [[False, False, False]],
        )

    def test_engram_history_rejects_execution_larger_than_current_mask(self):
        runner = self._build_runner()
        runner.engram_lookback_token_ids = SimpleNamespace()
        runner.engram_lookback_dead_mask = SimpleNamespace()
        runner.engram_current_dead_mask = SimpleNamespace(
            np=np.empty(4, dtype=np.bool_)
        )

        with self.assertRaisesRegex(
            RuntimeError,
            "current-token mask capacity is smaller",
        ):
            runner._prepare_engram_history(
                num_reqs=1,
                num_tokens=5,
                chunk_starts=np.array([0], dtype=np.int32),
            )

    def test_engram_history_rejects_prompt_embeddings_without_token_ids(self):
        class _Buffer:
            def __init__(self, shape, dtype):
                self.np = np.empty(shape, dtype=dtype)
                self.gpu = torch.empty(shape)

            def copy_to_gpu(self, size):
                del size

        runner = self._build_runner()
        runner.engram_lookback_depth = 3
        runner.engram_lookback_token_ids = _Buffer((1, 3), np.int64)
        runner.engram_lookback_dead_mask = _Buffer((1, 3), np.bool_)
        runner.engram_current_dead_mask = _Buffer((1,), np.bool_)
        runner.input_ids = SimpleNamespace(cpu=torch.tensor([11]))
        runner.input_batch = SimpleNamespace(
            req_ids=["req0"],
            num_computed_tokens_cpu=np.array([0], dtype=np.int32),
        )
        runner.requests = {
            "req0": SimpleNamespace(
                prompt_token_ids=None,
                output_token_ids=[],
                mm_features=[],
            )
        }
        runner.model_config.hf_config = SimpleNamespace(
            image_token_id=4,
            image_pad_token_id=5,
        )

        with self.assertRaisesRegex(ValueError, "requires original token IDs"):
            runner._prepare_engram_history(
                num_reqs=1,
                num_tokens=1,
                chunk_starts=np.array([0], dtype=np.int32),
            )

    def test_engram_lookback_uses_accepted_tokens_after_speculative_rejection(self):
        class _Buffer:
            def __init__(self, shape, dtype):
                self.np = np.empty(shape, dtype=dtype)
                self.gpu = torch.empty(
                    shape,
                    dtype=torch.bool if dtype == np.bool_ else torch.int64,
                )

            def copy_to_gpu(self, size):
                self.gpu[:size].copy_(torch.from_numpy(self.np[:size]))

        runner = self._build_runner()
        runner.engram_lookback_depth = 3
        runner.engram_lookback_token_ids = _Buffer((1, 3), np.int64)
        runner.engram_lookback_dead_mask = _Buffer((1, 3), np.bool_)
        runner.engram_current_dead_mask = _Buffer((2,), np.bool_)
        runner.input_ids = SimpleNamespace(
            cpu=torch.tensor([13, 14], dtype=torch.int32),
        )
        runner.input_batch = SimpleNamespace(req_ids=["req0"])
        request = SimpleNamespace(
            prompt_token_ids=[7, 8],
            output_token_ids=[11, 12],
            mm_features=[],
        )
        runner.requests = {"req0": request}
        runner.model_config.hf_config = SimpleNamespace(
            image_token_id=4,
            image_pad_token_id=5,
        )

        runner._prepare_engram_history(
            num_reqs=1,
            num_tokens=2,
            chunk_starts=np.array([4], dtype=np.int32),
        )
        self.assertEqual(
            runner.engram_lookback_token_ids.gpu.tolist(),
            [[12, 11, 8]],
        )

        request.output_token_ids.append(13)  # 14 was proposed but rejected.
        runner.input_ids.cpu = torch.tensor([15, 16], dtype=torch.int32)
        runner._prepare_engram_history(
            num_reqs=1,
            num_tokens=2,
            chunk_starts=np.array([5], dtype=np.int32),
        )

        self.assertEqual(
            runner.engram_lookback_token_ids.gpu.tolist(),
            [[13, 12, 11]],
        )
        self.assertFalse(runner.engram_lookback_dead_mask.gpu.any())

    def test_mtp3_placeholder_metadata_is_preserved_before_sanitizing_forward(self):
        runner = self._build_runner()
        runner.arange_np = np.arange(8, dtype=np.int32)
        runner._arange_scratch = np.empty(8, dtype=np.int32)
        runner.input_ids = SimpleNamespace(
            cpu=torch.tensor([11, -1, -1, -1], dtype=torch.int32),
            gpu=torch.tensor([11, -1, -1, -1], dtype=torch.int32),
        )
        scheduler_output = SimpleNamespace(
            scheduled_spec_decode_tokens={"req0": [-1, -1, -1]},
        )

        spec_decode_metadata = runner._calc_spec_decode_metadata(
            num_draft_tokens=np.array([3], dtype=np.int32),
            cu_num_scheduled_tokens=np.array([4], dtype=np.int32),
        )
        runner._sanitize_placeholder_input_ids_for_forward(
            scheduler_output,
            num_forward_tokens=4,
        )

        self.assertEqual(spec_decode_metadata.draft_token_ids.tolist(), [-1, -1, -1])
        self.assertEqual(runner.input_ids.gpu.tolist(), [11, 0, 0, 0])
        self.assertEqual(runner.input_ids.cpu.tolist(), [11, -1, -1, -1])

    def test_single_request_spec_metadata_reuses_indices_and_snapshots_drafts(self):
        runner = self._build_runner()
        runner.arange_np = np.arange(16, dtype=np.int64)
        runner._arange_scratch = np.empty(16, dtype=np.int32)
        runner.input_ids = SimpleNamespace(gpu=torch.tensor([10, 11, 12, 13, 14, 15], dtype=torch.int32))

        first = runner._calc_spec_decode_metadata(
            np.array([5], dtype=np.int32), np.array([6], dtype=np.int32)
        )
        self.assertEqual(first.draft_token_ids.tolist(), [11, 12, 13, 14, 15])
        self.assertEqual(first.logits_indices.tolist(), list(range(6)))
        self.assertEqual(first.target_logits_indices.tolist(), list(range(5)))
        self.assertEqual(first.bonus_logits_indices.tolist(), [5])
        self.assertEqual(first.logits_indices.dtype, torch.int32)
        self.assertEqual(first.target_logits_indices.dtype, torch.int64)
        self.assertTrue(first.single_request_contiguous_logits)

        runner.input_ids.gpu[1:] = -1
        self.assertEqual(first.draft_token_ids.tolist(), [11, 12, 13, 14, 15])
        second = runner._calc_spec_decode_metadata(
            np.array([5], dtype=np.int32), np.array([6], dtype=np.int32)
        )
        self.assertIs(first.logits_indices, second.logits_indices)
        self.assertEqual(second.draft_token_ids.tolist(), [-1] * 5)

        runner.input_ids.gpu = torch.tensor([10, 11, 12, 13, 14, 15, 16], dtype=torch.int32)
        fallback = runner._calc_spec_decode_metadata(
            np.array([5], dtype=np.int32), np.array([7], dtype=np.int32)
        )
        self.assertEqual(fallback.logits_indices.tolist(), [1, 2, 3, 4, 5, 6])
        self.assertEqual(fallback.draft_token_ids.tolist(), [12, 13, 14, 15, 16])
        self.assertFalse(getattr(fallback, "single_request_contiguous_logits", False))


class TestNPUModelRunnerDebugger(unittest.TestCase):
    def _build_runner(self, debugger=None):
        runner = NPUModelRunner.__new__(NPUModelRunner)
        runner.debugger = debugger or MagicMock()
        runner.model = MagicMock()
        runner.model_config = MagicMock()
        runner.model_config.enforce_eager = False
        runner._debugger_started = True
        runner._debugger_step_dummy_data_before_execute = False
        runner.use_compress = False
        return runner

    def test_finalize_dump_data_stops_stop_capable_debugger(self):
        runner = self._build_runner()

        runner._finalize_dump_data()

        runner.debugger.stop.assert_called_once_with()
        runner.debugger.step.assert_called_once_with()
        self.assertFalse(runner._debugger_started)

    def test_finalize_dump_data_steps_graph_debugger_without_stop(self):
        debugger = MagicMock(spec=["start", "step"])
        runner = self._build_runner(debugger)

        runner._finalize_dump_data()

        debugger.step.assert_called_once_with()
        self.assertTrue(runner._debugger_started)

    def test_start_dump_data_noop_when_already_started(self):
        runner = self._build_runner(MagicMock(spec=["start", "step"]))

        runner._start_dump_data()

        runner.debugger.start.assert_not_called()
        runner.debugger.step.assert_not_called()
        self.assertTrue(runner._debugger_started)

    def test_start_dump_data_forwards_kwargs_to_debugger_start(self):
        debugger = MagicMock(spec=["start", "step"])
        runner = self._build_runner(debugger)
        runner._debugger_started = False

        runner._start_dump_data(scheduled_tokens={"req-0": 42})

        debugger.start.assert_called_once_with(runner.model, scheduled_tokens={"req-0": 42})
        self.assertTrue(runner._debugger_started)

    @patch("vllm_ascend.worker.model_runner_v1.has_kv_transfer_group", return_value=False)
    @patch("vllm_ascend.worker.model_runner_v1.has_ec_transfer", return_value=False)
    @patch("vllm_ascend.worker.model_runner_v1.get_pp_group")
    @patch("vllm_ascend.worker.model_runner_v1.record_function_or_nullcontext")
    def test_execute_model_skips_dump_start_for_dp_dummy_run(
        self, mock_record_function, mock_get_pp_group, _mock_has_ec_transfer, _mock_has_kv_transfer_group
    ):
        from contextlib import nullcontext

        mock_record_function.return_value = nullcontext()
        mock_get_pp_group.return_value = SimpleNamespace(world_size=1, is_first_rank=True, is_last_rank=True)
        runner = self._build_runner(MagicMock(spec=["start", "stop", "step"]))
        runner.vllm_config = MagicMock()
        runner.vllm_config.model_config.enable_return_routed_experts = False
        runner.ascend_config = SimpleNamespace(
            scheduler_config=SimpleNamespace(profiling_chunk_config=SimpleNamespace(enabled=False, need_timing=False))
        )
        runner.execute_model_state = None
        runner.speculative_config = None
        runner.use_async_scheduling = False
        runner.num_spec_tokens = 0
        runner._draft_token_ids = None
        runner.supports_mm_inputs = False
        runner.model_config.is_encoder_decoder = False
        runner.synchronize_input_prep = nullcontext
        runner._update_states = MagicMock(return_value=None)
        runner.parallel_config = SimpleNamespace(distributed_executor_backend="external_launcher", data_parallel_size=2)
        runner._dummy_run = MagicMock()
        runner._start_dump_data = MagicMock()
        runner.requests = {}
        scheduler_output = SimpleNamespace(total_num_scheduled_tokens=0)

        runner.execute_model(scheduler_output)

        runner._dummy_run.assert_called_once_with(
            1,
            skip_gdn_state_update=True,
        )
        runner._start_dump_data.assert_not_called()

    @patch("vllm_ascend.worker.model_runner_v1.has_kv_transfer_group", return_value=False)
    @patch("vllm_ascend.worker.model_runner_v1.has_ec_transfer", return_value=False)
    @patch("vllm_ascend.worker.model_runner_v1.get_pp_group")
    @patch("vllm_ascend.worker.model_runner_v1.record_function_or_nullcontext")
    def test_execute_model_starts_dump_for_real_batch(
        self, mock_record_function, mock_get_pp_group, _mock_has_ec_transfer, _mock_has_kv_transfer_group
    ):
        from contextlib import nullcontext

        mock_record_function.return_value = nullcontext()
        mock_get_pp_group.return_value = SimpleNamespace(world_size=1, is_first_rank=True, is_last_rank=True)
        runner = self._build_runner(MagicMock(spec=["start", "stop", "step"]))
        runner.vllm_config = MagicMock()
        runner.vllm_config.model_config.enable_return_routed_experts = False
        runner.ascend_config = SimpleNamespace(
            scheduler_config=SimpleNamespace(profiling_chunk_config=SimpleNamespace(enabled=False, need_timing=False))
        )
        runner.execute_model_state = None
        runner.speculative_config = None
        runner.use_async_scheduling = False
        runner.num_spec_tokens = 0
        runner._draft_token_ids = None
        runner.supports_mm_inputs = False
        runner.model_config.is_encoder_decoder = False
        runner.synchronize_input_prep = nullcontext
        runner._update_states = MagicMock(return_value=None)
        runner.parallel_config = SimpleNamespace(
            distributed_executor_backend="external_launcher", data_parallel_size=2, enable_dbo=False
        )
        runner.cache_config = SimpleNamespace(kv_sharing_fast_prefill=False)
        runner.input_batch = SimpleNamespace(num_reqs=1, req_ids=["req0"], prev_req_id_to_index=None)
        runner.requests = {}
        runner._start_dump_data = MagicMock()
        runner._prepare_inputs = MagicMock(side_effect=RuntimeError("sentinel"))
        scheduler_output = SimpleNamespace(total_num_scheduled_tokens=1, num_scheduled_tokens={"req0": 1})

        with self.assertRaisesRegex(RuntimeError, "sentinel"):
            runner.execute_model(scheduler_output)

        runner._start_dump_data.assert_called_once_with(scheduled_tokens={"req0": 1})

    @patch("vllm_ascend.worker.model_runner_v1.has_kv_transfer_group", return_value=False)
    @patch("vllm_ascend.worker.model_runner_v1.has_ec_transfer", return_value=False)
    @patch("vllm_ascend.worker.model_runner_v1.get_pp_group")
    @patch("vllm_ascend.worker.model_runner_v1.record_function_or_nullcontext")
    def test_execute_model_ignores_need_timing_when_profiling_chunk_is_disabled(
        self, mock_record_function, mock_get_pp_group, _mock_has_ec_transfer, _mock_has_kv_transfer_group
    ):
        from contextlib import nullcontext

        mock_record_function.return_value = nullcontext()
        mock_get_pp_group.return_value = SimpleNamespace(world_size=1, is_first_rank=True, is_last_rank=True)
        runner = self._build_runner(MagicMock(spec=["start", "stop", "step"]))
        runner.vllm_config = MagicMock()
        runner.vllm_config.model_config.enable_return_routed_experts = False
        runner.ascend_config = SimpleNamespace(
            scheduler_config=SimpleNamespace(profiling_chunk_config=SimpleNamespace(enabled=False, need_timing=True))
        )
        runner.execute_model_state = None
        runner.speculative_config = None
        runner.use_async_scheduling = False
        runner.num_spec_tokens = 0
        runner._draft_token_ids = None
        runner.supports_mm_inputs = False
        runner.model_config.is_encoder_decoder = False
        runner.synchronize_input_prep = nullcontext
        runner._update_states = MagicMock(return_value=None)
        runner._sync_device = MagicMock()
        runner.parallel_config = SimpleNamespace(
            distributed_executor_backend="external_launcher", data_parallel_size=2, enable_dbo=False
        )
        runner.cache_config = SimpleNamespace(kv_sharing_fast_prefill=False)
        runner.input_batch = SimpleNamespace(num_reqs=1, req_ids=["req0"], prev_req_id_to_index=None)
        runner.requests = {}
        runner._prepare_inputs = MagicMock(side_effect=RuntimeError("sentinel"))
        scheduler_output = SimpleNamespace(total_num_scheduled_tokens=1, num_scheduled_tokens={"req0": 1})

        with self.assertRaisesRegex(RuntimeError, "sentinel"):
            runner.execute_model(scheduler_output)

        runner._sync_device.assert_not_called()
        self.assertFalse(hasattr(runner, "_execution_start_time"))


class TestCorrectOptimisticSeqLensCpu(unittest.TestCase):
    """Regression tests for async spec-decode seq_lens correction.

    The helper must synchronize the device->host copy event *before* reading
    ``valid_sampled_token_count_cpu``. Reading it early consumes stale counts
    and corrupts the CPU seq_lens, which surfaced as an accuracy regression on
    DeepSeek-V4 (its compressed-KV slot mapping is built from these seq_lens).
    """

    def _build_runner(self, optimistic, prev_positions, prev_drafts, counts_cpu):
        runner = NPUModelRunner.__new__(NPUModelRunner)
        runner.optimistic_seq_lens_cpu = optimistic
        runner.prev_positions = SimpleNamespace(np=prev_positions)
        runner.prev_num_draft_tokens = SimpleNamespace(np=prev_drafts)
        runner.valid_sampled_token_count_cpu = counts_cpu
        return runner

    def test_synchronizes_before_host_read(self):
        num_reqs = 3
        # Optimistic (all drafts assumed accepted):
        #   prev_computed=[100,200,50], prev_drafts=[2,3,1], sched=[3,4,2]
        #   optimistic = prev_computed + (prev_drafts + 1) + sched
        optimistic = torch.tensor([106, 208, 54], dtype=torch.int64)
        prev_positions = np.array([0, 1, 2], dtype=np.int64)
        prev_drafts = np.array([2, 3, 1], dtype=np.int32)

        # CPU buffer initially holds STALE counts (== drafts + 1, i.e. "all
        # accepted"). If the helper reads before synchronizing, the correction
        # is a no-op and the assertion below fails.
        counts_cpu = torch.tensor([3, 4, 2], dtype=torch.int32)
        # The true counts that the async copy delivers on synchronize().
        true_counts = np.array([2, 1, 2], dtype=np.int32)

        runner = self._build_runner(optimistic, prev_positions, prev_drafts, counts_cpu)
        event = MagicMock()
        event.synchronize.side_effect = lambda: counts_cpu.copy_(torch.from_numpy(true_counts))
        runner.valid_sampled_token_count_event = event

        runner._correct_optimistic_seq_lens_cpu(num_reqs)

        event.synchronize.assert_called_once()
        # correction = (prev_drafts + 1 - true_counts) = [1, 3, 0]
        # corrected  = optimistic - correction          = [105, 205, 54]
        np.testing.assert_array_equal(optimistic.numpy(), np.array([105, 205, 54]))

    def test_asserts_event_present(self):
        runner = self._build_runner(
            torch.tensor([10], dtype=torch.int64),
            np.array([0], dtype=np.int64),
            np.array([1], dtype=np.int32),
            torch.tensor([1], dtype=torch.int32),
        )
        runner.valid_sampled_token_count_event = None
        with self.assertRaises(AssertionError):
            runner._correct_optimistic_seq_lens_cpu(1)


class TestEngramAsyncHistory(unittest.TestCase):
    class _Buffer:
        def __init__(self, value: torch.Tensor):
            self.cpu = value.clone()
            self.gpu = value.clone()
            self.np = self.cpu.numpy()
            self.copy_calls = 0

        def copy_to_gpu(self, count=None):
            self.copy_calls += 1
            if count is None:
                self.gpu.copy_(self.cpu)
            else:
                self.gpu[:count].copy_(self.cpu[:count])

    def test_decode_reorders_history_and_commits_real_device_tokens(self):
        runner = NPUModelRunner.__new__(NPUModelRunner)
        runner.engram_lookback_depth = 3
        runner.use_async_scheduling = True
        runner.speculative_config = None
        runner.model_config = SimpleNamespace(
            hf_config=SimpleNamespace(image_token_id=4, image_pad_token_id=5)
        )
        runner.engram_lookback_token_ids = self._Buffer(
            torch.full((2, 3), -1, dtype=torch.int64)
        )
        runner.engram_lookback_dead_mask = self._Buffer(
            torch.ones((2, 3), dtype=torch.bool)
        )
        runner.engram_current_dead_mask = self._Buffer(
            torch.ones(2, dtype=torch.bool)
        )
        runner.engram_history_token_ids = self._Buffer(
            torch.tensor([[3, 2, 1], [6, 2, 1]], dtype=torch.int64)
        )
        runner.engram_history_dead_mask = self._Buffer(
            torch.zeros((2, 3), dtype=torch.bool)
        )
        runner._engram_history_end_positions = np.array([3, 3], dtype=np.int64)
        runner._engram_chunk_starts = np.empty(2, dtype=np.int64)
        runner.input_ids = self._Buffer(
            torch.tensor([-1, -1], dtype=torch.int64)
        )
        runner.input_ids.gpu.copy_(torch.tensor([3, 6], dtype=torch.int64))
        runner.query_start_loc = self._Buffer(
            torch.tensor([0, 1, 2], dtype=torch.int32)
        )
        runner.prev_positions = self._Buffer(
            torch.tensor([1, 0], dtype=torch.int32)
        )
        runner.input_batch = SimpleNamespace(
            req_ids=["request-b", "request-a"],
            prev_req_id_to_index={"request-b": 1, "request-a": 0},
            token_ids_cpu=np.array(
                [[6, 2, 1, -1], [1, 2, 3, -1]], dtype=np.int32
            ),
        )
        # A continuous decode must use only device history. Keeping this empty
        # makes accidental CPU history reconstruction fail the test.
        runner.requests = {}

        runner._prepare_engram_history(
            num_reqs=2,
            num_tokens=2,
            chunk_starts=np.array([3, 3], dtype=np.int32),
            prev_positions_gpu=runner.prev_positions.gpu,
        )

        torch.testing.assert_close(
            runner.engram_lookback_token_ids.gpu,
            torch.tensor([[6, 2, 1], [3, 2, 1]], dtype=torch.int64),
        )
        assert runner._engram_history_advance_pending
        assert runner.engram_lookback_token_ids.copy_calls == 0
        assert runner.engram_lookback_dead_mask.copy_calls == 0
        assert runner.prev_positions.copy_calls == 0

        runner._advance_engram_history(2)

        torch.testing.assert_close(
            runner.engram_history_token_ids.gpu,
            torch.tensor([[3, 6, 2], [6, 3, 2]], dtype=torch.int64),
        )
        assert not runner.engram_current_dead_mask.gpu.any()
        assert not runner.engram_history_dead_mask.gpu.any()
        np.testing.assert_array_equal(
            runner._engram_history_end_positions,
            np.array([4, 4], dtype=np.int64),
        )

    def test_new_request_uses_prompt_tail_instead_of_recycled_history(self):
        runner = NPUModelRunner.__new__(NPUModelRunner)
        runner.engram_lookback_depth = 3
        runner.use_async_scheduling = True
        runner.model_config = SimpleNamespace(
            hf_config=SimpleNamespace(image_token_id=4, image_pad_token_id=5)
        )
        runner.engram_lookback_token_ids = self._Buffer(
            torch.full((1, 3), -1, dtype=torch.int64)
        )
        runner.engram_lookback_dead_mask = self._Buffer(
            torch.ones((1, 3), dtype=torch.bool)
        )
        runner.engram_current_dead_mask = self._Buffer(
            torch.ones(1, dtype=torch.bool)
        )
        runner.engram_history_token_ids = self._Buffer(
            torch.tensor([[99, 98, 97]], dtype=torch.int64)
        )
        runner.engram_history_dead_mask = self._Buffer(
            torch.zeros((1, 3), dtype=torch.bool)
        )
        runner._engram_history_end_positions = np.array([99], dtype=np.int64)
        runner._engram_chunk_starts = np.empty(1, dtype=np.int64)
        runner.input_ids = self._Buffer(torch.tensor([-1], dtype=torch.int64))
        runner.input_ids.gpu.fill_(9)
        runner.query_start_loc = self._Buffer(
            torch.tensor([0, 1], dtype=torch.int32)
        )
        runner.prev_positions = self._Buffer(torch.tensor([-1], dtype=torch.int32))
        runner.input_batch = SimpleNamespace(
            req_ids=["new-request"],
            prev_req_id_to_index={"finished-request": 0},
        )
        runner.requests = {
            "new-request": SimpleNamespace(
                prompt_token_ids=[7, 8], output_token_ids=[], mm_features=[]
            )
        }

        runner._prepare_engram_history(
            num_reqs=1,
            num_tokens=1,
            chunk_starts=np.array([2], dtype=np.int32),
            prev_positions_gpu=runner.prev_positions.gpu,
        )

        torch.testing.assert_close(
            runner.engram_lookback_token_ids.gpu,
            torch.tensor([[8, 7, -1]], dtype=torch.int64),
        )
        runner._advance_engram_history(1)
        torch.testing.assert_close(
            runner.engram_history_token_ids.gpu,
            torch.tensor([[9, 8, 7]], dtype=torch.int64),
        )
        np.testing.assert_array_equal(
            runner._engram_history_end_positions,
            np.array([3], dtype=np.int64),
        )

    def test_rewind_rejects_future_device_history_and_masks_unknown_tokens(self):
        runner = NPUModelRunner.__new__(NPUModelRunner)
        runner.engram_lookback_depth = 3
        runner.use_async_scheduling = True
        runner.model_config = SimpleNamespace(
            hf_config=SimpleNamespace(image_token_id=4, image_pad_token_id=5)
        )
        runner.engram_lookback_token_ids = self._Buffer(
            torch.full((1, 3), -1, dtype=torch.int64)
        )
        runner.engram_lookback_dead_mask = self._Buffer(
            torch.ones((1, 3), dtype=torch.bool)
        )
        runner.engram_current_dead_mask = self._Buffer(
            torch.ones(1, dtype=torch.bool)
        )
        runner.engram_history_token_ids = self._Buffer(
            torch.tensor([[30, 20, 10]], dtype=torch.int64)
        )
        runner.engram_history_dead_mask = self._Buffer(
            torch.zeros((1, 3), dtype=torch.bool)
        )
        runner._engram_history_end_positions = np.array([5], dtype=np.int64)
        runner._engram_chunk_starts = np.empty(1, dtype=np.int64)
        runner.input_ids = self._Buffer(torch.tensor([-1], dtype=torch.int64))
        runner.input_ids.gpu.fill_(9)
        runner.query_start_loc = self._Buffer(
            torch.tensor([0, 1], dtype=torch.int32)
        )
        runner.prev_positions = self._Buffer(torch.tensor([0], dtype=torch.int32))
        runner.input_batch = SimpleNamespace(
            req_ids=["rewound-request"],
            prev_req_id_to_index={"rewound-request": 0},
        )
        runner.requests = {
            "rewound-request": SimpleNamespace(
                prompt_token_ids=[7, 8],
                output_token_ids=[-1, -1],
                mm_features=[],
            )
        }

        runner._prepare_engram_history(
            num_reqs=1,
            num_tokens=1,
            chunk_starts=np.array([3], dtype=np.int32),
            prev_positions_gpu=runner.prev_positions.gpu,
        )

        torch.testing.assert_close(
            runner.engram_lookback_token_ids.gpu,
            torch.tensor([[-1, 8, 7]], dtype=torch.int64),
        )
        torch.testing.assert_close(
            runner.engram_lookback_dead_mask.gpu,
            torch.tensor([[True, False, False]]),
        )
        assert runner.prev_positions.copy_calls == 0

        runner._advance_engram_history(1)

        torch.testing.assert_close(
            runner.engram_history_token_ids.gpu,
            torch.tensor([[9, -1, 8]], dtype=torch.int64),
        )
        torch.testing.assert_close(
            runner.engram_history_dead_mask.gpu,
            torch.tensor([[False, True, False]]),
        )
        np.testing.assert_array_equal(
            runner._engram_history_end_positions,
            np.array([4], dtype=np.int64),
        )

    def test_async_spec_reuses_history_at_device_corrected_position(self):
        runner = NPUModelRunner.__new__(NPUModelRunner)
        runner.engram_lookback_depth = 3
        runner.use_async_scheduling = True
        runner.speculative_config = object()
        runner.model_config = SimpleNamespace(
            hf_config=SimpleNamespace(image_token_id=4, image_pad_token_id=5)
        )
        runner.engram_lookback_token_ids = self._Buffer(
            torch.full((1, 3), -1, dtype=torch.int64)
        )
        runner.engram_lookback_dead_mask = self._Buffer(
            torch.ones((1, 3), dtype=torch.bool)
        )
        runner.engram_current_dead_mask = self._Buffer(
            torch.ones(4, dtype=torch.bool)
        )
        runner.engram_history_token_ids = self._Buffer(
            torch.tensor([[30, 20, 10]], dtype=torch.int64)
        )
        runner.engram_history_dead_mask = self._Buffer(
            torch.zeros((1, 3), dtype=torch.bool)
        )
        # The host value is deliberately optimistic. The device position is
        # authoritative after the previous DSpark rejection.
        runner._engram_history_end_positions = np.array([6], dtype=np.int64)
        runner._engram_history_end_positions_gpu = torch.tensor(
            [3], dtype=torch.int64
        )
        runner._engram_chunk_starts = np.empty(1, dtype=np.int64)
        runner.num_computed_tokens = torch.tensor([3], dtype=torch.int32)
        runner.input_ids = self._Buffer(
            torch.tensor([100, 101, 102, -1], dtype=torch.int64)
        )
        runner.prev_positions = self._Buffer(torch.tensor([0], dtype=torch.int32))
        runner.input_batch = SimpleNamespace(
            req_ids=["request-a"],
            prev_req_id_to_index={"request-a": 0},
        )
        runner.requests = {}

        runner._prepare_engram_history(
            num_reqs=1,
            num_tokens=4,
            chunk_starts=np.array([6], dtype=np.int32),
            prev_positions_gpu=runner.prev_positions.gpu,
        )

        torch.testing.assert_close(
            runner.engram_lookback_token_ids.gpu,
            torch.tensor([[30, 20, 10]], dtype=torch.int64),
        )
        assert not runner._engram_history_advance_pending
        assert runner.engram_lookback_token_ids.copy_calls == 0
        assert runner.engram_lookback_dead_mask.copy_calls == 0
        torch.testing.assert_close(
            runner.engram_current_dead_mask.gpu,
            torch.tensor([False, False, False, True]),
        )

    def test_async_spec_commits_only_accepted_query_prefix(self):
        runner = NPUModelRunner.__new__(NPUModelRunner)
        runner.engram_lookback_depth = 3
        runner._engram_num_tokens = 8
        runner.model_config = SimpleNamespace(
            hf_config=SimpleNamespace(image_token_id=40, image_pad_token_id=41)
        )
        runner.engram_lookback_token_ids = self._Buffer(
            torch.tensor([[3, 2, 1], [8, 7, 6]], dtype=torch.int64)
        )
        runner.engram_lookback_dead_mask = self._Buffer(
            torch.zeros((2, 3), dtype=torch.bool)
        )
        runner.engram_current_dead_mask = self._Buffer(
            torch.zeros(8, dtype=torch.bool)
        )
        runner.engram_history_token_ids = self._Buffer(
            torch.full((2, 3), -1, dtype=torch.int64)
        )
        runner.engram_history_dead_mask = self._Buffer(
            torch.ones((2, 3), dtype=torch.bool)
        )
        runner._engram_history_end_positions_gpu = torch.full(
            (2,), -1, dtype=torch.int64
        )
        runner.query_start_loc = self._Buffer(
            torch.tensor([0, 4, 8], dtype=torch.int32)
        )
        runner.input_ids = self._Buffer(
            torch.tensor([4, 5, 6, 7, 9, 10, 11, 12], dtype=torch.int64)
        )
        runner.num_computed_tokens = torch.tensor([3, 8], dtype=torch.int32)

        runner._advance_engram_history_with_counts(
            2,
            torch.tensor([1, 3], dtype=torch.int64),
        )

        torch.testing.assert_close(
            runner.engram_history_token_ids.gpu,
            torch.tensor([[4, 3, 2], [11, 10, 9]], dtype=torch.int64),
        )
        torch.testing.assert_close(
            runner.engram_history_dead_mask.gpu,
            torch.zeros((2, 3), dtype=torch.bool),
        )
        torch.testing.assert_close(
            runner._engram_history_end_positions_gpu,
            torch.tensor([4, 11], dtype=torch.int64),
        )

    def test_async_spec_prefill_row_commits_full_query(self):
        runner = NPUModelRunner.__new__(NPUModelRunner)
        runner._engram_num_reqs = 2
        runner.input_batch = SimpleNamespace(
            req_ids=["decode", "prefill"],
            vocab_size=128,
        )
        runner.query_start_loc = self._Buffer(
            torch.tensor([0, 4, 7], dtype=torch.int32)
        )
        runner.num_decode_draft_tokens = self._Buffer(
            torch.tensor([3, -1], dtype=torch.int32)
        )
        runner._advance_engram_history_with_counts = MagicMock()
        runner._engram_history_commit_event = MagicMock()
        runner._engram_history_commit_pending = False

        runner._commit_engram_speculative_history(
            torch.tensor(
                [[50, -1, -1, -1], [60, -1, -1, -1]],
                dtype=torch.int64,
            ),
            SimpleNamespace(scheduled_spec_decode_tokens={}),
        )

        args = runner._advance_engram_history_with_counts.call_args.args
        self.assertEqual(args[0], 2)
        torch.testing.assert_close(args[1], torch.tensor([1, 3]))
        runner._engram_history_commit_event.record.assert_called_once()
        assert runner._engram_history_commit_pending

    def test_async_spec_state_update_does_not_enter_mamba_path(self):
        runner = NPUModelRunner.__new__(NPUModelRunner)
        runner.use_async_scheduling = True
        runner.engram_enabled = True
        runner.speculative_config = object()
        runner.model_config = SimpleNamespace(is_hybrid=True)
        runner.kv_cache_config = SimpleNamespace(has_mamba_layers=False)
        runner._commit_engram_speculative_history = MagicMock()

        output_token_ids = torch.tensor([[10, -1]], dtype=torch.int64)
        scheduler_output = SimpleNamespace()
        runner._update_states_after_model_execute(
            output_token_ids,
            scheduler_output,
        )

        runner._commit_engram_speculative_history.assert_called_once_with(
            output_token_ids,
            scheduler_output,
        )


if __name__ == "__main__":
    unittest.main()
