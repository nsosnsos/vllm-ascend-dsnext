import importlib
import os
from unittest.mock import Mock, patch

import torch

from tests.ut.base import TestBase
from vllm_ascend.sample import autofuse_sampling
from vllm_ascend.sample.autofuse_sampling import (
    draft_vocab_remap,
    dspark_win_indices,
    dspark_win_metadata,
    gather_spec_decode_logits,
    gather_target_inputs,
    gather_target_inputs_aux,
    markov_greedy_step,
    prepare_next_tokens,
    private_circle_slots_2d,
    private_circle_slots_flat,
    sample_from_candidates,
    softmax_div_argmax,
    temperature_scale,
    top_k_top_p_mask,
    top_k_top_p_mask_reduce,
    tp_greedy_sample,
)


class _SingleRankTpGroup:
    """Minimal TP group stand-in for a world of size 1."""

    rank_in_group = 0

    def all_gather(self, input_: torch.Tensor, dim: int = -1) -> torch.Tensor:
        return input_


class _TwoRankTpGroup:
    """Minimal TP group stand-in simulating a world of size 2.

    The tensors collected from the other rank are provided up-front, mimicking
    the result of an all-gather across both ranks.
    """

    def __init__(self, rank: int, other_max_logits: torch.Tensor, other_global_idx: torch.Tensor) -> None:
        self.rank_in_group = rank
        self._other_max_logits = other_max_logits
        self._other_global_idx = other_global_idx

    def all_gather(self, input_: torch.Tensor, dim: int = -1) -> torch.Tensor:
        other = self._other_max_logits if input_.dtype.is_floating_point else self._other_global_idx
        if self.rank_in_group == 0:
            return torch.cat([input_, other], dim=dim)
        return torch.cat([other, input_], dim=dim)


class TestAutofuseSampling(TestBase):
    def setUp(self):
        super().setUp()
        autofuse_sampling._dispatcher.reset()

    def _env(self, enabled: bool):
        return patch.object(
            autofuse_sampling.envs,
            "VLLM_ASCEND_ENABLE_AUTOFUSE_SAMPLING",
            enabled,
        )

    def _patch_single_rank_tp(self):
        return patch.object(autofuse_sampling, "get_tp_group", return_value=_SingleRankTpGroup())

    def test_tp_greedy_sample_single_rank(self):
        logits = torch.tensor([[0.1, 0.9, 0.5], [2.0, -1.0, 0.3]])
        with (
            self._patch_single_rank_tp(),
            self._env(False),
        ):
            result = tp_greedy_sample(logits)
        assert torch.equal(result, logits.argmax(dim=-1))

    def test_tp_greedy_sample_two_ranks_matches_global_argmax(self):
        torch.manual_seed(0)
        full_logits = torch.randn(4, 16)
        vocab_local = full_logits.shape[-1] // 2
        rank0, rank1 = full_logits[:, :vocab_local], full_logits[:, vocab_local:]

        local_max_r0, local_idx_r0 = rank0.max(dim=-1)
        local_max_r1, local_idx_r1 = rank1.max(dim=-1)
        expected = full_logits.argmax(dim=-1)

        group_r0 = _TwoRankTpGroup(
            rank=0,
            other_max_logits=local_max_r1.unsqueeze(-1),
            other_global_idx=(local_idx_r1 + vocab_local).unsqueeze(-1),
        )
        group_r1 = _TwoRankTpGroup(
            rank=1,
            other_max_logits=local_max_r0.unsqueeze(-1),
            other_global_idx=local_idx_r0.unsqueeze(-1),
        )
        for group, shard in ((group_r0, rank0), (group_r1, rank1)):
            with (
                patch.object(autofuse_sampling, "get_tp_group", return_value=group),
                self._env(False),
            ):
                result = tp_greedy_sample(shard)
            assert torch.equal(result, expected)

    def test_draft_vocab_remap(self):
        next_token = torch.tensor([[3], [0]])
        draft_id_to_target_id = torch.tensor([100, 101, 102, 103, 104])
        with self._env(False):
            result = draft_vocab_remap(next_token, draft_id_to_target_id)
        assert torch.equal(result, torch.tensor([[106], [100]]))

    def test_gather_spec_decode_logits(self):
        torch.manual_seed(1)
        logits = torch.randn(6, 8, dtype=torch.float16)
        bonus_indices = torch.tensor([0, 2, 5])
        target_indices = torch.tensor([0, 1, 3, 4, 5])

        with self._env(False):
            bonus, target = gather_spec_decode_logits(logits, bonus_indices, target_indices)

        assert torch.equal(bonus, logits[bonus_indices])
        assert bonus.dtype == torch.float16
        assert torch.equal(target, logits[target_indices].to(torch.float32))

    def test_gather_spec_decode_logits_output_has_separate_storage(self):
        logits = torch.randn(4, 4)
        indices = torch.tensor([1, 3])
        with self._env(False):
            _, target = gather_spec_decode_logits(logits, indices, indices)
        target.mul_(0.0)
        assert not torch.equal(logits[indices], torch.zeros_like(logits[indices]))

    def test_markov_greedy_step(self):
        torch.manual_seed(2)
        logits = torch.randn(3, 2, 5)
        logits_before = logits.clone()
        # token ids include a placeholder (-1) to exercise the V4.1 clamp path.
        draft_token_ids = torch.tensor([[1, -1], [3, 0], [2, 1]])
        bias_table = torch.randn(4, 5)

        def markov_embed(token_ids):
            # Mirrors the V4.1 placeholder clamp before the embedding lookup.
            return torch.where(token_ids < 0, 0, token_ids)

        def markov_bias(markov_embed_out):
            return bias_table[markov_embed_out]

        with self._env(False):
            for idx in range(logits.shape[1]):
                result = markov_greedy_step(logits, idx, draft_token_ids, markov_embed, markov_bias)
                clamped = torch.where(draft_token_ids[:, idx] < 0, 0, draft_token_ids[:, idx])
                expected = (logits[:, idx] + bias_table[clamped]).argmax(dim=-1)
                assert torch.equal(result, expected)
        # The fused step must not mutate its inputs in place.
        assert torch.equal(logits, logits_before)

    def test_softmax_div_argmax(self):
        torch.manual_seed(3)
        logits = torch.randn(4, 6)
        q = torch.rand(4, 6) + 0.5
        with self._env(False):
            result = softmax_div_argmax(logits, q)
        expected = (logits.softmax(dim=-1, dtype=torch.float32) / q).argmax(dim=-1).view(-1)
        assert torch.equal(result, expected)
        assert result.shape == (4,)

    def test_temperature_scale(self):
        torch.manual_seed(5)
        logits = torch.randn(3, 7, dtype=torch.float16)
        temperature = torch.tensor([0.5, 1.0, 2.0], dtype=torch.float32)
        logits_before = logits.clone()
        with self._env(False):
            result = temperature_scale(logits, temperature)
        assert torch.equal(result, logits / temperature.unsqueeze(-1))
        assert torch.equal(logits, logits_before)

    def test_top_k_top_p_mask(self):
        torch.manual_seed(6)
        logits = torch.randn(4, 8, dtype=torch.float32)
        k = torch.tensor([3, 8, 5, 2])
        p = torch.tensor([0.9, 1.0, 0.7, 0.5])

        # Reference: the historical in-place implementation.
        probs = logits.softmax(dim=-1)
        probs_sort, _ = probs.sort(dim=-1, descending=False)
        expected = logits.clone()
        top_k_count = (probs_sort.size(1) - k.to(torch.long)).unsqueeze(dim=1)
        top_k_cutoff = probs_sort.gather(-1, top_k_count)
        no_top_k_mask = (k == logits.shape[1]).unsqueeze(dim=1)
        top_k_cutoff.masked_fill_(no_top_k_mask, -float("inf"))
        expected.masked_fill_(probs < top_k_cutoff, -float("inf"))
        cumprob = torch.cumsum(probs_sort, dim=-1)
        top_p_mask = cumprob <= 1 - p.unsqueeze(dim=1)
        top_p_mask[:, -1] = False
        top_p_count = top_p_mask.sum(dim=-1).unsqueeze(1)
        top_p_cutoff = probs_sort.gather(-1, top_p_count)
        expected.masked_fill_(probs < top_p_cutoff, -float("inf"))

        with self._env(False):
            result = top_k_top_p_mask(logits, k, p)
        assert torch.equal(result, expected)
        # Note: the eager fallback intentionally keeps the historical
        # in-place masked_fill_ on the input; callers consume the return value.

    def test_top_k_top_p_mask_reduce(self):
        torch.manual_seed(7)
        # Production invariant: gathered width = k_for_topk * tp >= kk,
        # so keep vocab_local within the candidate width.
        vocab_local = 3
        gathered_vals = torch.randn(3, 6)
        k = torch.tensor([2, vocab_local, 1])
        p = torch.tensor([0.9, 1.0, 0.8])

        # Reference: the historical in-place implementation.
        expected = gathered_vals.clone()
        probs = gathered_vals.softmax(dim=-1)
        probs_sort, _ = probs.sort(dim=-1, descending=False)
        kk = k.to(torch.long).clamp(min=1, max=vocab_local)
        top_k_count = (probs_sort.size(1) - kk).unsqueeze(1)
        top_k_cutoff = probs_sort.gather(-1, top_k_count)
        no_top_k_mask = (kk == vocab_local).unsqueeze(1)
        top_k_cutoff.masked_fill_(no_top_k_mask, -float("inf"))
        expected.masked_fill_(probs < top_k_cutoff, -float("inf"))
        cumprob = torch.cumsum(probs_sort, dim=-1)
        top_p_mask = cumprob <= (1 - p.unsqueeze(1))
        top_p_mask[:, -1] = False
        top_p_count = top_p_mask.sum(dim=-1, keepdim=True)
        top_p_cutoff = probs_sort.gather(-1, top_p_count)
        expected.masked_fill_(probs < top_p_cutoff, -float("inf"))

        with self._env(False):
            result = top_k_top_p_mask_reduce(gathered_vals, k, p, vocab_local)
        assert torch.equal(result, expected)

    def test_sample_from_candidates(self):
        torch.manual_seed(8)
        cand_logits = torch.randn(4, 6)
        cand_idx = torch.stack([torch.randperm(6) for _ in range(4)])
        q = torch.rand(4, 6) + 0.5
        with self._env(False):
            result = sample_from_candidates(cand_logits, cand_idx, q)
        pos = (cand_logits.softmax(dim=-1, dtype=torch.float32) / q).argmax(dim=-1)
        expected = cand_idx.gather(dim=1, index=pos.unsqueeze(1)).squeeze(1)
        assert torch.equal(result, expected)
        assert result.shape == (4,)

    def test_gather_target_inputs(self):
        torch.manual_seed(9)
        input_ids = torch.arange(20)
        positions = torch.arange(100, 120)
        hidden = torch.randn(20, 7)
        # int32 indices as produced by the triton prepare path
        indices = torch.tensor([3, 0, 19, 7], dtype=torch.int32)
        with self._env(False):
            ids, pos, hidden_gathered = gather_target_inputs(input_ids, positions, hidden, indices)
        assert torch.equal(ids, input_ids[indices])
        assert torch.equal(pos, positions[indices])
        assert torch.equal(hidden_gathered, hidden[indices])

    def test_gather_target_inputs_mrope_positions_none(self):
        input_ids = torch.arange(8)
        hidden = torch.randn(8, 3)
        indices = torch.tensor([5, 2], dtype=torch.int32)
        with self._env(False):
            ids, pos, hidden_gathered = gather_target_inputs(input_ids, None, hidden, indices)
        assert torch.equal(ids, input_ids[indices])
        assert pos is None
        assert torch.equal(hidden_gathered, hidden[indices])

    def test_gather_target_inputs_aux(self):
        torch.manual_seed(10)
        input_ids = torch.arange(16)
        positions = torch.arange(200, 216)
        aux = [torch.randn(16, 5), torch.randn(16, 3), torch.randn(16, 2)]
        indices = torch.tensor([15, 1], dtype=torch.int32)
        with self._env(False):
            ids, pos, hidden = gather_target_inputs_aux(input_ids, positions, aux, indices)
        assert torch.equal(ids, input_ids[indices])
        assert torch.equal(pos, positions[indices])
        expected = torch.cat([h[indices] for h in aux], dim=-1)
        assert torch.equal(hidden, expected)
        assert hidden.shape == (2, 10)

    def test_private_circle_slots_2d_fast_path(self):
        slot_mapping = torch.tensor([10, 33, 7, 100, -2, 40], dtype=torch.int64)
        prefill_slots = torch.tensor([[1, 2], [3, 4]], dtype=torch.int32)
        decode_rows = torch.tensor([], dtype=torch.long)
        prefill_rows = torch.tensor([], dtype=torch.long)
        block_size = 8
        with self._env(False):
            slots = private_circle_slots_2d(
                slot_mapping,
                prefill_slots,
                decode_rows,
                prefill_rows,
                has_decode_rows=False,
                has_prefill_rows=False,
                num_decode_tokens=4,
                num_prefill_tokens=2,
                num_input_tokens=6,
                batch_decode_first=True,
                block_size=block_size,
            )
        assert slots.dtype == torch.int32
        assert slots[:4, 0].tolist() == [1, 4, 0, 12]
        assert slots[:4, 1].tolist() == [2, 1, 7, 4]
        assert slots[4:].tolist() == [[1, 2], [3, 4]]

    def test_private_circle_slots_2d_interleaved(self):
        # Batch rows: [prefill, decode, decode, prefill]; interleaved path
        # scatters ring slots by explicit decode rows and prefill slots by
        # prefill token rows.
        slot_mapping = torch.tensor([10, 33, 7, 100], dtype=torch.int64)
        prefill_slots = torch.tensor([[5, 6], [7, 0]], dtype=torch.int32)
        decode_rows = torch.tensor([1, 2], dtype=torch.long)
        prefill_rows = torch.tensor([0, 3], dtype=torch.long)
        block_size = 8
        with self._env(False):
            slots = private_circle_slots_2d(
                slot_mapping,
                prefill_slots,
                decode_rows,
                prefill_rows,
                has_decode_rows=True,
                has_prefill_rows=True,
                num_decode_tokens=2,
                num_prefill_tokens=2,
                num_input_tokens=4,
                batch_decode_first=False,
                block_size=block_size,
            )
        assert slots[0].tolist() == [5, 6]
        assert slots[1, 0].item() == 4 and slots[1, 1].item() == 1  # 33 -> (4, 1)
        assert slots[2, 0].item() == 0 and slots[2, 1].item() == 7  # 7 -> (0, 7)
        assert slots[3].tolist() == [7, 0]

    def test_private_circle_slots_flat(self):
        slot_mapping = torch.tensor([10, -3, 7], dtype=torch.int64)
        prefill_slots_flat = torch.tensor([42, 43], dtype=torch.int32)
        decode_rows = torch.tensor([1], dtype=torch.long)
        prefill_rows = torch.tensor([0, 2], dtype=torch.long)
        with self._env(False):
            slots = private_circle_slots_flat(
                slot_mapping,
                prefill_slots_flat,
                decode_rows,
                prefill_rows,
                has_decode_rows=True,
                has_prefill_rows=True,
                num_decode_tokens=1,
                num_prefill_tokens=2,
                num_input_tokens=3,
                batch_decode_first=False,
            )
        assert slots.dtype == torch.int32
        assert slots.tolist() == [42, -1, 43]

    def test_dspark_win_indices(self):
        # Geometry: window_size=4, max_query_len=4, query_len=3, 2 blocks.
        positions = torch.tensor([10, 11, 12, 20, 21, 22], dtype=torch.int64)
        offsets = torch.arange(-4, 0, dtype=torch.int32)
        slots = torch.arange(8, dtype=torch.int64)

        # No draft-write-start mask: only the pad entry is negative.
        with self._env(False):
            compacted = dspark_win_indices(
                positions,
                offsets,
                slots,
                None,
                num_tokens=6,
                num_blocks=2,
                query_len=3,
                max_query_len=4,
            )
        # prefix = start-4..start-1, then own queries, then the pad -1;
        # the single -1 is stable-compacted to the tail.
        assert compacted.tolist() == [
            [6, 7, 8, 9, 10, 11, 12, -1],
            [16, 17, 18, 19, 20, 21, 22, -1],
        ]

        # With the draft-write-start mask: block 0 masks entries below 8.
        starts = torch.tensor([8], dtype=torch.int64)
        with self._env(False):
            compacted = dspark_win_indices(
                positions,
                offsets,
                slots,
                starts,
                num_tokens=6,
                num_blocks=2,
                query_len=3,
                max_query_len=4,
            )
        # Block 0: 6,7 masked -> -1; leading valid prefix keeps place order,
        # negatives land after all non-negatives (stable compaction).
        assert compacted[0].tolist() == [8, 9, 10, 11, 12, -1, -1, -1]
        assert compacted[1].tolist() == [16, 17, 18, 19, 20, 21, 22, -1]

    def test_dspark_win_metadata(self):
        window_size = 4
        positions = torch.tensor([0, 3, 9, 5, 12], dtype=torch.int64)
        num_tokens, num_actual_tokens = 5, 3
        cmp_ratios = [2, 3]
        with self._env(False):
            win_indices, win_topk, cmp_lens = dspark_win_metadata(
                positions, num_tokens, num_actual_tokens, window_size, cmp_ratios, index_topk=0
            )
        # Reference: the historical eager computation.
        pos_i32 = positions[:num_tokens].to(torch.int32)
        pad_rows = torch.arange(num_tokens) >= num_actual_tokens
        pos_i32 = pos_i32.masked_fill(pad_rows, -1)
        cols = torch.arange(window_size, dtype=torch.int32)
        valid_len = torch.clamp(pos_i32 + 1, max=window_size)
        window_start = pos_i32 - valid_len + 1
        win_ids = window_start.unsqueeze(1) + cols.unsqueeze(0)
        valid_mask = cols.unsqueeze(0) < valid_len.unsqueeze(1)
        expected_win = torch.where(valid_mask, win_ids, torch.full_like(win_ids, -1)).unsqueeze(1)
        assert torch.equal(win_indices, expected_win)
        assert torch.equal(win_topk, valid_len.unsqueeze(1).to(torch.int32))
        for r, values in zip(cmp_ratios, cmp_lens):
            assert torch.equal(values, ((pos_i32 + 1) // r).unsqueeze(1).to(torch.int32))

    def test_prepare_next_tokens_no_discards(self):
        # Rows: two valid + rejected tail, all valid, no valid tokens at all.
        sampled = torch.tensor([[5, 6, -1], [7, 8, 9], [-1, -1, -1]])
        discard_indices = torch.tensor([0, 1, 2])
        backup = torch.tensor([100, 101, 102, 103], dtype=torch.int32)
        with self._env(False):
            next_tokens, count = prepare_next_tokens(sampled, discard_indices, 0, vocab_size=10, backup_tokens=backup)
        assert count.tolist() == [2, 3, 0]
        # Last valid token per row; row without valid tokens uses its backup.
        assert next_tokens.tolist() == [6, 9, 102]
        # The input must not be mutated (the chain clones internally).
        assert sampled[0].tolist() == [5, 6, -1]

    def test_prepare_next_tokens_with_discards_and_oov(self):
        # Discarding row 1 masks all its tokens; row 2 carries an
        # out-of-vocabulary token that the validity mask must reject.
        sampled = torch.tensor([[5, 6, -1], [7, 8, 9], [11, -1, -1]])
        discard_indices = torch.tensor([1, 0])
        backup = torch.tensor([100, 101, 102], dtype=torch.int32)
        with self._env(False):
            next_tokens, count = prepare_next_tokens(sampled, discard_indices, 1, vocab_size=10, backup_tokens=backup)
        assert count.tolist() == [2, 0, 0]
        # Row 1 was discarded -> no valid token -> backup; row 2's only
        # candidate is out-of-vocab -> backup as well.
        assert next_tokens.tolist() == [6, 101, 102]

    def test_compiled_path_used_when_enabled(self):
        logits = torch.randn(3, 5)
        with (
            self._patch_single_rank_tp(),
            self._env(True),
            patch.object(
                autofuse_sampling,
                "_greedy_local_max_compiled",
                wraps=autofuse_sampling._greedy_local_max_impl,
            ) as mock_local_max,
            patch.object(
                autofuse_sampling,
                "_greedy_global_argmax_compiled",
                wraps=autofuse_sampling._greedy_global_argmax_impl,
            ) as mock_global_argmax,
        ):
            tp_greedy_sample(logits)
        mock_local_max.assert_called_once()
        mock_global_argmax.assert_called_once()
        assert {"greedy_local_max", "greedy_global_argmax"} <= autofuse_sampling._dispatcher._active_logged_ops

    def test_dispatcher_falls_back_to_eager_on_compile_failure(self):
        logits = torch.randn(3, 5)

        def _boom(*args, **kwargs):
            raise RuntimeError("simulated inductor failure")

        with (
            self._patch_single_rank_tp(),
            self._env(True),
            patch.object(autofuse_sampling, "_greedy_local_max_compiled", _boom),
        ):
            result = tp_greedy_sample(logits)

        assert torch.equal(result, logits.argmax(dim=-1))
        assert "greedy_local_max" in autofuse_sampling._dispatcher._broken_ops

        # A later call bypasses the broken compiled path, and other ops keep theirs.
        boom_spy = Mock(side_effect=RuntimeError("simulated inductor failure"))
        with (
            self._patch_single_rank_tp(),
            self._env(True),
            patch.object(autofuse_sampling, "_greedy_local_max_compiled", boom_spy),
            patch.object(
                autofuse_sampling,
                "_greedy_global_argmax_compiled",
                wraps=autofuse_sampling._greedy_global_argmax_impl,
            ) as mock_global_argmax,
        ):
            tp_greedy_sample(logits)
        boom_spy.assert_not_called()
        mock_global_argmax.assert_called_once()

    def test_dispatcher_disabled_by_default(self):
        assert not autofuse_sampling.envs.VLLM_ASCEND_ENABLE_AUTOFUSE_SAMPLING

    def test_pins_inductor_npu_backend_when_enabled(self):
        os.environ.pop("TORCHINDUCTOR_NPU_BACKEND", None)
        try:
            with patch.object(autofuse_sampling.envs, "VLLM_ASCEND_ENABLE_AUTOFUSE_SAMPLING", True):
                importlib.reload(autofuse_sampling)
                assert os.environ.get("TORCHINDUCTOR_NPU_BACKEND") == "ascendc"

            os.environ.pop("TORCHINDUCTOR_NPU_BACKEND", None)
            with patch.object(autofuse_sampling.envs, "VLLM_ASCEND_ENABLE_AUTOFUSE_SAMPLING", False):
                importlib.reload(autofuse_sampling)
                assert "TORCHINDUCTOR_NPU_BACKEND" not in os.environ
        finally:
            os.environ.pop("TORCHINDUCTOR_NPU_BACKEND", None)
            importlib.reload(autofuse_sampling)
