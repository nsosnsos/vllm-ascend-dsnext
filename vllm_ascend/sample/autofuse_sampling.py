# SPDX-License-Identifier: Apache-2.0
"""AutoFuse-friendly compiled sampling micro-ops for speculative decoding.

Between the target (main) model and the draft (small) model, several sampling
steps run as chains of small eager kernels every decode step:

- greedy verify: ``argmax + gather + add`` before the TP all-gather and
  ``argmax + gather + squeeze`` after it,
- spec-decode logits slicing: ``gather + cast`` for the bonus/target rows,
- draft vocab remap: ``index_select + add``,
- DSpark MarkovHead greedy step: ``add + argmax`` per draft step,
- random sampling: ``div + argmax`` (Gumbel-max style).

This module wraps each chain with
``torch.compile(backend="inductor", dynamic=True, options={"npu_backend": "ascendc"})``
so the NPU inductor AscendC backend (AutoFuse codegen) can fuse the kernels
via ``autofuse_enable_pass=reduce,concat,slice,transpose,gather,split`` with
``--enable-autofuse=true``. TP collectives (all_gather) stay outside the
compiled regions because they are hard fusion boundaries.

The module keeps one dispatcher instance (module-level singleton); a compiled
op that fails (e.g. the AscendC codegen cannot lower its fallback ops) degrades
individually to the eager implementation instead of crashing serving;
``reset()`` restores it for tests.
"""

import os
import traceback
from collections.abc import Callable

import torch
import torch.nn.functional as F
from vllm.distributed.parallel_state import get_tp_group
from vllm.logger import logger

from vllm_ascend import envs

# Pin torch_npu's inductor NPU backend to ascendc before any compile happens.
# The per-compile "npu_backend" option alone switches the backend lazily;
# a mid-process switch makes torch_npu re-run _load_backend(), which
# re-registers its shared decompositions and the compile fails with
# BackendCompilerFailed("duplicated registrations for aten.expm1.default").
# Loading ascendc as the first (and only) backend avoids the switch entirely.
if envs.VLLM_ASCEND_ENABLE_AUTOFUSE_SAMPLING:
    os.environ.setdefault("TORCHINDUCTOR_NPU_BACKEND", "ascendc")


def _greedy_local_max_impl(logits: torch.Tensor, rank: int, vocab_local: int) -> tuple[torch.Tensor, torch.Tensor]:
    # aten.max(dim) is a multi-output (values, indices) reduction the AscendC
    # codegen cannot lower; argmax + gather are single-output ops it handles,
    # so produce the pair with those instead (mathematically identical).
    local_max_indices = logits.argmax(dim=-1)
    local_max_logits = logits.gather(-1, local_max_indices.unsqueeze(-1)).squeeze(-1)
    return local_max_logits, local_max_indices + rank * vocab_local


def _greedy_global_argmax_impl(gathered_logits: torch.Tensor, gathered_global_idx: torch.Tensor) -> torch.Tensor:
    global_max_rank = gathered_logits.argmax(dim=-1)
    return gathered_global_idx.gather(dim=-1, index=global_max_rank.unsqueeze(-1)).squeeze(-1)


def _gather_spec_decode_logits_impl(
    logits: torch.Tensor,
    bonus_logits_indices: torch.Tensor,
    target_logits_indices: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    return logits[bonus_logits_indices], logits[target_logits_indices].to(torch.float32)


def _draft_vocab_remap_impl(next_token: torch.Tensor, draft_id_to_target_id: torch.Tensor) -> torch.Tensor:
    bias = torch.index_select(draft_id_to_target_id, dim=0, index=next_token.view(-1)).view(next_token.shape)
    return next_token + bias


def _markov_greedy_step_impl(
    logits: torch.Tensor,
    idx: int,
    draft_token_ids: torch.Tensor,
    markov_embed: Callable[[torch.Tensor], torch.Tensor],
    markov_bias: Callable[[torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    fused = logits[:, idx] + markov_bias(markov_embed(draft_token_ids[:, idx]))
    return fused.argmax(dim=-1)


def _softmax_div_argmax_impl(logits: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    return (logits.softmax(dim=-1, dtype=torch.float32) / q).argmax(dim=-1).view(-1)


def _temperature_scale_impl(logits: torch.Tensor, temperature: torch.Tensor) -> torch.Tensor:
    return logits / temperature.unsqueeze(-1)


def _top_k_top_p_mask_impl(logits: torch.Tensor, k: torch.Tensor | None, p: torch.Tensor | None) -> torch.Tensor:
    # AF body of _apply_top_k_top_p_pytorch's non-reduce path: the softmax /
    # sort / gather / masked_fill chain with functional rewrites of the
    # in-place fills (sort stays an extern call).
    probs = logits.softmax(dim=-1)
    probs_sort, _ = probs.sort(dim=-1, descending=False)
    if k is not None:
        top_k_count = probs_sort.size(1) - k.to(torch.long)
        top_k_count = top_k_count.unsqueeze(dim=1)
        top_k_cutoff = probs_sort.gather(-1, top_k_count)
        no_top_k_mask = (k == logits.shape[1]).unsqueeze(dim=1)
        top_k_cutoff = top_k_cutoff.masked_fill(no_top_k_mask, -float("inf"))
        elements_to_discard = probs < top_k_cutoff
        logits = logits.masked_fill(elements_to_discard, -float("inf"))
    if p is not None:
        cumprob = torch.cumsum(probs_sort, dim=-1)
        top_p_mask = cumprob <= 1 - p.unsqueeze(dim=1)
        top_p_mask = torch.cat([top_p_mask[:, :-1], top_p_mask.new_zeros((top_p_mask.shape[0], 1))], dim=1)
        top_p_count = top_p_mask.sum(dim=-1).unsqueeze(1)
        top_p_cutoff = probs_sort.gather(-1, top_p_count)
        elements_to_discard = probs < top_p_cutoff
        logits = logits.masked_fill(elements_to_discard, -float("inf"))
    return logits


def _top_k_top_p_mask_reduce_impl(
    gathered_vals: torch.Tensor,
    k: torch.Tensor | None,
    p: torch.Tensor | None,
    vocab_local: int,
) -> torch.Tensor:
    # AF body of the reduce-sample (TP all-gather) top-k/top-p cutoff chain:
    # the per-partition clamped kk and the vocab_local no-op mask differ from
    # the non-reduce variant.
    probs = gathered_vals.softmax(dim=-1)
    probs_sort, _ = probs.sort(dim=-1, descending=False)
    if k is not None:
        kk = k.to(torch.long).clamp(min=1, max=vocab_local)
        top_k_count = (probs_sort.size(1) - kk).unsqueeze(1)
        top_k_cutoff = probs_sort.gather(-1, top_k_count)
        no_top_k_mask = (kk == vocab_local).unsqueeze(1)
        top_k_cutoff = top_k_cutoff.masked_fill(no_top_k_mask, -float("inf"))
        gathered_vals = gathered_vals.masked_fill(probs < top_k_cutoff, -float("inf"))
    if p is not None:
        cumprob = torch.cumsum(probs_sort, dim=-1)
        top_p_mask = cumprob <= (1 - p.unsqueeze(1))
        top_p_mask = torch.cat([top_p_mask[:, :-1], top_p_mask.new_zeros((top_p_mask.shape[0], 1))], dim=1)
        top_p_count = top_p_mask.sum(dim=-1, keepdim=True)
        top_p_cutoff = probs_sort.gather(-1, top_p_count)
        gathered_vals = gathered_vals.masked_fill(probs < top_p_cutoff, -float("inf"))
    return gathered_vals


def _sample_from_candidates_impl(cand_logits: torch.Tensor, cand_idx: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    pos = (cand_logits.softmax(dim=-1, dtype=torch.float32) / q).argmax(dim=-1)
    return cand_idx.gather(dim=1, index=pos.unsqueeze(1)).squeeze(1)


def _gather_target_inputs_impl(
    input_ids: torch.Tensor,
    positions: torch.Tensor | None,
    hidden_states: torch.Tensor,
    token_indices: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    # The row-index tensor from the triton prepare path is int32; the NPU
    # index lowering rejects int32 indices with symbolic lengths during
    # dynamic re-tracing, so upcast first (int64 indices are the proven
    # shape, cf. gather_spec_decode_logits). A non-None ``positions``
    # buffer (standard rope) rides the same fused row gather; mrope callers
    # pass None and gather their 3D positions outside.
    token_indices = token_indices.long()
    gathered_positions = None if positions is None else positions[token_indices]
    return input_ids[token_indices], gathered_positions, hidden_states[token_indices]


def _gather_target_inputs_aux_impl(
    input_ids: torch.Tensor,
    positions: torch.Tensor | None,
    hidden_states: list[torch.Tensor],
    token_indices: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    # Gather every aux hidden-state split by row and concatenate: one
    # compiled region replaces N row gathers plus the big cat, removing
    # the N intermediate [tokens, hidden] materializations of the eager
    # decomposition. int32 indices are upcast for the same symbolic-shape
    # reason as the single-tensor variant, and ``positions`` is optional
    # for the same mrope reason.
    token_indices = token_indices.long()
    gathered_positions = None if positions is None else positions[token_indices]
    hidden = torch.cat([h[token_indices] for h in hidden_states], dim=-1)
    return input_ids[token_indices], gathered_positions, hidden


def _private_circle_slots_2d_impl(
    slot_mapping: torch.Tensor,
    prefill_slots: torch.Tensor,
    decode_rows: torch.Tensor,
    prefill_rows: torch.Tensor,
    has_decode_rows: bool,
    has_prefill_rows: bool,
    num_decode_tokens: int,
    num_prefill_tokens: int,
    num_input_tokens: int,
    batch_decode_first: bool,
    block_size: int,
) -> torch.Tensor:
    slots = torch.empty((num_input_tokens, 2), dtype=torch.int32, device=slot_mapping.device)
    if batch_decode_first:
        if num_decode_tokens:
            ring = slot_mapping[:num_decode_tokens].long()
            valid = ring >= 0
            slots[:num_decode_tokens, 0] = torch.where(valid, torch.div(ring, block_size, rounding_mode="floor"), -1)
            slots[:num_decode_tokens, 1] = torch.where(valid, ring.remainder(block_size), -1)
        prefill_end = num_decode_tokens + num_prefill_tokens
        slots[num_decode_tokens:prefill_end] = prefill_slots
        slots[prefill_end:] = -1
    else:
        slots[:] = -1
        if has_decode_rows:
            ring = slot_mapping.index_select(0, decode_rows).long()
            valid = ring >= 0
            ring_slots = torch.stack(
                [
                    torch.where(valid, torch.div(ring, block_size, rounding_mode="floor"), -1),
                    torch.where(valid, ring.remainder(block_size), -1),
                ],
                dim=-1,
            ).to(torch.int32)
            slots.index_copy_(0, decode_rows, ring_slots)
        if has_prefill_rows:
            slots.index_copy_(0, prefill_rows, prefill_slots)
    return slots


def _private_circle_slots_flat_impl(
    slot_mapping: torch.Tensor,
    prefill_slots_flat: torch.Tensor,
    decode_rows: torch.Tensor,
    prefill_rows: torch.Tensor,
    has_decode_rows: bool,
    has_prefill_rows: bool,
    num_decode_tokens: int,
    num_prefill_tokens: int,
    num_input_tokens: int,
    batch_decode_first: bool,
) -> torch.Tensor:
    slots = torch.empty(num_input_tokens, dtype=torch.int32, device=slot_mapping.device)
    if batch_decode_first:
        if num_decode_tokens:
            slots[:num_decode_tokens] = slot_mapping[:num_decode_tokens].clamp(min=-1).to(torch.int32)
        prefill_end = num_decode_tokens + num_prefill_tokens
        slots[num_decode_tokens:prefill_end] = prefill_slots_flat
        slots[prefill_end:] = -1
    else:
        slots[:] = -1
        if has_decode_rows:
            slots.index_copy_(0, decode_rows, slot_mapping.index_select(0, decode_rows).clamp(min=-1).to(torch.int32))
        if has_prefill_rows:
            slots.index_copy_(0, prefill_rows, prefill_slots_flat)
    return slots


def _dspark_win_metadata_impl(
    positions: torch.Tensor,
    num_tokens: int,
    num_actual_tokens: int,
    window_size: int,
    cmp_ratios: list[int],
    index_topk: int,
) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
    pos_i32 = positions[:num_tokens].to(torch.int32)
    if num_actual_tokens < num_tokens:
        pad_rows = torch.arange(num_tokens, device=positions.device) >= num_actual_tokens
        pos_i32 = pos_i32.masked_fill(pad_rows, -1)
    cols = torch.arange(window_size, device=positions.device, dtype=torch.int32)
    valid_len = torch.clamp(pos_i32 + 1, max=window_size)
    window_start = pos_i32 - valid_len + 1
    win_ids = window_start.unsqueeze(1) + cols.unsqueeze(0)
    valid_mask = cols.unsqueeze(0) < valid_len.unsqueeze(1)
    win_indices = torch.where(valid_mask, win_ids, torch.full_like(win_ids, -1)).unsqueeze(1)
    cmp_lens = []
    for r in cmp_ratios:
        value = (pos_i32 + 1) // r
        if index_topk > 0:
            value = value.clamp_max(index_topk)
        cmp_lens.append(value.unsqueeze(1).to(torch.int32))
    return win_indices, valid_len.unsqueeze(1).to(torch.int32), cmp_lens


def _dspark_win_indices_impl(
    positions: torch.Tensor,
    offsets: torch.Tensor,
    slots: torch.Tensor,
    draft_write_start: torch.Tensor | None,
    num_tokens: int,
    num_blocks: int,
    query_len: int,
    max_query_len: int,
    query_slot_mapping: torch.Tensor | None = None,
) -> torch.Tensor:
    # DSpark draft block-window arithmetic core: the prefix window
    # (start_pos + offsets), the block's own (padded) query positions, the
    # optional draft-write-start mask, and the stable negative compaction
    # via cumsum+where+scatter. The persistent win-indices buffer broadcast
    # copy stays eager in the caller, mirroring the win-metadata op.
    pos = positions[:num_tokens].reshape(num_blocks, query_len).to(torch.int32)
    if query_slot_mapping is not None:
        # Invalid queries use RoPE position zero for a safe gather, but must
        # not become visible KV entries in the block-wide attention window.
        pos = pos.masked_fill(query_slot_mapping[:num_tokens].reshape(num_blocks, query_len) < 0, -1)
    start_pos = pos[:, :1]
    prefix_pos = start_pos + offsets.unsqueeze(0)
    pad_len = max_query_len - query_len
    if pad_len:
        pos = F.pad(pos, (0, pad_len), value=-1)
    row = torch.cat((prefix_pos, pos), dim=1)
    if draft_write_start is not None:
        # ``draft_write_start`` arrives pre-sliced and padded to exactly
        # ``num_blocks`` by the public wrapper: a symbolic-width F.pad inside
        # the region (num_blocks - numel) breaks the AscendC constant-pad
        # pass (get_pad_dim_and_size sees None in the pad list).
        row = torch.where(row < draft_write_start.unsqueeze(1), torch.full_like(row, -1), row)
    neg = row < 0
    rank_neg = neg.to(torch.int64).cumsum(dim=1) - 1
    n_keep = row.shape[1] - (rank_neg[:, -1:] + 1)
    dest = torch.where(neg, n_keep + rank_neg, slots - rank_neg - 1)
    compacted = torch.empty_like(row)
    compacted.scatter_(1, dest, row)
    compacted.masked_fill_(compacted < 0, -1)
    return compacted


def _prepare_next_tokens_impl(
    sampled_token_ids: torch.Tensor,
    discard_request_indices: torch.Tensor,
    num_discarded: int,
    vocab_size: int,
    backup_tokens: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    # Whole device chain for compilation: discarded-row mask + validity mask
    # + per-row count + last-valid gather + backup select. Discarded rows are
    # marked with a scatter rather than index_fill_ so the single body stays
    # traceable on 310P too (index_fill_ is unavailable there and the
    # DeviceOperator mask emulation is host-side Python, untraceable). The
    # backup buffer arrives full-size ([max_num_reqs]); slice it to the batch
    # inside the region - the unsliced where(selected[sB], backup[max]) was
    # the real cause of every earlier compiled failure ("Attempting to
    # broadcast a dimension of length sN at -1"), not the AscendC
    # symbolic-size check. int64 output: step-varying int32 outputs are a
    # dispreferred class; the public wrapper restores the historical int32
    # contract.
    valid = sampled_token_ids.clone()
    if num_discarded > 0:
        row_mask = torch.zeros((valid.shape[0], 1), dtype=torch.int32, device=valid.device)
        row_mask.scatter_(0, discard_request_indices[:num_discarded].unsqueeze(1), 1)
        valid = valid.masked_fill(row_mask != 0, -1)
    valid_mask = (valid != -1) & (valid < vocab_size)
    count = valid_mask.sum(dim=1)
    last_idx = count - 1
    last_idx_safe = torch.clamp(last_idx, min=0)
    selected = torch.gather(valid, 1, last_idx_safe.unsqueeze(1)).squeeze(1)
    batch_size = valid.shape[0]
    next_tokens = torch.where(last_idx != -1, selected, backup_tokens[:batch_size])
    return next_tokens.to(torch.int64), count


_greedy_local_max_compiled = torch.compile(
    _greedy_local_max_impl, backend="inductor", dynamic=True, options={"npu_backend": "ascendc"}
)
_greedy_global_argmax_compiled = torch.compile(
    _greedy_global_argmax_impl, backend="inductor", dynamic=True, options={"npu_backend": "ascendc"}
)
_draft_vocab_remap_compiled = torch.compile(
    _draft_vocab_remap_impl, backend="inductor", dynamic=True, options={"npu_backend": "ascendc"}
)
_markov_greedy_step_compiled = torch.compile(
    _markov_greedy_step_impl, backend="inductor", dynamic=True, options={"npu_backend": "ascendc"}
)
_gather_spec_decode_logits_compiled = torch.compile(
    _gather_spec_decode_logits_impl, backend="inductor", dynamic=True, options={"npu_backend": "ascendc"}
)
_private_circle_slots_2d_compiled = torch.compile(
    _private_circle_slots_2d_impl, backend="inductor", dynamic=True, options={"npu_backend": "ascendc"}
)
_private_circle_slots_flat_compiled = torch.compile(
    _private_circle_slots_flat_impl, backend="inductor", dynamic=True, options={"npu_backend": "ascendc"}
)
_dspark_win_metadata_compiled = torch.compile(
    _dspark_win_metadata_impl, backend="inductor", dynamic=True, options={"npu_backend": "ascendc"}
)
_softmax_div_argmax_compiled = torch.compile(
    _softmax_div_argmax_impl, backend="inductor", dynamic=True, options={"npu_backend": "ascendc"}
)
_dspark_win_indices_compiled = torch.compile(
    _dspark_win_indices_impl, backend="inductor", dynamic=True, options={"npu_backend": "ascendc"}
)
_prepare_next_tokens_compiled = torch.compile(
    _prepare_next_tokens_impl, backend="inductor", dynamic=True, options={"npu_backend": "ascendc"}
)
_temperature_scale_compiled = torch.compile(
    _temperature_scale_impl, backend="inductor", dynamic=True, options={"npu_backend": "ascendc"}
)
_top_k_top_p_mask_compiled = torch.compile(
    _top_k_top_p_mask_impl, backend="inductor", dynamic=True, options={"npu_backend": "ascendc"}
)
_top_k_top_p_mask_reduce_compiled = torch.compile(
    _top_k_top_p_mask_reduce_impl, backend="inductor", dynamic=True, options={"npu_backend": "ascendc"}
)
_sample_from_candidates_compiled = torch.compile(
    _sample_from_candidates_impl, backend="inductor", dynamic=True, options={"npu_backend": "ascendc"}
)


class _AutofuseSamplingDispatcher:
    """Dispatch sampling micro-ops to compiled (AutoFuse) or eager kernels.

    Ops degrade individually: a compiled op that fails (e.g. the AscendC
    codegen cannot handle its fallback ops) only falls back itself, so the
    remaining ops keep their compiled paths.
    """

    def __init__(self) -> None:
        self._broken_ops: set[str] = set()
        self._active_logged_ops: set[str] = set()

    def reset(self) -> None:
        self._broken_ops.clear()
        self._active_logged_ops.clear()

    def call(self, name: str, eager_fn, compiled_fn, *args):
        if name in self._broken_ops or not envs.VLLM_ASCEND_ENABLE_AUTOFUSE_SAMPLING:
            return eager_fn(*args)
        try:
            result = compiled_fn(*args)
        except Exception as e:
            self._broken_ops.add(name)
            logger.warning_once(
                "[autofuse_sampling] compiled op %s failed (%r); falling back to the eager "
                "implementation for this op. Traceback:\n%s",
                name,
                e,
                traceback.format_exc(),
            )
            return eager_fn(*args)
        if name not in self._active_logged_ops:
            self._active_logged_ops.add(name)
            logger.info(
                "[autofuse_sampling] compiled op %s active; AutoFuse sampling is enabled.",
                name,
            )
        return result


_dispatcher = _AutofuseSamplingDispatcher()


def tp_greedy_sample(logits: torch.Tensor) -> torch.Tensor:
    """Greedy argmax over vocab-partitioned logits with a TP all-gather.

    The reduce+pointwise segment before the all-gather and the
    reduce+gather+slice segment after it are AutoFuse-compiled; the collective
    itself stays eager.
    """
    tp_group = get_tp_group()
    rank = tp_group.rank_in_group
    vocab_local = logits.shape[-1]

    local_max_logits, local_global_idx = _dispatcher.call(
        "greedy_local_max",
        _greedy_local_max_impl,
        _greedy_local_max_compiled,
        logits,
        rank,
        vocab_local,
    )
    gathered_logits = tp_group.all_gather(local_max_logits.unsqueeze(-1), dim=-1)
    gathered_global_idx = tp_group.all_gather(local_global_idx.unsqueeze(-1), dim=-1)
    return _dispatcher.call(
        "greedy_global_argmax",
        _greedy_global_argmax_impl,
        _greedy_global_argmax_compiled,
        gathered_logits,
        gathered_global_idx,
    )


def draft_vocab_remap(next_token: torch.Tensor, draft_id_to_target_id: torch.Tensor) -> torch.Tensor:
    """Map draft-vocab token ids to target-vocab ids (index_select + add)."""
    return _dispatcher.call(
        "draft_vocab_remap",
        _draft_vocab_remap_impl,
        _draft_vocab_remap_compiled,
        next_token,
        draft_id_to_target_id,
    )


def gather_spec_decode_logits(
    logits: torch.Tensor,
    bonus_logits_indices: torch.Tensor,
    target_logits_indices: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Slice the bonus and target rows out of the spec-decode logits.

    Both gathers (plus the target fp32 cast) run in one AutoFuse-compiled
    region; the outputs are fresh tensors, so in-place updates by later
    stages cannot touch the original logits. Re-enabled for a fresh
    on-device comparison: the earlier rollback was a profiling-based
    judgment on the then-current toolchain, and the per-op fallback keeps
    serving correct results if the compiled form degrades again.
    """
    return _dispatcher.call(
        "gather_spec_decode_logits",
        _gather_spec_decode_logits_impl,
        _gather_spec_decode_logits_compiled,
        logits,
        bonus_logits_indices,
        target_logits_indices,
    )


def markov_greedy_step(
    logits: torch.Tensor,
    idx: int,
    draft_token_ids: torch.Tensor,
    markov_embed: Callable[[torch.Tensor], torch.Tensor],
    markov_bias: Callable[[torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    """DSpark step-0 MarkovHead greedy step, fully fused.

    Computes ``argmax(logits[:, idx] + markov_bias(markov_embed(
    draft_token_ids[:, idx])))`` in one compiled region: the placeholder
    clamp (V4.1 ``where(t < 0, 0, t)``), the Markov embedding lookup, the
    low-rank matmul, the bias add and the argmax. Functional rewrite of the
    original in-place ``logits[:, idx].add_(bias)`` + ``argmax`` pair; the
    input tensors are no longer mutated.
    """
    return _dispatcher.call(
        "markov_greedy_step",
        _markov_greedy_step_impl,
        _markov_greedy_step_compiled,
        logits,
        idx,
        draft_token_ids,
        markov_embed,
        markov_bias,
    )


def softmax_div_argmax(logits: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Gumbel-max sampling tail: ``(softmax(logits) / q).argmax(-1).view(-1)``.

    Fuses the softmax + div + argmax chain that random sampling ran as
    three eager kernels; ``q`` is the freshly drawn exponential noise.
    """
    return _dispatcher.call(
        "softmax_div_argmax",
        _softmax_div_argmax_impl,
        _softmax_div_argmax_compiled,
        logits,
        q,
    )


def temperature_scale(logits: torch.Tensor, temperature: torch.Tensor) -> torch.Tensor:
    """Scale logits by a per-token temperature: ``logits / t.unsqueeze(-1)``.

    Functional rewrite of the in-place ``logits.div_(temperature.unsqueeze(-1))``
    in the rejection sampler's sampling constraints; the caller reassigns.
    """
    return _dispatcher.call(
        "temperature_scale",
        _temperature_scale_impl,
        _temperature_scale_compiled,
        logits,
        temperature,
    )


def top_k_top_p_mask(logits: torch.Tensor, k: torch.Tensor | None, p: torch.Tensor | None) -> torch.Tensor:
    """Apply per-request top-k/top-p cutoffs to the logits (non-reduce path).

    Fuses the softmax + sort + gather + masked_fill chain of the pytorch
    top-k/top-p implementation. One functional implementation serves both
    paths: the compiled region and the eager fallback (callers reassign the
    returned tensor, so the historical in-place fills are not observable).
    """
    return _dispatcher.call(
        "top_k_top_p_mask",
        _top_k_top_p_mask_impl,
        _top_k_top_p_mask_compiled,
        logits,
        k,
        p,
    )


def top_k_top_p_mask_reduce(
    gathered_vals: torch.Tensor,
    k: torch.Tensor | None,
    p: torch.Tensor | None,
    vocab_local: int,
) -> torch.Tensor:
    """Apply the reduce-sample top-k/top-p cutoffs to the gathered candidates.

    The reduce-sample path gathers the per-rank top-k candidates first; this
    op fuses the post-all-gather softmax + sort + gather + masked_fill chain
    (with the per-partition clamped kk and the vocab_local no-op mask).
    Only active when ``enable_reduce_sample`` is on. One functional
    implementation serves both the compiled and the eager-fallback path.
    """
    return _dispatcher.call(
        "top_k_top_p_mask_reduce",
        _top_k_top_p_mask_reduce_impl,
        _top_k_top_p_mask_reduce_compiled,
        gathered_vals,
        k,
        p,
        vocab_local,
    )


def sample_from_candidates(cand_logits: torch.Tensor, cand_idx: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Gumbel-max sample over gathered candidates and map to candidate ids.

    ``(softmax(cand_logits) / q).argmax`` followed by the candidate-id
    gather in one compiled region; only active when ``enable_reduce_sample``
    is on.
    """
    return _dispatcher.call(
        "sample_from_candidates",
        _sample_from_candidates_impl,
        _sample_from_candidates_compiled,
        cand_logits,
        cand_idx,
        q,
    )


def gather_target_inputs(
    input_ids: torch.Tensor,
    positions: torch.Tensor | None,
    hidden_states: torch.Tensor,
    token_indices: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """Gather the spec-decode target token ids, positions and hidden states.

    Kept eager: every op in the chain is an aten.index (extern class in
    AscendC - gathers never fuse), so the compiled region produced zero
    fused kernels and only added dispatch overhead (confirmed by on-device
    trace: raw Index x N + Concat with no adjacent autofused kernel).
    The int64 index upcast and the positions fold stay in this function.
    """
    return _gather_target_inputs_impl(input_ids, positions, hidden_states, token_indices)


def gather_target_inputs_aux(
    input_ids: torch.Tensor,
    positions: torch.Tensor | None,
    hidden_states: list[torch.Tensor],
    token_indices: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """Gather the target token ids/positions and concatenate the aux splits.

    Kept eager: same extern-gather verdict as the single-tensor variant -
    the trace showed the aux cat region compiling to raw Index x N + Concat
    with zero fused kernels, so the materialization win only exists if
    gathers fuse, which they never do on this toolchain.
    """
    return _gather_target_inputs_aux_impl(input_ids, positions, hidden_states, token_indices)


def private_circle_slots_2d(
    slot_mapping: torch.Tensor,
    prefill_slots: torch.Tensor,
    decode_rows: torch.Tensor,
    prefill_rows: torch.Tensor,
    has_decode_rows: bool,
    has_prefill_rows: bool,
    num_decode_tokens: int,
    num_prefill_tokens: int,
    num_input_tokens: int,
    batch_decode_first: bool,
    block_size: int,
) -> torch.Tensor:
    """Build the private-circle 2D slot mapping for the step.

    The order-independent builder (fast path + interleaved index_copy) as
    one compiled region; ``has_*_rows`` booleans keep the empty-index guards
    out of the graph. Re-enabled after the prepare_next_tokens root cause:
    the earlier rollback was a presumption (this op was never named in any
    failure log) and a static audit found no unsliced-buffer or
    shape-mismatch bug of the kind that actually caused those failures.
    """
    return _dispatcher.call(
        "private_circle_slots_2d",
        _private_circle_slots_2d_impl,
        _private_circle_slots_2d_compiled,
        slot_mapping,
        prefill_slots,
        decode_rows,
        prefill_rows,
        has_decode_rows,
        has_prefill_rows,
        num_decode_tokens,
        num_prefill_tokens,
        num_input_tokens,
        batch_decode_first,
        block_size,
    )


def private_circle_slots_flat(
    slot_mapping: torch.Tensor,
    prefill_slots_flat: torch.Tensor,
    decode_rows: torch.Tensor,
    prefill_rows: torch.Tensor,
    has_decode_rows: bool,
    has_prefill_rows: bool,
    num_decode_tokens: int,
    num_prefill_tokens: int,
    num_input_tokens: int,
    batch_decode_first: bool,
) -> torch.Tensor:
    """Build the flat private-circle slot mapping (A5 quantized writers).

    Flat twin of :func:`private_circle_slots_2d` in one compiled region;
    re-enabled together with it (same audit result).
    """
    return _dispatcher.call(
        "private_circle_slots_flat",
        _private_circle_slots_flat_impl,
        _private_circle_slots_flat_compiled,
        slot_mapping,
        prefill_slots_flat,
        decode_rows,
        prefill_rows,
        has_decode_rows,
        has_prefill_rows,
        num_decode_tokens,
        num_prefill_tokens,
        num_input_tokens,
        batch_decode_first,
    )


def dspark_win_metadata(
    positions: torch.Tensor,
    num_tokens: int,
    num_actual_tokens: int,
    window_size: int,
    cmp_ratios: list[int],
    index_topk: int,
) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
    """Derive the DSpark window indices and per-plane top-k lengths.

    One compiled region for the pad-mask/arange/clamp/sub/add/where/divmod
    chain feeding the win/c1a/c2a FA metadata; the caller keeps only the
    copies into its persistent buffers. Re-enabled together with the slot
    builders (never named in any failure log).
    """
    return _dispatcher.call(
        "dspark_win_metadata",
        _dspark_win_metadata_impl,
        _dspark_win_metadata_compiled,
        positions,
        num_tokens,
        num_actual_tokens,
        window_size,
        cmp_ratios,
        index_topk,
    )


def dspark_win_indices(
    positions: torch.Tensor,
    offsets: torch.Tensor,
    slots: torch.Tensor,
    draft_write_start: torch.Tensor | None,
    num_tokens: int,
    num_blocks: int,
    query_len: int,
    max_query_len: int,
    query_slot_mapping: torch.Tensor | None = None,
) -> torch.Tensor:
    """Build the DSpark draft block-window index rows (compacted).

    Pure-arithmetic fusion point E on the post-target chain: the prefix
    window, padded block positions, optional draft-write-start mask and the
    cumsum/where/scatter stable negative compaction run as one compiled
    region; the caller keeps the persistent-buffer broadcast copy eager.
    ``offsets``/``slots`` are the builder's model-static geometry tensors.
    """
    # Hoist the starts slice + conditional pad to the host (pure shape
    # metadata, no device sync): the symbolic pad width inside the compiled
    # region is what crashed the AscendC constant-pad pass.
    if draft_write_start is not None:
        starts = draft_write_start[:num_blocks]
        if starts.shape[0] < num_blocks:
            starts = F.pad(starts, (0, num_blocks - starts.shape[0]))
    else:
        starts = None
    return _dispatcher.call(
        "dspark_win_indices",
        _dspark_win_indices_impl,
        _dspark_win_indices_compiled,
        positions,
        offsets,
        slots,
        starts,
        num_tokens,
        num_blocks,
        query_len,
        max_query_len,
        query_slot_mapping,
    )


def prepare_next_tokens(
    sampled_token_ids: torch.Tensor,
    discard_request_indices: torch.Tensor,
    num_discarded: int,
    vocab_size: int,
    backup_tokens: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Finalize the draft step's sampled tokens into next-step inputs.

    Computes, per request row: mask out discarded requests, count the valid
    (non-placeholder, in-vocab) sampled tokens, and select the last valid
    token (falling back to the host-computed backup token when the row has
    no valid token). Fourth compiled attempt with the real root cause fixed:
    the region now slices the full-size backup buffer internally (the
    unsliced where was what every earlier failure actually hit), keeps an
    int64 output as a dispreferred-class defense, and this wrapper restores
    the historical int32 dtype. One implementation serves both the compiled
    and the eager-fallback path; discarded rows are marked with a scatter
    mask (not index_fill_) so the body also traces on 310P.
    """
    next_tokens, count = _dispatcher.call(
        "prepare_next_tokens",
        _prepare_next_tokens_impl,
        _prepare_next_tokens_compiled,
        sampled_token_ids,
        discard_request_indices,
        num_discarded,
        vocab_size,
        backup_tokens,
    )
    if next_tokens.dtype != torch.int32:
        next_tokens = next_tokens.to(torch.int32)
    return next_tokens, count
