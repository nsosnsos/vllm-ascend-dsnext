# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Guards for the DSV4.1 cut-layer trim (store-only head phase for the last
KV-source layer during tail-window prefill steps).

Device-level equivalence (write_kv vs full forward, tail-batch attention
exactness of the cut layer, A5 quantized cache writes) requires torch_npu
and is covered by the NPU/e2e stages; this file pins the CPU-checkable
invariants: the tail-row keep rule, the write_kv ordering guards, the
unmasked cut-layer window build and the win_indices cache-key isolation.
"""

from types import SimpleNamespace

import pytest
import torch

import vllm_ascend.attention.dsa_v41 as dsa_v41_module
from vllm_ascend.attention.dsa_v41 import (
    DeepseekV41EagerAttentionImpl,
    _tail_row_layout,
)


def _impl(role):
    """Bare impl instance with just the prefixes forward_kv's guards read."""
    impl = DeepseekV41EagerAttentionImpl.__new__(DeepseekV41EagerAttentionImpl)
    impl.swa_prefix = "swa"
    impl.long_kv_source_prefix = None
    impl.index_k_source_prefix = None
    impl.index_k_folded_source_prefix = None
    impl.compressor_state_prefix = None
    impl.role = role
    return impl


def _patch_forward_context(monkeypatch, attn_metadata):
    fake_context = SimpleNamespace(attn_metadata=attn_metadata)
    monkeypatch.setattr(dsa_v41_module, "get_forward_context", lambda: fake_context)
    return fake_context


def test_write_kv_registered_as_custom_op():
    assert hasattr(torch.ops.vllm, "dsa_v41_write_kv")
    assert hasattr(torch.ops.vllm, "dsa_v41_forward")


def test_tail_row_layout_keeps_decode_rows_and_prefill_tails():
    # Two one-token decode rows first, then one five-token prefill request
    # with window 2: decode rows run in full, the prefill row keeps only its
    # trailing two query rows.
    qsl_values = [0, 1, 2, 7]
    rows, qsl, keeps = _tail_row_layout(qsl_values, 2, 3, 2)
    assert rows == [0, 1, 5, 6]
    assert qsl == [0, 1, 2, 4]
    assert keeps == [1, 1, 2]


def test_tail_row_layout_identity_when_requests_fit_window():
    qsl_values = [0, 3]
    rows, qsl, keeps = _tail_row_layout(qsl_values, 0, 1, 4)
    assert rows == [0, 1, 2]
    assert qsl == [0, 3]
    assert keeps == [3]


def test_write_kv_rejects_non_kv_source_layer(monkeypatch):
    impl = _impl(SimpleNamespace(is_kv_source=False))
    _patch_forward_context(monkeypatch, {"swa": SimpleNamespace()})
    with pytest.raises(RuntimeError, match="only defined for KV-source layers"):
        impl.forward_kv(SimpleNamespace(shared_state=None), torch.zeros(1, 2))


def test_write_kv_rejects_tail_rows_already_gathered(monkeypatch):
    # The head-phase store-only pass must run before the boundary gather:
    # once tail_row_idx is set, _scatter_swa_kv would filter the prefill
    # write down to the tail rows and the cut layer's full-chunk workspace
    # coverage (which keeps its tail-batch attention exact) would be lost.
    impl = _impl(SimpleNamespace(is_kv_source=True))
    _patch_forward_context(monkeypatch, {"swa": SimpleNamespace()})
    attn = SimpleNamespace(
        shared_state=SimpleNamespace(tail_row_idx=torch.tensor([1, 3])),
    )
    with pytest.raises(RuntimeError, match="before the tail-window boundary"):
        impl.forward_kv(attn, torch.zeros(2, 2))


def _ws_tail_case():
    """One request: 3 restored history rows, a 3-row chunk whose middle row
    is garbage for tail layers ([3, 6) garbage, rows 6-8 kept), window 4.

    Returns the plan-style arguments of _get_window_topk_idxs.
    """
    window = 4
    # Workspace layout: [0,3) history | [3,6) garbage | [6,9) kept rows.
    history_len = 3
    query_len = 6
    qsl = torch.tensor([0, query_len], dtype=torch.int32)
    start_pos = torch.tensor([history_len], dtype=torch.int32)
    garbage_lo = torch.tensor([history_len], dtype=torch.int32)
    garbage_hi = torch.tensor([history_len + 3], dtype=torch.int32)
    return window, qsl, start_pos, garbage_lo, garbage_hi


def _win_indices_for_kept_rows(garbage_bounds, window=4):
    """Window indices of the three kept tail rows under the given bounds."""
    window_size, qsl, start_pos, garbage_lo, garbage_hi = _ws_tail_case()
    impl = DeepseekV41EagerAttentionImpl.__new__(DeepseekV41EagerAttentionImpl)
    # The kept rows sit at workspace-local [6, 9): build their query layout.
    kept_qsl = torch.tensor([0, 3], dtype=torch.int32)
    kept_start_pos = torch.tensor([6], dtype=torch.int32)
    shim = SimpleNamespace(start_pos=kept_start_pos)
    attn = SimpleNamespace(window_size=window_size)
    q = torch.zeros(3, 1, 8)
    bounds = None if garbage_bounds is None else (garbage_lo, garbage_hi)
    return DeepseekV41EagerAttentionImpl._get_window_topk_idxs(
        impl,
        attn,
        q,
        shim,
        1,
        kept_qsl,
        garbage_bounds=bounds,
    )


def test_cut_layer_window_keeps_garbage_region_rows():
    # The cut layer's write_kv filled the whole chunk into the workspace,
    # so the earliest kept query reads history + the never-trimmed chunk
    # rows: its window is complete and ascending.
    out = _win_indices_for_kept_rows(garbage_bounds=None)
    assert out[:, 0].tolist() == [
        [3, 4, 5, 6],
        [4, 5, 6, 7],
        [5, 6, 7, 8],
    ]


def test_tail_layer_window_masks_garbage_region_rows():
    # Layers after the cut never wrote [3, 6): their earliest kept query
    # keeps only itself, and the -1s are compacted to the row tail.
    out = _win_indices_for_kept_rows(garbage_bounds="set")
    assert out[:, 0].tolist() == [
        [6, -1, -1, -1],
        [6, 7, -1, -1],
        [6, 7, 8, -1],
    ]


def test_cached_win_indices_keys_isolate_cut_and_tail_builds(monkeypatch):
    """The (step, sub_batch) cache must never alias the cut layer's unmasked
    build with the tail layers' masked build."""
    window_size, qsl, start_pos, garbage_lo, garbage_hi = _ws_tail_case()
    impl = DeepseekV41EagerAttentionImpl.__new__(DeepseekV41EagerAttentionImpl)
    _patch_forward_context(monkeypatch, None)

    store = {}

    def fa_metadata(step, key, build):
        entry = ("step", key)
        if entry not in store:
            store[entry] = build()
        return store[entry]

    attn = SimpleNamespace(
        window_size=window_size,
        shared_state=SimpleNamespace(fa_metadata=fa_metadata),
    )
    kept_qsl = torch.tensor([0, 3], dtype=torch.int32)
    shim = SimpleNamespace(start_pos=torch.tensor([6], dtype=torch.int32))
    q = torch.zeros(3, 1, 8)

    cut_indices = impl._get_cached_win_indices(
        attn,
        q,
        shim,
        1,
        kept_qsl,
        garbage_bounds=None,
        sub_batch="prefill_tail_cut",
    )
    tail_indices = impl._get_cached_win_indices(
        attn,
        q,
        shim,
        1,
        kept_qsl,
        garbage_bounds=(garbage_lo, garbage_hi),
        sub_batch="prefill_tail",
    )

    # Distinct keys, distinct builds, and the values disagree exactly on
    # the garbage region: the cut layer's build keeps those rows.
    assert ("step", ("win_indices", "prefill_tail_cut")) in store
    assert ("step", ("win_indices", "prefill_tail")) in store
    assert not torch.equal(cut_indices, tail_indices)
    assert cut_indices[0, 0].tolist() == [3, 4, 5, 6]
    assert tail_indices[0, 0].tolist() == [6, -1, -1, -1]

    # A second pass through each key is a cache hit returning the same
    # tensors, proving the two builds stay isolated across layers.
    assert (
        impl._get_cached_win_indices(
            attn,
            q,
            shim,
            1,
            kept_qsl,
            garbage_bounds=None,
            sub_batch="prefill_tail_cut",
        )
        is cut_indices
    )
    assert (
        impl._get_cached_win_indices(
            attn,
            q,
            shim,
            1,
            kept_qsl,
            garbage_bounds=(garbage_lo, garbage_hi),
            sub_batch="prefill_tail",
        )
        is tail_indices
    )


def _tail_plan_common(window_qsl=(0, 1, 6), seq_lens=(10, 9), prefill_flags=(False, True)):
    qsl = torch.tensor(window_qsl, dtype=torch.int32)
    return SimpleNamespace(
        query_start_loc=qsl,
        query_start_loc_cpu=qsl.clone(),
        seq_lens=torch.tensor(seq_lens, dtype=torch.int64),
        seq_lens_cpu_upper_bound=torch.tensor(seq_lens, dtype=torch.int32),
        is_prefilling=torch.tensor(prefill_flags, dtype=torch.bool),
    )


def _tail_plan_vllm_config(window=2):
    return SimpleNamespace(model_config=SimpleNamespace(hf_text_config={"sliding_window": window}))


def test_tail_window_plan_builds_tail_rows_and_absolute_garbage(monkeypatch):
    monkeypatch.setattr(dsa_v41_module.envs, "VLLM_ASCEND_ENABLE_TAIL_WINDOW_PREFILL", True)
    common = _tail_plan_common()
    plan = dsa_v41_module._prepare_tail_window_plan(common, {}, _tail_plan_vllm_config(window=2))
    assert plan is not None
    assert plan["workspace"] is False
    # One decode row kept in place + the prefill request's last two rows.
    assert plan["tail_row_idx"].tolist() == [0, 4, 5]
    assert plan["tail_query_start_loc_full"].tolist() == [0, 1, 3]
    assert plan["tail_max_query_len"] == 2
    # Decode row: empty range; prefill row: this chunk is [4, 9), keep 2 ->
    # never-written rows are [4, 7) in absolute positions.
    assert plan["tail_abs_garbage_lo"].tolist() == [0, 4]
    assert plan["tail_abs_garbage_hi"].tolist() == [0, 7]


def test_tail_window_plan_identity_returns_none(monkeypatch):
    monkeypatch.setattr(dsa_v41_module.envs, "VLLM_ASCEND_ENABLE_TAIL_WINDOW_PREFILL", True)
    common = _tail_plan_common(window_qsl=(0, 3), seq_lens=(3,), prefill_flags=(True,))
    assert dsa_v41_module._prepare_tail_window_plan(common, {}, _tail_plan_vllm_config(window=4)) is None


def test_tail_window_plan_prefers_cpu_mirrors_over_device_tensors(monkeypatch):
    monkeypatch.setattr(dsa_v41_module.envs, "VLLM_ASCEND_ENABLE_TAIL_WINDOW_PREFILL", True)
    common = _tail_plan_common()
    # Async scheduling: the builder must read the CPU mirrors, never sync on
    # the device tensors, so garbage in the device stand-ins must not leak
    # into the plan.
    common.query_start_loc = torch.full_like(common.query_start_loc, -1)
    common.seq_lens = torch.full_like(common.seq_lens, -1)
    plan = dsa_v41_module._prepare_tail_window_plan(common, {}, _tail_plan_vllm_config(window=2))
    assert plan is not None
    assert plan["tail_row_idx"].tolist() == [0, 4, 5]
    assert plan["tail_abs_garbage_lo"].tolist() == [0, 4]
    assert plan["tail_abs_garbage_hi"].tolist() == [0, 7]


def test_tail_window_plan_falls_back_to_device_seq_lens_without_cpu_mirror(monkeypatch):
    monkeypatch.setattr(dsa_v41_module.envs, "VLLM_ASCEND_ENABLE_TAIL_WINDOW_PREFILL", True)
    common = _tail_plan_common()
    # Only the seq-len CPU mirror is Optional in production; the qsl CPU
    # mirror is not (its absence would also disable _request_counts).
    del common.seq_lens_cpu_upper_bound
    # Different device seq lens prove the plan read the device tensor:
    # chunk_start = 8 - 5 = 3, garbage = [3, 3 + 5 - 2).
    common.seq_lens = torch.tensor([10, 8], dtype=torch.int64)
    plan = dsa_v41_module._prepare_tail_window_plan(common, {}, _tail_plan_vllm_config(window=2))
    assert plan is not None
    assert plan["tail_row_idx"].tolist() == [0, 4, 5]
    assert plan["tail_abs_garbage_lo"].tolist() == [0, 3]
    assert plan["tail_abs_garbage_hi"].tolist() == [0, 6]


def test_tail_window_plan_disabled_returns_none(monkeypatch):
    monkeypatch.setattr(dsa_v41_module.envs, "VLLM_ASCEND_ENABLE_TAIL_WINDOW_PREFILL", False)
    common = _tail_plan_common()
    assert dsa_v41_module._prepare_tail_window_plan(common, {}, _tail_plan_vllm_config(window=2)) is None


def test_tail_window_disabled_stays_inert_on_interleaved_batches(monkeypatch):
    monkeypatch.setattr(dsa_v41_module.envs, "VLLM_ASCEND_ENABLE_TAIL_WINDOW_PREFILL", False)
    # A prefill request ahead of decode rows would trip the decode-first
    # assertion if it ran before the disabled early return: the default
    # (tail-window off) pool-less path must stay inert instead of crashing.
    common = _tail_plan_common(
        window_qsl=(0, 4, 5, 6),
        seq_lens=(4, 5, 6),
        prefill_flags=(True, False, False),
    )
    assert dsa_v41_module._prepare_tail_window_plan(
        common, {}, _tail_plan_vllm_config(window=2)
    ) is None


def _paged_win(garbage_bounds):
    """Pool-less tail windows of the gathered rows [6, 7, 8] under bounds.

    The chunk covers absolute [3, 9) with keep 3, so [3, 6) never lands in
    the cache: the tail layers must mask those entries and compact them to
    the row tail; the cut layer (write_kv filled the chunk) keeps them.
    """
    impl = DeepseekV41EagerAttentionImpl.__new__(DeepseekV41EagerAttentionImpl)
    attn = SimpleNamespace(window_size=4)
    q = torch.zeros(3, 1, 8)
    positions = torch.tensor([6, 7, 8], dtype=torch.int64)
    kept_qsl = torch.tensor([0, 3], dtype=torch.int32)
    bounds = None if garbage_bounds is None else garbage_bounds
    return DeepseekV41EagerAttentionImpl._get_window_topk_idxs(
        impl,
        attn,
        q,
        SimpleNamespace(),
        1,
        kept_qsl,
        positions=positions,
        garbage_bounds=bounds,
    )


def test_paged_cut_layer_window_keeps_never_written_chunk_rows():
    out = _paged_win(garbage_bounds=None)
    assert out[:, 0].tolist() == [
        [3, 4, 5, 6],
        [4, 5, 6, 7],
        [5, 6, 7, 8],
    ]


def test_paged_tail_layer_window_masks_never_written_chunk_rows():
    out = _paged_win(
        garbage_bounds=(
            torch.tensor([3], dtype=torch.int32),
            torch.tensor([6], dtype=torch.int32),
        )
    )
    assert out[:, 0].tolist() == [
        [6, -1, -1, -1],
        [6, 7, -1, -1],
        [6, 7, 8, -1],
    ]


def test_tail_window_plan_publishes_to_runner_dict_key(monkeypatch):
    """The DSpark drafter reads the step plan from the runner, which retains
    it from the shared dict's "private_circle_plan" key (model_runner_v1's
    ``get_step_private_circle_plan``). A pool-less plan published under any
    other key is invisible to the drafter and crashes spec decode with a
    context/hidden row mismatch."""
    monkeypatch.setattr(dsa_v41_module.envs, "VLLM_ASCEND_ENABLE_TAIL_WINDOW_PREFILL", True)
    shared = {}
    plan = dsa_v41_module._prepare_tail_window_plan(_tail_plan_common(), shared, _tail_plan_vllm_config(window=2))
    assert plan is not None
    assert shared["private_circle_plan"] is plan


def test_tail_window_plan_publishes_none_to_runner_dict_key(monkeypatch):
    monkeypatch.setattr(dsa_v41_module.envs, "VLLM_ASCEND_ENABLE_TAIL_WINDOW_PREFILL", True)
    shared = {}
    common = _tail_plan_common(window_qsl=(0, 3), seq_lens=(3,), prefill_flags=(True,))
    assert dsa_v41_module._prepare_tail_window_plan(common, shared, _tail_plan_vllm_config(window=4)) is None
    assert shared["private_circle_plan"] is None
