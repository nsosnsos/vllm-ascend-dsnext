# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU checks for the DSpark draft MoE topology key.

The key must be built exactly like the registry keys in
``setup_moe_comm_method``, which use ``moe_config.ep_size``. vLLM pins that
to 1 when expert parallelism is off, while the EP communication group still
spans the whole TP world -- so reading the group size looked up (E, k, tp)
against a registry holding (E, k, 1) and aborted the draft dummy run with
"No MoE comm methods registered for topology".

``_resolve_draft_moe_topology`` is extracted with ``ast`` and executed
against stubs: vLLM is unavailable in this environment.
"""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "vllm_ascend/ascend_forward_context.py"

TARGET_EXPERTS, TARGET_TOPK = 384, 6
DRAFT_EXPERTS, DRAFT_TOPK = 128, 3
TP_WORLD = 8


def _load(ep_group_world_size=TP_WORLD):
    tree = ast.parse(SOURCE.read_text())
    func = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_resolve_draft_moe_topology"
    )
    namespace = {
        "get_ep_group": lambda: SimpleNamespace(world_size=ep_group_world_size),
        "_DRAFT_MOE_TOPOLOGY_LOGGED": set(),
        "logger": SimpleNamespace(info=lambda *a, **k: None),
        # The signature is annotated and this module has no
        # ``from __future__ import annotations``, so the names are evaluated
        # at def time.
        "VllmConfig": object,
    }
    # The function imports make_moe_topology_key lazily from a module that
    # pulls in vLLM; register the real (pure) implementation under that name.
    import sys
    import types

    module = types.ModuleType("vllm_ascend.ops.fused_moe.moe_comm_method")
    module.make_moe_topology_key = lambda e, k, ep: (int(e), int(k), int(ep))
    for parent in (
        "vllm_ascend",
        "vllm_ascend.ops",
        "vllm_ascend.ops.fused_moe",
    ):
        sys.modules.setdefault(parent, types.ModuleType(parent))
    sys.modules["vllm_ascend.ops.fused_moe.moe_comm_method"] = module

    exec(compile(ast.Module(body=[func], type_ignores=[]), str(SOURCE), "exec"), namespace)
    return namespace["_resolve_draft_moe_topology"]


def _vllm_config(enable_expert_parallel, draft_experts=DRAFT_EXPERTS, draft_topk=DRAFT_TOPK):
    draft_hf = SimpleNamespace(n_routed_experts=draft_experts, num_experts_per_tok=draft_topk)
    return SimpleNamespace(
        parallel_config=SimpleNamespace(enable_expert_parallel=enable_expert_parallel),
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(
                n_routed_experts=TARGET_EXPERTS, num_experts_per_tok=TARGET_TOPK
            )
        ),
        speculative_config=SimpleNamespace(
            draft_model_config=SimpleNamespace(hf_text_config=draft_hf)
        ),
    )


def test_expert_parallel_off_keys_on_ep_size_one_not_the_group_size():
    resolve = _load()
    key, is_secondary = resolve(_vllm_config(enable_expert_parallel=False), True)
    # setup_moe_comm_method registered (128, 3, 1); (128, 3, 8) is what failed.
    assert key == (DRAFT_EXPERTS, DRAFT_TOPK, 1)
    assert is_secondary is True


def test_expert_parallel_on_keys_on_the_ep_world_size():
    resolve = _load()
    key, is_secondary = resolve(_vllm_config(enable_expert_parallel=True), True)
    assert key == (DRAFT_EXPERTS, DRAFT_TOPK, TP_WORLD)
    assert is_secondary is True


@pytest.mark.parametrize("enable_expert_parallel", [False, True])
def test_a_draft_sharing_the_target_topology_stays_on_the_flat_registry(enable_expert_parallel):
    resolve = _load()
    config = _vllm_config(
        enable_expert_parallel=enable_expert_parallel,
        draft_experts=TARGET_EXPERTS,
        draft_topk=TARGET_TOPK,
    )
    assert resolve(config, True) == (None, False)


def test_the_target_model_never_gets_a_topology_key():
    resolve = _load()
    assert resolve(_vllm_config(enable_expert_parallel=False), False) == (None, False)
