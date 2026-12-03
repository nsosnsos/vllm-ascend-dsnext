# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU checks for the non-uniform MoE TP split gate and its diagnostics.

Every condition that disables the split does so silently, and the uniform
shard it falls back to only fails much later (V4.1 TP8: 2304 // 8 = 288
leaves 9 MX scale groups, which the MXFP8 pairing reshape cannot halve).
``nonuniform_tp_split_block_reason`` exists to name the blocking condition at
load time, so what is pinned here is that it never disagrees with the
predicates the production path actually branches on.

The helpers are extracted with ``ast`` and run against stubs: vLLM is
unavailable in this environment.
"""

import ast
import itertools
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "vllm_ascend/ops/fused_moe/moe_utils.py"

V41_INTERMEDIATE = 2304


def _load():
    tree = ast.parse(SOURCE.read_text())
    wanted = {
        "is_v41_mxfp4_quant_config",
        "is_v41_mxfp4_pure_tp",
        "split_intermediate_aligned",
        "should_split_intermediate_nonuniform",
        "nonuniform_tp_split_block_reason",
    }
    body = [
        node
        for node in tree.body
        if (isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "TP_INTERMEDIATE_ALIGN" for t in node.targets))
        or (isinstance(node, ast.FunctionDef) and node.name in wanted)
    ]
    namespace: dict = {}
    exec(compile(ast.Module(body=body, type_ignores=[]), str(SOURCE), "exec"), namespace)
    return namespace


@pytest.fixture(scope="module")
def gate():
    return _load()


def _vllm_config(
    model_type="deepseek_v41",
    tp=8,
    ep=False,
    dp=1,
    prefill_cp=1,
    decode_cp=1,
    eplb=False,
):
    return SimpleNamespace(
        parallel_config=SimpleNamespace(
            tensor_parallel_size=tp,
            enable_expert_parallel=ep,
            data_parallel_size=dp,
            prefill_context_parallel_size=prefill_cp,
            decode_context_parallel_size=decode_cp,
            enable_eplb=eplb,
        ),
        model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type=model_type)),
    )


def _quant(weight="W4A8_MXFP", prefix="model.layers.3.mlp.experts"):
    return SimpleNamespace(quant_description={f"{prefix}.weight": weight})


ROUTED_PREFIX = "model.layers.3.mlp.experts"


def _applies(gate, cfg, quant, intermediate, tp, enable_flag, enable_eplb=False):
    """The condition the production call sites actually branch on."""
    return gate["is_v41_mxfp4_pure_tp"](cfg, quant, ROUTED_PREFIX) and gate[
        "should_split_intermediate_nonuniform"
    ](intermediate, tp, enable_flag=enable_flag, enable_eplb=enable_eplb)


@pytest.mark.parametrize(
    "model_type,tp,ep,dp,eplb,weight,intermediate,enable_flag",
    itertools.product(
        ("deepseek_v41", "deepseek_v41_vl"),
        (1, 2, 8),
        (False, True),
        (1, 2),
        (False, True),
        ("W4A8_MXFP", "W8A8_MXFP8"),
        (V41_INTERMEDIATE, 2048),
        (True, False),
    ),
)
def test_reason_is_none_exactly_when_the_split_applies(
    gate, model_type, tp, ep, dp, eplb, weight, intermediate, enable_flag
):
    cfg = _vllm_config(model_type=model_type, tp=tp, ep=ep, dp=dp, eplb=eplb)
    quant = _quant(weight=weight, prefix=ROUTED_PREFIX)
    applies = _applies(gate, cfg, quant, intermediate, tp, enable_flag, enable_eplb=eplb)
    reason = gate["nonuniform_tp_split_block_reason"](
        cfg, quant, ROUTED_PREFIX, intermediate, tp, enable_flag=enable_flag, enable_eplb=eplb
    )
    assert (reason is None) is applies, (
        f"reason={reason!r} but applies={applies} for model_type={model_type} tp={tp} "
        f"ep={ep} dp={dp} eplb={eplb} weight={weight} intermediate={intermediate} "
        f"enable_flag={enable_flag}"
    )


@pytest.mark.parametrize(
    "kwargs,quant_weight,enable_flag,expected",
    [
        ({}, "W4A8_MXFP", False, "enable_nonuniform_tp_split is False"),
        ({"model_type": "deepseek_v41_vl"}, "W4A8_MXFP", True, "not a V4.1 text model"),
        ({"ep": True}, "W4A8_MXFP", True, "drop --enable-expert-parallel"),
        ({"dp": 2}, "W4A8_MXFP", True, "data_parallel_size is 2"),
        ({"decode_cp": 2}, "W4A8_MXFP", True, "context parallel is enabled"),
        ({"eplb": True}, "W4A8_MXFP", True, "EPLB is enabled"),
        ({}, "W8A8_MXFP8", True, "are not MXFP4"),
    ],
)
def test_each_blocking_condition_names_itself(gate, kwargs, quant_weight, enable_flag, expected):
    reason = gate["nonuniform_tp_split_block_reason"](
        _vllm_config(**kwargs),
        _quant(weight=quant_weight, prefix=ROUTED_PREFIX),
        ROUTED_PREFIX,
        V41_INTERMEDIATE,
        8,
        enable_flag=enable_flag,
        enable_eplb=kwargs.get("eplb", False),
    )
    assert reason is not None and expected in reason, reason


def test_an_already_aligned_model_is_reported_as_such_not_as_a_failure(gate):
    # DeepSeek V4: 2048 // 8 = 256 is aligned, so the uniform split is correct.
    reason = gate["nonuniform_tp_split_block_reason"](
        _vllm_config(), _quant(prefix=ROUTED_PREFIX), ROUTED_PREFIX, 2048, 8, enable_flag=True
    )
    assert reason == "uniform shard 256 is already 128-aligned"


def test_the_v41_tp8_case_the_split_exists_for_is_not_blocked(gate):
    cfg, quant = _vllm_config(), _quant(prefix=ROUTED_PREFIX)
    assert (
        gate["nonuniform_tp_split_block_reason"](
            cfg, quant, ROUTED_PREFIX, V41_INTERMEDIATE, 8, enable_flag=True
        )
        is None
    )
    sizes = gate["split_intermediate_aligned"](V41_INTERMEDIATE, 8, gate["TP_INTERMEDIATE_ALIGN"])
    assert sizes == [384, 384, 256, 256, 256, 256, 256, 256]
    # Every shard must leave an even number of 32-element MX scale groups, or
    # the MXFP8 pairing reshape drops one (288 // 32 == 9 is what broke).
    assert all(size % 64 == 0 for size in sizes)
    assert sum(sizes) == V41_INTERMEDIATE
