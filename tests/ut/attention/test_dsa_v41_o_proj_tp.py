# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU numerical checks for replicated FA and group-sharded O projections."""

import __future__

import ast
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[3]


@pytest.mark.parametrize(
    "enabled,ep,tp,expected",
    [(True, True, 4, True), (True, False, 4, False), (True, True, 1, False), (False, True, 4, False)],
)
def test_shared_expert_replication_requires_ep_and_tp(enabled, ep, tp, expected):
    path = ROOT / "vllm_ascend/ascend_config.py"
    tree = ast.parse(path.read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "AscendConfig")
    method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "derive_and_validate")
    assignment = next(
        node
        for node in method.body
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Attribute) and target.attr == "enable_shared_expert_dp" for target in node.targets
        )
    )
    config = SimpleNamespace(enable_shared_expert_dp=enabled)
    namespace = {
        "self": config,
        "vc": SimpleNamespace(parallel_config=SimpleNamespace(enable_expert_parallel=ep, tensor_parallel_size=tp)),
    }
    exec(compile(ast.Module(body=[assignment], type_ignores=[]), str(path), "exec"), namespace)
    assert config.enable_shared_expert_dp is expected


@pytest.fixture
def tp_ops():
    # These tensor helpers have no vLLM/NPU dependency. Load them directly so
    # numerical regression checks also work without the plugin entry points.
    path = ROOT / "vllm_ascend/attention/o_proj_tp.py"
    spec = importlib.util.spec_from_file_location("o_proj_tp", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("tp_size", [2, 4, 8])
@pytest.mark.parametrize("num_tokens", [1, 5])
def test_group_sharded_projection_matches_full_projection(tp_ops, tp_size, num_tokens):
    torch.manual_seed(0)
    heads, groups, head_dim, rank_dim, hidden_dim = 32, 8, 4, 3, 7
    tp_ops.validate_o_proj_tp_layout(heads, groups, tp_size)
    attention = torch.randn(num_tokens, heads, head_dim, dtype=torch.float64)
    wo_a = torch.randn(groups, heads * head_dim // groups, rank_dim, dtype=torch.float64)
    wo_b = torch.randn(groups * rank_dim, hidden_dim, dtype=torch.float64)
    full_a = torch.einsum("tgd,gdr->tgr", attention.reshape(num_tokens, groups, -1), wo_a)
    expected = full_a.flatten(1) @ wo_b
    partials = []
    for tp_rank in range(tp_size):
        local = tp_ops.select_o_proj_heads(attention, num_heads=heads, tp_size=tp_size, tp_rank=tp_rank)
        group_start = tp_rank * groups // tp_size
        group_end = (tp_rank + 1) * groups // tp_size
        local_a = torch.einsum(
            "tgd,gdr->tgr", local.reshape(num_tokens, groups // tp_size, -1), wo_a[group_start:group_end]
        )
        partials.append(local_a.flatten(1) @ wo_b[group_start * rank_dim : group_end * rank_dim])
    # The row-parallel O-B collective sums exactly these contributions.
    torch.testing.assert_close(torch.stack(partials).sum(0), expected)


@pytest.mark.parametrize("heads,groups,tp", [(32, 8, 1), (30, 8, 2), (32, 8, 16), (32, 0, 2)])
def test_rejects_incompatible_group_partitions(tp_ops, heads, groups, tp):
    with pytest.raises(ValueError, match="low_latency_tp"):
        tp_ops.validate_o_proj_tp_layout(heads, groups, tp)


@pytest.mark.parametrize(
    "shape,tp_size,tp_rank", [((1, 4, 2), 2, 0), ((1, 8), 2, 0), ((1, 8, 2), 3, 0), ((1, 8, 2), 2, 2)]
)
def test_rejects_partial_or_invalid_fa_output(tp_ops, shape, tp_size, tp_rank):
    with pytest.raises(ValueError):
        tp_ops.select_o_proj_heads(torch.empty(shape), num_heads=8, tp_size=tp_size, tp_rank=tp_rank)


@pytest.mark.parametrize("enabled", [False, True])
def test_projection_boundary_selects_heads_before_graph_padding(tp_ops, enabled):
    # Execute the production boundary with a CPU projection stub, isolating
    # the FA-to-O handoff from unavailable CANN/vLLM imports.
    path = ROOT / "vllm_ascend/attention/dsa_v41.py"
    tree = ast.parse(path.read_text())
    cls = next(
        node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "DeepseekV41EagerAttentionImpl"
    )
    method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "_project_output")
    namespace = {
        "get_tp_group": lambda: SimpleNamespace(world_size=2, rank_in_group=1),
        "select_o_proj_heads": tp_ops.select_o_proj_heads,
        "separate_mla_enable": lambda: False,
    }
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"), namespace)
    calls = []

    def project(local, output):
        calls.append(local.clone())
        output.copy_(local.flatten(1).sum(1, keepdim=True))

    impl = SimpleNamespace(_forward_o_proj=project)
    attn = SimpleNamespace(
        o_proj_tp_only=enabled, n_heads=8, dsa_attn=SimpleNamespace(dsa_attn=SimpleNamespace(impl=impl))
    )
    attention = torch.arange(16.0).reshape(1, 8, 2)
    projected = torch.full((3, 1), float("nan"))
    result = namespace["_project_output"](None, attn, attention, torch.empty(3, 1), projected=projected)
    assert result is projected
    assert len(calls) == 1
    expected_heads = attention[:, 4:] if enabled else attention
    torch.testing.assert_close(calls[0][:1], expected_heads)
    assert calls[0].is_contiguous()
    assert torch.count_nonzero(calls[0][1:]) == 0
    assert torch.count_nonzero(result[1:]) == 0


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("tp_size", [2, 4])
def test_projection_initialization_keeps_o_weights_sharded(tp_ops, enabled, tp_size):
    path = ROOT / "vllm_ascend/models/deepseek_v4/model.py"
    tree = ast.parse(path.read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "DeepseekV4Attention")
    method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "__init__")
    # The standalone method has no enclosing class cell for super().
    method.body[0] = ast.copy_location(ast.parse("nn.Module.__init__(self)").body[0], method.body[0])
    projections = {}

    def linear(kind):
        def create(input_size, output_size, **kwargs):
            projections[kwargs["prefix"].rsplit(".", 1)[-1]] = (kind, input_size, output_size, kwargs)
            return SimpleNamespace()

        return create

    class ProjectionsInitialized(Exception):
        pass

    def stop_before_cache_creation(**kwargs):
        raise ProjectionsInitialized

    # Compile the production initializer, replacing only framework layers and
    # stopping once all projections exist; no cache/operator dependency needed.
    namespace = {
        "get_tensor_model_parallel_world_size": lambda: tp_size,
        "get_ascend_config": lambda: SimpleNamespace(low_latency_tp=enabled),
        "extract_dsv4_layer_index": lambda *args: 0,
        "enable_dsa_cp": lambda: False,
        "validate_o_proj_tp_layout": tp_ops.validate_o_proj_tp_layout,
        "nn": torch.nn,
        "torch": torch,
        "ReplicatedLinear": linear("replicated"),
        "ColumnParallelLinear": linear("column"),
        "RowParallelLinear": linear("row"),
        "RMSNorm": lambda *args, **kwargs: None,
        "get_dsv4_compress_ratio": lambda *args: 0,
        "ComplexExpRotaryEmbedding": stop_before_cache_creation,
    }
    code = compile(
        ast.Module(body=[method], type_ignores=[]), str(path), "exec", flags=__future__.annotations.compiler_flag
    )
    exec(code, namespace)
    attn = type("ProjectionAttention", (torch.nn.Module,), {"supports_o_proj_tp_only": True})()
    config = SimpleNamespace(
        hidden_size=16,
        num_attention_heads=8,
        q_lora_rank=4,
        o_lora_rank=3,
        head_dim=4,
        qk_rope_head_dim=2,
        o_groups=4,
        sliding_window=128,
        rms_norm_eps=1e-6,
        rope_theta=10000,
        rope_parameters={"factor": 1, "beta_fast": 32, "beta_slow": 1},
    )
    with pytest.raises(ProjectionsInitialized):
        namespace["__init__"](attn, SimpleNamespace(), config, prefix="model.layers.0.self_attn")
    assert attn.n_local_heads == (8 if enabled else 8 // tp_size)
    assert attn.n_local_groups == 4 // tp_size
    assert attn.attn_sink.shape == ((8,) if enabled else (8 // tp_size,))
    assert projections["wq_a"][:3] == ("replicated", 16, 4)
    assert projections["wq_b"][:3] == ("replicated" if enabled else "column", 4, 32)
    assert projections["wkv"][:3] == ("replicated", 16, 4)
    assert projections["wo_a"][:3] == ("column", 8, 12)
    assert projections["wo_b"][:3] == ("row", 12, 16)
    assert projections["wo_b"][3].get("reduce_results", True)


@pytest.mark.parametrize(
    "parallel_overrides,ascend_overrides,finegrained_overrides",
    [
        ({"tensor_parallel_size": 1}, {}, {}),
        ({"data_parallel_size": 2}, {}, {}),
        ({"prefill_context_parallel_size": 2}, {}, {}),
        ({"decode_context_parallel_size": 2}, {}, {}),
        ({}, {"enable_dsa_cp": True}, {}),
        ({}, {}, {"oproj_tensor_parallel_size": 2}),
        ({}, {}, {"olora_tensor_parallel_size": 2}),
    ],
)
def test_config_rejects_incompatible_parallel_domains(parallel_overrides, ascend_overrides, finegrained_overrides):
    path = ROOT / "vllm_ascend/ascend_config.py"
    tree = ast.parse(path.read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "AscendConfig")
    method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "derive_and_validate")
    namespace = {}
    code = compile(
        ast.Module(body=[method], type_ignores=[]), str(path), "exec", flags=__future__.annotations.compiler_flag
    )
    exec(code, namespace)
    parallel = dict(
        tensor_parallel_size=8, data_parallel_size=1, prefill_context_parallel_size=1, decode_context_parallel_size=1
    )
    parallel.update(parallel_overrides)
    finegrained = dict(oproj_tensor_parallel_size=0, olora_tensor_parallel_size=0)
    finegrained.update(finegrained_overrides)
    config = dict(low_latency_tp=True, enable_dsa_cp=False, finegrained_tp_config=SimpleNamespace(**finegrained))
    config.update(ascend_overrides)
    with pytest.raises(ValueError, match="low_latency_tp"):
        namespace["derive_and_validate"](
            SimpleNamespace(**config), SimpleNamespace(parallel_config=SimpleNamespace(**parallel))
        )


@pytest.mark.parametrize("has_long_context", [False, True])
def test_projection_boundary_separate_mla_uses_half_domain_on_compressed_layers(tp_ops, has_long_context):
    # TP=4: compressed layers slice heads on the MLA domain (size 2, rank 1);
    # window-only layers keep the standard TP slice (size 4, rank 2).
    path = ROOT / "vllm_ascend/attention/dsa_v41.py"
    tree = ast.parse(path.read_text())
    cls = next(
        node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "DeepseekV41EagerAttentionImpl"
    )
    method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "_project_output")
    namespace = {
        "get_tp_group": lambda: SimpleNamespace(world_size=4, rank_in_group=2),
        "select_o_proj_heads": tp_ops.select_o_proj_heads,
        "separate_mla_enable": lambda: True,
        "_get_separate_mla_state": lambda: SimpleNamespace(mla_tp_size=2, mla_tp_rank=1),
    }
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"), namespace)
    calls = []
    impl = SimpleNamespace(_forward_o_proj=lambda local, output: calls.append(local.clone()))
    attn = SimpleNamespace(o_proj_tp_only=True, n_heads=8, dsa_attn=SimpleNamespace(dsa_attn=SimpleNamespace(impl=impl)))
    owner = SimpleNamespace(role=SimpleNamespace(has_long_context=has_long_context))
    attention = torch.arange(16.0).reshape(1, 8, 2)
    namespace["_project_output"](owner, attn, attention, torch.empty(1, 1), projected=torch.empty(1, 1))
    expected_heads = attention[:, 4:8] if has_long_context else attention[:, 4:6]
    torch.testing.assert_close(calls[0], expected_heads)


def test_separate_mla_o_proj_shards_only_inside_scope():
    # The model declares compressed layers explicitly while building wo_a/wo_b;
    # nothing is inferred from prefixes or the (temporarily zeroed) hf_config.
    import contextlib

    path = ROOT / "vllm_ascend/ops/linear_op.py"
    tree = ast.parse(path.read_text())
    nodes = [
        node
        for node in tree.body
        if (isinstance(node, ast.FunctionDef) and node.name in {"separate_mla_o_proj_scope", "_is_separate_mla_attn_layer"})
        or (isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "_SEPARATE_MLA_O_PROJ_SCOPE" for t in node.targets))
    ]
    namespace = {"contextmanager": contextlib.contextmanager}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    match = namespace["_is_separate_mla_attn_layer"]
    scope = namespace["separate_mla_o_proj_scope"]

    prefix = "language_model.model.layers.2.self_attn"
    assert not match(f"{prefix}.wo_a")
    with scope(True):
        assert match(f"{prefix}.wo_a") and match(f"{prefix}.wo_b")
        assert not match(f"{prefix}.wq_b") and not match(f"{prefix}.wkv")
        with scope(False):  # window/draft layers built inside stay standard TP
            assert not match(f"{prefix}.wo_a")
        assert match(f"{prefix}.wo_a")
    assert not match(f"{prefix}.wo_b")
