# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU checks for the opt-in fused V4.1 indexer Q/W prologue.

The production methods are extracted with ``ast`` and executed against stubs:
the kernel package and vLLM are unavailable in this environment, and the point
under test is the operand order and the weight layout handed to the kernel.
"""

import ast
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[3]
INDEXER = ROOT / "vllm_ascend/models/deepseek_v41/indexer.py"

N_HEADS = 4
WIDTH = 128
ROPE_WIDTH = 64
Q_LORA_RANK = 192
DIM = 256
ACL_FORMAT_FRACTAL_NZ = 29


def _load(*names, extra=None):
    """Execute the named Indexer methods plus the module's layout constants."""
    tree = ast.parse(INDEXER.read_text(encoding="utf-8"))
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "DeepseekV41Indexer")
    body = [
        node
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(getattr(t, "id", "").startswith("INDEXER_PROLOGUE_") for t in node.targets)
    ]
    body += [node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name in names]
    namespace = dict(extra or {})
    namespace.setdefault("torch", torch)
    exec(compile(ast.Module(body=body, type_ignores=[]), str(INDEXER), "exec"), namespace)
    return namespace


def test_config_switch_defaults_to_the_per_op_prologue():
    tree = ast.parse((ROOT / "vllm_ascend/ascend_config.py").read_text(encoding="utf-8"))
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "AscendConfig")
    field = next(
        node
        for node in cls.body
        if isinstance(node, ast.AnnAssign) and node.target.id == "enable_fused_indexer_prolog_qw"
    )
    assert ast.literal_eval(field.value) is False


def test_fused_prologue_passes_kernel_operands_in_abi_order(monkeypatch):
    calls = []

    def indexer_prologue_qw(*args, **kwargs):
        calls.append((args, kwargs))
        return "q", "q_scale", "weights"

    def npu_dynamic_mx_quant(value, dst_type):
        assert dst_type is torch.float8_e4m3fn
        # One E8M0 scale per 32 values, as the kernel's pair view expects.
        return (
            torch.zeros(value.shape[0], Q_LORA_RANK, dtype=torch.int8),
            torch.zeros(value.shape[0], Q_LORA_RANK // 32, dtype=torch.int8),
        )

    package = ModuleType("cann_ops_transformer")
    package.__path__ = []
    ops_package = ModuleType("cann_ops_transformer.ops")
    ops_package.__path__ = []
    ds41 = ModuleType("cann_ops_transformer.ops.ds41")
    ds41.indexer_prologue_qw = indexer_prologue_qw
    monkeypatch.setitem(sys.modules, "cann_ops_transformer", package)
    monkeypatch.setitem(sys.modules, "cann_ops_transformer.ops", ops_package)
    monkeypatch.setitem(sys.modules, "cann_ops_transformer.ops.ds41", ds41)
    namespace = _load(
        "_prologue_qw_fused_op",
        extra={
            "indexer_prologue_qw": indexer_prologue_qw,
            "torch_npu": SimpleNamespace(npu_dynamic_mx_quant=npu_dynamic_mx_quant),
        },
    )
    num_tokens = 3
    indexer = SimpleNamespace(
        n_heads=N_HEADS,
        width=WIDTH,
        rope_width=ROPE_WIDTH,
        q_lora_rank=Q_LORA_RANK,
        dim=DIM,
        weights_scale=0.125,
        _prologue_qw_wqb=torch.zeros(N_HEADS * WIDTH, Q_LORA_RANK, dtype=torch.uint8),
        _prologue_qw_ww=torch.zeros(N_HEADS, DIM, dtype=torch.bfloat16),
        _prologue_qw_wqb_scale=torch.zeros(N_HEADS * WIDTH, Q_LORA_RANK // 64, 2, dtype=torch.uint8),
    )
    # cos/sin arrive with the attention layer's trailing singleton dims.
    cos = torch.zeros(num_tokens, 1, 1, ROPE_WIDTH)
    sin = torch.ones(num_tokens, 1, 1, ROPE_WIDTH)
    hidden_states = torch.zeros(num_tokens, DIM)
    qr = torch.zeros(num_tokens, Q_LORA_RANK)

    result = namespace["_prologue_qw_fused_op"](indexer, hidden_states, qr, cos, sin)
    assert result == ("q", "q_scale", "weights")
    assert len(calls) == 1
    args, kwargs = calls[0]

    x, quant_qr, wq_b, weights_proj, qr_scale, wq_b_scale, rope_a, rope_b = args
    assert x.shape == (num_tokens, DIM)
    assert quant_qr.shape == (num_tokens, Q_LORA_RANK) and quant_qr.dtype == torch.uint8
    # Output-major weights and N-major scale pairs.
    assert wq_b.shape == (N_HEADS * WIDTH, Q_LORA_RANK) and wq_b.dtype == torch.uint8
    assert weights_proj.shape == (N_HEADS, DIM)
    assert qr_scale.shape == (num_tokens, Q_LORA_RANK // 64, 2)
    assert wq_b_scale.shape == (N_HEADS * WIDTH, Q_LORA_RANK // 64, 2)
    # The kernel ABI takes sin before cos; swapping them silently rotates
    # the query the wrong way, so pin the order to the caller's tensors.
    assert rope_a.shape == (num_tokens, ROPE_WIDTH) and torch.all(rope_a == 1)
    assert rope_b.shape == (num_tokens, ROPE_WIDTH) and torch.all(rope_b == 0)
    assert kwargs == {"softmax_scale": indexer.weights_scale}


def _prepare_namespace(nz_format=ACL_FORMAT_FRACTAL_NZ):
    return _load(
        "_prepare_prologue_qw_operands",
        extra={
            "ACL_FORMAT_FRACTAL_NZ": ACL_FORMAT_FRACTAL_NZ,
            "torch_npu": SimpleNamespace(get_npu_format=lambda weight: nz_format),
        },
    )


def _quantized_indexer():
    # The shared MXFP8 linear method preserves output-major NZ operands.
    return SimpleNamespace(
        n_heads=N_HEADS,
        width=WIDTH,
        q_lora_rank=Q_LORA_RANK,
        wq_b=SimpleNamespace(
            weight=SimpleNamespace(data=torch.arange(N_HEADS * WIDTH * Q_LORA_RANK, dtype=torch.int8)
                                   .reshape(N_HEADS * WIDTH, Q_LORA_RANK)),
            weight_scale=SimpleNamespace(
                data=torch.zeros(N_HEADS * WIDTH, Q_LORA_RANK // 64, 2, dtype=torch.uint8)
            ),
        ),
        weights_proj=SimpleNamespace(weight=SimpleNamespace(data=torch.zeros(N_HEADS, DIM, dtype=torch.bfloat16))),
        _prologue_qw_fused=False,
    )


def test_weight_preparation_uses_output_major_layout_without_copy():
    namespace = _prepare_namespace()
    indexer = _quantized_indexer()
    original_weight = indexer.wq_b.weight.data

    namespace["_prepare_prologue_qw_operands"](indexer)

    assert indexer.wq_b.weight.data.shape == (N_HEADS * WIDTH, Q_LORA_RANK)
    assert indexer.wq_b.weight.data is original_weight
    assert indexer._prologue_qw_wqb.shape == (N_HEADS * WIDTH, Q_LORA_RANK)
    assert indexer._prologue_qw_wqb_scale.shape == (N_HEADS * WIDTH, Q_LORA_RANK // 64, 2)
    assert indexer._prologue_qw_fused


def test_weight_preparation_rejects_an_unquantized_wq_b():
    namespace = _prepare_namespace()
    indexer = _quantized_indexer()
    del indexer.wq_b.weight_scale

    with pytest.raises(RuntimeError, match="requires a quantized indexer"):
        namespace["_prepare_prologue_qw_operands"](indexer)


def test_weight_preparation_rejects_a_non_nz_weight():
    namespace = _prepare_namespace(nz_format=2)
    with pytest.raises(RuntimeError, match="requires an Nz"):
        namespace["_prepare_prologue_qw_operands"](_quantized_indexer())


def test_weight_preparation_rejects_an_unpaired_q_lora_rank():
    namespace = _prepare_namespace()
    indexer = _quantized_indexer()
    indexer.q_lora_rank = Q_LORA_RANK + 32

    with pytest.raises(RuntimeError, match="divisible by 64"):
        namespace["_prepare_prologue_qw_operands"](indexer)


def test_both_switches_keep_the_indexer_weight_output_major():
    source = (ROOT / "vllm_ascend/quantization/methods/w8a8/w8a8_mxfp8.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    method = next(
        node for cls in ast.walk(tree) if isinstance(cls, ast.ClassDef)
        for node in cls.body
        if isinstance(node, ast.FunctionDef) and node.name == "_keep_indexer_prologue_output_major"
    )
    expression = ast.unparse(method)
    assert "VLLM_ASCEND_ENABLE_INDEXER_PROLOGUE_QW" in expression
    assert "enable_fused_indexer_prolog_qw" in expression
    assert "not get_ascend_config().enable_fused_indexer_prolog_qw" not in expression
