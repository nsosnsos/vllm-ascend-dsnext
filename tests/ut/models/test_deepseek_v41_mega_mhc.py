# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the DeepSeek V4.1 DeepGEMM MegaMHC adapter."""

import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from vllm_ascend.ops.mega_mhc_v41 import MegaMHCLazyPost, mega_mhc_post_pre_norm


def _inputs():
    tokens, routes, hidden = 3, 4, 1024
    lazy = MegaMHCLazyPost(
        residual=torch.randn(tokens, routes, hidden, dtype=torch.bfloat16),
        post_mix=torch.randn(tokens, routes, 1, dtype=torch.float32),
        comb_res_mix=torch.randn(tokens, routes, routes, dtype=torch.float32),
        pre_mix=torch.randn(tokens, routes, 1, dtype=torch.float32),
    )
    return torch.randn(tokens, hidden, dtype=torch.bfloat16), lazy


def test_v41_mega_mhc_calls_deepgemm_cann_api_and_returns_lazy_state(monkeypatch):
    x, lazy = _inputs()
    norm = SimpleNamespace(
        weight=torch.ones(x.shape[-1], dtype=torch.bfloat16),
        variance_epsilon=1e-6,
        out_scale=1.0,
    )
    hc_fn = torch.randn(24, 4 * x.shape[-1], dtype=torch.float32)
    hc_scale = torch.ones(3, dtype=torch.float32)
    hc_base = torch.zeros(24, dtype=torch.float32)
    api = MagicMock()
    monkeypatch.setitem(sys.modules, "deep_gemm", SimpleNamespace(mega_mhc=api))

    y, next_lazy = mega_mhc_post_pre_norm(
        x=x,
        lazy_post=lazy,
        hc_fn=hc_fn,
        hc_scale=hc_scale,
        hc_base=hc_base,
        hc_mult=4,
        hc_norm_eps=1e-6,
        hc_pre_eps=1e-6,
        hc_post_scale=2.0,
        sinkhorn_eps=1e-6,
        num_sinkhorn_iters=20,
        layer_norm=norm,
    )

    assert y.shape == x.shape
    assert y.dtype == torch.bfloat16
    assert next_lazy.residual.shape == lazy.residual.shape
    assert next_lazy.post_mix.shape == lazy.post_mix.shape
    assert next_lazy.comb_res_mix.shape == lazy.comb_res_mix.shape
    assert next_lazy.pre_mix.shape == lazy.pre_mix.shape
    api.assert_called_once()
    args, kwargs = api.call_args
    assert args[0] is x
    assert args[1] is lazy.residual
    assert args[2] is lazy.pre_mix
    assert args[3] is lazy.post_mix
    assert args[4] is lazy.comb_res_mix
    assert kwargs["fn"] is hc_fn
    assert kwargs["mix_scales"] is hc_scale
    assert kwargs["mix_bases"] is hc_base
    assert kwargs["hc_mult"] == 4
    assert kwargs["hc_norm_eps"] == 1e-6
    assert kwargs["hc_pre_eps"] == 1e-6
    assert kwargs["hc_post_scale"] == 2.0
    assert kwargs["sinkhorn_eps"] == 1e-6
    assert kwargs["num_sinkhorn_iters"] == 20
    assert kwargs["rmsnorm_weight"] is norm.weight
    assert kwargs["rmsnorm_eps"] == norm.variance_epsilon
    assert kwargs["rmsnorm_scale"] == norm.out_scale
    assert kwargs["new_residual"].shape == lazy.residual.shape
    assert kwargs["new_prev_mix"].shape == lazy.pre_mix.shape
    assert kwargs["new_post_mix"].shape == lazy.post_mix.shape
    assert kwargs["new_comb_res_mix"].shape == lazy.comb_res_mix.shape
    assert kwargs["y_bf16"].shape == x.shape
    assert kwargs["y_bf16"].dtype == torch.bfloat16
    assert kwargs["y_fp8"] is None
    assert kwargs["y_gemm_sf"] is None
    assert kwargs["y_routed_sf"] is None
    assert kwargs["y_shared_sf"] is None
    assert kwargs["shared_sf_block_m"] == 0


@pytest.mark.parametrize(
    "field,value",
    [
        ("residual", torch.empty(2, 4, 1024, dtype=torch.bfloat16)),
        ("pre_mix", torch.empty(3, 4, dtype=torch.float32)),
    ],
)
def test_v41_mega_mhc_rejects_incompatible_lazy_state(field, value, monkeypatch):
    x, lazy = _inputs()
    setattr(lazy, field, value)
    norm = SimpleNamespace(
        weight=torch.ones(x.shape[-1], dtype=torch.bfloat16),
        variance_epsilon=1e-6,
        out_scale=1.0,
    )
    monkeypatch.setitem(sys.modules, "deep_gemm", SimpleNamespace(mega_mhc=MagicMock()))
    with pytest.raises(ValueError, match="MegaMHC"):
        mega_mhc_post_pre_norm(
            x=x,
            lazy_post=lazy,
            hc_fn=torch.empty(24, 4096),
            hc_scale=torch.empty(3),
            hc_base=torch.empty(24),
            hc_mult=4,
            hc_norm_eps=1e-6,
            hc_pre_eps=1e-6,
            hc_post_scale=2.0,
            sinkhorn_eps=1e-6,
            num_sinkhorn_iters=20,
            layer_norm=norm,
        )


def test_v41_decoder_fuses_incoming_ffn_post_into_attention_and_ffn_pre(monkeypatch):
    from vllm_ascend.models.deepseek_v41.model import DeepseekV41DecoderLayer

    layer = DeepseekV41DecoderLayer.__new__(DeepseekV41DecoderLayer)
    torch.nn.Module.__init__(layer)
    layer.enable_mega_mhc = True
    # This test deliberately bypasses __init__; stub the norm modules that
    # forward passes into the mocked MegaMHC helper.
    layer.input_layernorm = torch.nn.Identity()
    layer.post_attention_layernorm = torch.nn.Identity()
    layer.hc_mult = 4
    layer.hc_attn_fn = torch.nn.Parameter(torch.empty(24, 4096))
    layer.hc_attn_scale = torch.nn.Parameter(torch.empty(3))
    layer.hc_attn_base = torch.nn.Parameter(torch.empty(24))
    layer.hc_ffn_fn = torch.nn.Parameter(torch.empty(24, 4096))
    layer.hc_ffn_scale = torch.nn.Parameter(torch.empty(3))
    layer.hc_ffn_base = torch.nn.Parameter(torch.empty(24))
    tokens, hidden = 2, 1024
    incoming = MegaMHCLazyPost(
        residual=torch.randn(tokens, 4, hidden, dtype=torch.bfloat16),
        post_mix=torch.randn(tokens, 4, 1),
        comb_res_mix=torch.randn(tokens, 4, 4),
        pre_mix=torch.randn(tokens, 4, 1),
    )
    attn_lazy = MegaMHCLazyPost(
        residual=torch.randn(tokens, 4, hidden, dtype=torch.bfloat16),
        post_mix=torch.randn(tokens, 4, 1),
        comb_res_mix=torch.randn(tokens, 4, 4),
        pre_mix=torch.randn(tokens, 4, 1),
    )
    ffn_lazy = MegaMHCLazyPost(
        residual=torch.randn(tokens, 4, hidden, dtype=torch.bfloat16),
        post_mix=torch.randn(tokens, 4, 1),
        comb_res_mix=torch.randn(tokens, 4, 4),
        pre_mix=torch.randn(tokens, 4, 1),
    )
    attn_input = torch.randn(tokens, hidden, dtype=torch.bfloat16)
    ffn_input = torch.randn(tokens, hidden, dtype=torch.bfloat16)
    attn_output = torch.randn(tokens, hidden, dtype=torch.bfloat16)
    mlp_output = torch.randn(tokens, hidden, dtype=torch.bfloat16)
    layer.self_attn = MagicMock(return_value=attn_output)
    layer.mlp = MagicMock(return_value=mlp_output)
    layer._mega_mhc = MagicMock(side_effect=[(attn_input, attn_lazy), (ffn_input, ffn_lazy)])

    output, next_pre, next_lazy = layer.forward(
        torch.arange(tokens),
        torch.randn(tokens, hidden, dtype=torch.bfloat16),
        incoming.pre_mix.squeeze(-1),
        input_ids=torch.arange(tokens),
        lazy_post=incoming,
    )

    assert output is mlp_output
    assert next_lazy is ffn_lazy
    torch.testing.assert_close(next_pre, ffn_lazy.pre_mix.squeeze(-1))
    assert layer._mega_mhc.call_count == 2
    assert layer._mega_mhc.call_args_list[0].args[0] is not None
    assert layer.self_attn.call_args.args[1] is attn_input
    layer.mlp.assert_called_once()
    mlp_args, mlp_kwargs = layer.mlp.call_args
    assert mlp_args[0] is ffn_input
    torch.testing.assert_close(mlp_kwargs["input_ids"], torch.arange(tokens))


class _ToyRMSNorm(torch.nn.Module):
    """Small CPU RMSNorm used by the fusion-order equivalence test."""

    def __init__(self, hidden_size):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.linspace(0.8, 1.2, hidden_size), requires_grad=False)
        self.variance_epsilon = 1e-6
        self.out_scale = 1.0

    def forward(self, x):
        x_fp32 = x.float()
        y = x_fp32 * torch.rsqrt(x_fp32.square().mean(dim=-1, keepdim=True) + self.variance_epsilon)
        return (y * self.weight).to(x.dtype)


def _toy_hc_pre(x, pre_mix):
    """Deterministic HC-Pre oracle with nontrivial pre/post/comb coefficients."""
    x_fp32 = x.float()
    route_signal = x_fp32.mean(dim=-1)
    post = torch.sigmoid(route_signal * 0.1)
    pre = torch.softmax(route_signal * 0.1, dim=-1)
    routes = x.shape[1]
    eye = torch.eye(routes, dtype=torch.float32, device=x.device).expand(x.shape[0], -1, -1)
    comb = eye + torch.tanh(route_signal.unsqueeze(-1) - route_signal.unsqueeze(-2)) * 0.01
    y = torch.sum(pre_mix.float().unsqueeze(-1) * x_fp32, dim=1)
    return y.to(x.dtype), post, comb, pre


def _toy_hc_post(x, residual, post, comb):
    mixed_residual = torch.einsum("tij,tjh->tih", comb.float(), residual.float())
    return (mixed_residual + post.float().unsqueeze(-1) * x.float().unsqueeze(1)).to(residual.dtype)


def _toy_pre_mix(x, pre_mix):
    return torch.sum(pre_mix.float().unsqueeze(-1) * x.float(), dim=1).to(x.dtype)


def _make_toy_decoder_layer(layer_idx, enable_mega_mhc, coeff_records):
    from vllm_ascend.models.deepseek_v41.model import DeepseekV41DecoderLayer

    routes, hidden = 4, 16
    layer = DeepseekV41DecoderLayer.__new__(DeepseekV41DecoderLayer)
    torch.nn.Module.__init__(layer)
    layer.enable_mega_mhc = enable_mega_mhc
    layer.hc_mult = routes
    layer.input_layernorm = _ToyRMSNorm(hidden)
    layer.post_attention_layernorm = _ToyRMSNorm(hidden)
    # The real parameter values are irrelevant to the toy HC oracle; distinct
    # objects let the test verify that attention and FFN use their own weights.
    layer.hc_attn_fn = torch.nn.Parameter(torch.full((1,), float(layer_idx + 1)), requires_grad=False)
    layer.hc_attn_scale = torch.nn.Parameter(torch.full((1,), 0.5), requires_grad=False)
    layer.hc_attn_base = torch.nn.Parameter(torch.full((1,), 0.1), requires_grad=False)
    layer.hc_ffn_fn = torch.nn.Parameter(torch.full((1,), float(layer_idx + 11)), requires_grad=False)
    layer.hc_ffn_scale = torch.nn.Parameter(torch.full((1,), 0.7), requires_grad=False)
    layer.hc_ffn_base = torch.nn.Parameter(torch.full((1,), 0.2), requires_grad=False)

    def hc_pre(x, pre_mix, hc_fn, hc_scale, hc_base):
        y, post, comb, pre = _toy_hc_pre(x, pre_mix)
        # Record every coefficient set in execution order.  This makes the
        # test sensitive to swapping attention/FFN HC parameters or stages.
        coeff_records.append(
            {
                "fn": hc_fn,
                "scale": hc_scale,
                "base": hc_base,
                "input": x.clone(),
                "pre_mix_in": pre_mix.clone(),
                "post": post.clone(),
                "comb": comb.clone(),
                "pre": pre.clone(),
            }
        )
        return y, post, comb, pre

    def hc_post(x, residual, post, comb):
        return _toy_hc_post(x, residual, post, comb)

    layer.hc_pre = hc_pre
    layer.hc_post = hc_post
    layer.hc_pre_mix = _toy_pre_mix
    layer.self_attn = lambda positions, x, scaling=None: (x * 0.75 + (layer_idx + 1) * 0.125).to(x.dtype)
    layer.mlp = lambda x, input_ids=None: (x * 1.25 - (layer_idx + 1) * 0.0625).to(x.dtype)

    def fused_post_pre_norm(x, lazy_post, hc_fn, hc_scale, hc_base, layer_norm):
        # CPU semantic oracle for the exact operation order implemented by
        # MegaMHC: incoming HC-Post -> current HC-Pre -> current RMSNorm.
        residual = hc_post(
            x,
            lazy_post.residual,
            lazy_post.post_mix.squeeze(-1),
            lazy_post.comb_res_mix,
        )
        y, post, comb, pre = hc_pre(
            residual,
            lazy_post.pre_mix.squeeze(-1),
            hc_fn,
            hc_scale,
            hc_base,
        )
        y = layer_norm(y)
        return y, MegaMHCLazyPost(
            residual=residual,
            post_mix=post.unsqueeze(-1),
            comb_res_mix=comb,
            pre_mix=pre.unsqueeze(-1),
        )

    layer._mega_mhc = fused_post_pre_norm
    return layer


def test_v41_mega_mhc_fusion_matches_unfused_coefficients_hidden_and_logits():
    """Compare two-layer unfused execution with the delayed-Post fusion schedule.

    This CPU test is a semantic/order oracle, not a substitute for executing
    the DeepGEMM CANN kernel on Ascend.  It checks every HC coefficient set,
    the deferred Post state, final hidden state, and a deterministic logits
    projection.
    """
    torch.manual_seed(20261211)
    tokens, routes, hidden, vocab = 2, 4, 16, 23
    initial_hidden = torch.randn(tokens, routes, hidden, dtype=torch.bfloat16)
    initial_pre_mix = torch.softmax(torch.randn(tokens, routes), dim=-1)

    unfused_coeffs = []
    fused_coeffs = []
    unfused_layers = [_make_toy_decoder_layer(i, False, unfused_coeffs) for i in range(2)]
    fused_layers = [_make_toy_decoder_layer(i, True, fused_coeffs) for i in range(2)]

    # Unfused reference: each layer eagerly performs both HC-Post operations.
    hidden_states = initial_hidden
    pre_mix = initial_pre_mix
    for layer in unfused_layers:
        residual = hidden_states
        x, attn_post, attn_comb, attn_pre = layer.hc_pre(
            hidden_states, pre_mix, layer.hc_attn_fn, layer.hc_attn_scale, layer.hc_attn_base
        )
        x = layer.input_layernorm(x)
        x = layer.self_attn(torch.arange(tokens), x)
        residual = layer.hc_post(x, residual, attn_post, attn_comb)
        x, ffn_post, ffn_comb, ffn_pre = layer.hc_pre(
            residual, attn_pre, layer.hc_ffn_fn, layer.hc_ffn_scale, layer.hc_ffn_base
        )
        x = layer.post_attention_layernorm(x)
        x = layer.mlp(x, input_ids=torch.arange(tokens))
        hidden_states = layer.hc_post(x, residual, ffn_post, ffn_comb)
        pre_mix = ffn_pre

    unfused_post_hidden = hidden_states
    unfused_hidden = _toy_pre_mix(unfused_post_hidden, pre_mix)

    # Fused reference: first attention HC-Pre remains explicit; all subsequent
    # Post/Pre/Norm triplets are represented by the MegaMHC lazy-state helper.
    hidden_states = initial_hidden
    pre_mix = initial_pre_mix
    lazy_post = None
    last_layer = None
    for layer in fused_layers:
        last_layer = layer
        if lazy_post is None:
            residual = hidden_states
            x, attn_post, attn_comb, attn_pre = layer.hc_pre(
                hidden_states, pre_mix, layer.hc_attn_fn, layer.hc_attn_scale, layer.hc_attn_base
            )
            x = layer.input_layernorm(x)
            attn_lazy = MegaMHCLazyPost(
                residual=residual,
                post_mix=attn_post.unsqueeze(-1),
                comb_res_mix=attn_comb,
                pre_mix=attn_pre.unsqueeze(-1),
            )
        else:
            x, attn_lazy = layer._mega_mhc(
                hidden_states,
                lazy_post,
                layer.hc_attn_fn,
                layer.hc_attn_scale,
                layer.hc_attn_base,
                layer.input_layernorm,
            )
        attn_output = layer.self_attn(torch.arange(tokens), x)
        ffn_input, lazy_post = layer._mega_mhc(
            attn_output,
            attn_lazy,
            layer.hc_ffn_fn,
            layer.hc_ffn_scale,
            layer.hc_ffn_base,
            layer.post_attention_layernorm,
        )
        hidden_states = layer.mlp(ffn_input, input_ids=torch.arange(tokens))
        pre_mix = lazy_post.pre_mix.squeeze(-1)

    assert last_layer is not None and lazy_post is not None
    # Flush the last delayed FFN Post exactly once, then apply the model's
    # terminal HC pre-mix collapse.
    fused_post = last_layer.hc_post(
        hidden_states,
        lazy_post.residual,
        lazy_post.post_mix.squeeze(-1),
        lazy_post.comb_res_mix,
    )
    fused_hidden = _toy_pre_mix(fused_post, lazy_post.pre_mix.squeeze(-1))

    assert len(unfused_coeffs) == len(fused_coeffs) == 4
    for expected, actual in zip(unfused_coeffs, fused_coeffs):
        torch.testing.assert_close(actual["fn"], expected["fn"], rtol=0, atol=0)
        torch.testing.assert_close(actual["scale"], expected["scale"], rtol=0, atol=0)
        torch.testing.assert_close(actual["base"], expected["base"], rtol=0, atol=0)
        torch.testing.assert_close(actual["input"], expected["input"], rtol=0, atol=0)
        torch.testing.assert_close(actual["pre_mix_in"], expected["pre_mix_in"], rtol=0, atol=0)
        torch.testing.assert_close(actual["post"], expected["post"], rtol=0, atol=0)
        torch.testing.assert_close(actual["comb"], expected["comb"], rtol=0, atol=0)
        torch.testing.assert_close(actual["pre"], expected["pre"], rtol=0, atol=0)

    torch.testing.assert_close(fused_post, unfused_post_hidden, rtol=0, atol=0)
    torch.testing.assert_close(fused_hidden, unfused_hidden, rtol=0, atol=0)

    logits_weight = torch.randn(vocab, hidden, dtype=torch.float32)
    unfused_logits = torch.nn.functional.linear(unfused_hidden.float(), logits_weight)
    fused_logits = torch.nn.functional.linear(fused_hidden.float(), logits_weight)
    torch.testing.assert_close(fused_logits, unfused_logits, rtol=0, atol=0)


@pytest.mark.parametrize("tokens", [16, 32])
def test_v41_mega_mhc_custom_op_compile_npu_graph_capture_replay(tokens):
    """Exercise real MegaMHC through Dynamo and NPU graph capture/replay.

    This is intentionally an Ascend integration test: FakeTensor only covers
    tracing metadata, while this test checks real output allocations and
    DeepGEMM writes during graph capture and replay.
    """
    if not hasattr(torch, "npu") or not torch.npu.is_available():
        pytest.skip("MegaMHC graph replay test requires an available Ascend NPU")
    pytest.importorskip("deep_gemm")
    if not hasattr(torch.npu, "NPUGraph") or not hasattr(torch.npu, "graph"):
        pytest.skip("This torch_npu build does not expose NPUGraph capture APIs")

    from vllm_ascend.ops.mega_mhc_v41 import _mega_mhc_custom_op

    device = torch.device("npu")
    routes, hidden = 4, 1024

    def make_inputs(seed):
        generator = torch.Generator(device="cpu").manual_seed(seed)

        def randn(shape, dtype):
            return torch.randn(shape, generator=generator, dtype=dtype).to(device)

        return (
            randn((tokens, hidden), torch.bfloat16),
            randn((tokens, routes, hidden), torch.bfloat16),
            torch.softmax(randn((tokens, routes, 1), torch.float32), dim=1),
            randn((tokens, routes, 1), torch.float32),
            randn((tokens, routes, routes), torch.float32),
            randn((24, routes * hidden), torch.float32),
            torch.ones((3,), device=device, dtype=torch.float32),
            torch.zeros((24,), device=device, dtype=torch.float32),
            torch.ones((hidden,), device=device, dtype=torch.bfloat16),
            4,
            1e-6,
            1e-6,
            2.0,
            1e-6,
            20,
            1e-6,
            1.0,
        )

    def assert_output_contract(outputs, inputs):
        x, residual, prev_mix = inputs[:3]
        expected_device = x.device
        assert len(outputs) == 5
        expected_shapes = (
            x.shape,
            residual.shape,
            prev_mix.shape,
            inputs[3].shape,
            inputs[4].shape,
        )
        for output, shape in zip(outputs, expected_shapes):
            assert output.shape == shape
            assert output.device == expected_device
        assert outputs[0].dtype == torch.bfloat16
        assert outputs[1].dtype == residual.dtype
        assert outputs[2].dtype == prev_mix.dtype
        assert outputs[3].dtype == inputs[3].dtype
        assert outputs[4].dtype == inputs[4].dtype
        input_ptrs = {tensor.data_ptr() for tensor in inputs if isinstance(tensor, torch.Tensor)}
        output_ptrs = [tensor.data_ptr() for tensor in outputs]
        assert len(set(output_ptrs)) == len(output_ptrs), "MegaMHC output buffers must not alias each other"
        assert not (input_ptrs & set(output_ptrs)), "MegaMHC outputs must not alias input buffers"

    static_inputs = make_inputs(20261211)
    compiled_op = torch.compile(_mega_mhc_custom_op, fullgraph=True)

    # Compile and warm up before capture. The eager reference is also a real
    # DeepGEMM invocation, not a mocked custom-op implementation.
    warmup_outputs = compiled_op(*static_inputs)
    torch.npu.synchronize()
    assert_output_contract(warmup_outputs, static_inputs)

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        captured_outputs = compiled_op(*static_inputs)
    torch.npu.synchronize()

    assert_output_contract(captured_outputs, static_inputs)
    captured_ptrs = tuple(output.data_ptr() for output in captured_outputs)
    assert len(set(captured_ptrs)) == 5

    # Change every tensor input after capture. A correct graph replay must use
    # the updated static input addresses and keep its captured output storage.
    updated_inputs = make_inputs(20261212)
    for static_tensor, updated_tensor in zip(static_inputs[:9], updated_inputs[:9]):
        static_tensor.copy_(updated_tensor)
    torch.npu.synchronize()

    expected_outputs = _mega_mhc_custom_op(*static_inputs)
    torch.npu.synchronize()
    graph.replay()
    torch.npu.synchronize()

    assert tuple(output.data_ptr() for output in captured_outputs) == captured_ptrs
    for actual, expected in zip(captured_outputs, expected_outputs):
        torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)

    # Replay more than once to catch use-after-free or allocator reuse of
    # output buffers after the first graph launch.
    for _ in range(2):
        graph.replay()
        torch.npu.synchronize()
        assert tuple(output.data_ptr() for output in captured_outputs) == captured_ptrs
        for actual, expected in zip(captured_outputs, expected_outputs):
            torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)
