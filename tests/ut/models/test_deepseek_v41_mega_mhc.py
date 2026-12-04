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
    assert kwargs["hc_mult"] == 4
    assert kwargs["hc_post_scale"] == 2.0
    assert kwargs["num_sinkhorn_iters"] == 20
    assert kwargs["rmsnorm_weight"] is norm.weight
    assert kwargs["rmsnorm_eps"] == norm.variance_epsilon
    assert kwargs["y_bf16"] is not None
    assert kwargs["y_fp8"] is None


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
