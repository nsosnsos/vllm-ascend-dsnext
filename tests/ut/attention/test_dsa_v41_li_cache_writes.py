# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU checks for which caches the separate-MLA LI rank writes.

``_write_compressed_source`` publishes two planes: the indexer K cache, which
the rank's own select reads, and the long (compressed) KV cache, which only
``_attention`` reads. On the LI rank the latter has no reader -- its paired MLA
rank writes the same rows from the pair transfer -- so the LI rank skips that
quantize+scatter epilog. Pinned here because nothing would fail if the skip
were quietly undone; the cost would just reappear on the LI critical path.
"""

import ast
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[3]
ATTENTION_SOURCE = ROOT / "vllm_ascend/attention/dsa_v41.py"
IMPL_CLASS = "DeepseekV41EagerAttentionImpl"


def _impl_class():
    tree = ast.parse(ATTENTION_SOURCE.read_text())
    return next(
        node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == IMPL_CLASS
    )


def _load_methods(calls, *names):
    """Execute the named methods of the attention impl against stubs.

    ``calls`` is the shared recorder: the stubs here and the layer stubs in
    ``_attn_and_metadata`` append to the same list, so the assertions can
    compare their relative order.
    """
    body = [
        node
        for node in _impl_class().body
        if isinstance(node, ast.FunctionDef) and node.name in names
    ]
    assert len(body) == len(names), f"missing methods: {set(names) - {n.name for n in body}}"
    namespace = {
        # Slots are plain index tensors; the identity mapping is enough to
        # tell the two planes apart in the recorded calls.
        "_slots_for_cache_write": lambda cache_metadata, cache: cache_metadata.slots,
        "scatter_cache_v2": lambda cache, slots, rows: calls.append("scatter_cache_v2"),
        "wait_for_device_metadata": lambda stage, group_id: calls.append("wait_metadata"),
        "DeviceMetadataStage": SimpleNamespace(COMPRESSOR="compressor"),
        "get_cos_and_sin_dsa": lambda positions: ({}, {}),
        "torch": SimpleNamespace(
            uint8=torch.uint8,
            ops=SimpleNamespace(
                _C_ascend=SimpleNamespace(
                    inplace_partial_rotary_mul=lambda *a, **k: calls.append("rope"),
                )
            ),
        ),
    }
    exec(compile(ast.Module(body=body, type_ignores=[]), str(ATTENTION_SOURCE), "exec"), namespace)
    impl = SimpleNamespace(role=SimpleNamespace(compress_ratio=1), calls=calls)
    impl._write_attention_cache = lambda *a, **k: calls.append("kv_compress_epilog")
    for name in names:
        setattr(impl, name, partial(namespace[name], impl))
    return impl


def _attn_and_metadata(calls, num_tokens=4, head_dim=8, nope_head_dim=6):
    """A V4.1 KV-source layer reduced to the attributes the writer touches."""
    latent = torch.zeros(num_tokens, head_dim)
    attn = SimpleNamespace(
        head_dim=head_dim,
        nope_head_dim=nope_head_dim,
        compressor=lambda hidden_states: latent,
        # BF16 plane: the writer's eager scatter branch, which needs no
        # custom_ops registration to be observable on CPU.
        long_kv_cache=SimpleNamespace(kv_cache=[torch.zeros(2, num_tokens, head_dim)]),
        indexer=SimpleNamespace(
            k_cache=SimpleNamespace(kv_cache=[(torch.zeros(2, num_tokens, head_dim),)]),
            update_keys=lambda *a, **k: calls.append("update_keys"),
        ),
        rotary_emb=SimpleNamespace(layername="attn"),
    )
    metadata = SimpleNamespace(
        compressor=SimpleNamespace(
            cache=SimpleNamespace(slots=torch.arange(num_tokens)), state=None
        ),
        indexer=SimpleNamespace(cache=SimpleNamespace(slots=torch.arange(num_tokens))),
    )
    return attn, metadata, num_tokens


def _run(store_long_kv):
    calls: list[str] = []
    impl = _load_methods(calls, "_write_compressed_source", "_store_compressed_kv")
    attn, metadata, num_tokens = _attn_and_metadata(calls)
    hidden = torch.zeros(num_tokens, 16)
    rope = torch.zeros(num_tokens, 1, 1, 2)
    kwargs = {} if store_long_kv is None else {"store_long_kv": store_long_kv}
    out = impl._write_compressed_source(
        attn, hidden, torch.arange(num_tokens), rope, rope, metadata, **kwargs
    )
    return out, calls, num_tokens


def test_li_rank_skips_the_long_kv_epilog_but_still_publishes_index_k():
    out, calls, num_tokens = _run(store_long_kv=False)

    # The indexer K cache is the LI rank's own select input: it must still be
    # written, and before the latent is RoPE'd as long KV.
    assert calls.index("update_keys") < calls.index("rope")
    # The plane with no LI-side reader costs nothing.
    assert "scatter_cache_v2" not in calls
    assert "kv_compress_epilog" not in calls
    # The post-RoPE latent still comes back for the pair transfer.
    assert out.shape == (num_tokens, 8)


@pytest.mark.parametrize("store_long_kv", [True, None])
def test_the_standard_path_keeps_writing_the_long_kv_cache(store_long_kv):
    """``store_long_kv`` defaults to True, so no non-LI caller loses its write."""
    _, calls, _ = _run(store_long_kv=store_long_kv)

    assert "update_keys" in calls
    assert "scatter_cache_v2" in calls


def _store_long_kv_arg(method_name):
    """The ``store_long_kv`` values this method passes to the source writer."""
    method = next(
        node
        for node in _impl_class().body
        if isinstance(node, ast.FunctionDef) and node.name == method_name
    )
    values = []
    for node in ast.walk(method):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "_write_compressed_source"
        ):
            passed = [kw.value for kw in node.keywords if kw.arg == "store_long_kv"]
            values.append(ast.literal_eval(passed[0]) if passed else "default")
    return values


def test_only_the_li_prolog_opts_out_of_the_long_kv_write():
    assert _store_long_kv_arg("_compressor_prolog_separate") == [False]
    # The shared (MLA / non-separate) path owns the plane and keeps the write.
    assert _store_long_kv_arg("forward") == ["default"]
