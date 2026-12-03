# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU checks for the separate-MLA pair-exchange primitive selection.

``pair_exchange`` is extracted with ``ast`` and executed against a recording
``dist`` stub: vLLM is unavailable here, and what matters is which collective
each role issues, with which peer and tag.
"""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "vllm_ascend/distributed/separate_mla.py"

MLA_GLOBAL_RANK = 4
LI_GLOBAL_RANK = 5


def _load(state):
    """Execute ``pair_exchange`` plus the tag table against stubbed globals."""
    tree = ast.parse(SOURCE.read_text())
    cls = next(
        node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "SeparateMLAComm"
    )
    body = [
        node
        for node in tree.body
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "_PAYLOAD_TAGS" for t in node.targets)
    ]
    body += [node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "pair_exchange"]
    calls = []
    namespace = {
        "torch": torch,
        "dist": SimpleNamespace(
            broadcast=lambda buf, src, group: calls.append(("broadcast", src, group, None)),
            send=lambda buf, group, group_dst, tag: calls.append(("send", group_dst, group, tag)),
            recv=lambda buf, group, group_src, tag: calls.append(("recv", group_src, group, tag)),
        ),
        "get_separate_mla_state": lambda: state,
    }
    exec(compile(ast.Module(body=body, type_ignores=[]), str(SOURCE), "exec"), namespace)
    return namespace["pair_exchange"], calls


def _comm(is_mla_rank, calls_buf=None):
    """A SeparateMLAComm stand-in with the pair-local peer already resolved."""
    buffer = torch.zeros(8, 4)
    return SimpleNamespace(
        _pair_group="pair",
        # Group rank 0 is the MLA rank, 1 is the LI rank, so the peer is the other.
        _peer_group_rank=1 if is_mla_rank else 0,
        _static_buffer=lambda kind, layer_idx, device: buffer,
    )


def _state(is_mla_rank):
    return SimpleNamespace(
        is_mla_rank=is_mla_rank,
        global_rank=MLA_GLOBAL_RANK if is_mla_rank else LI_GLOBAL_RANK,
        peer_rank=LI_GLOBAL_RANK if is_mla_rank else MLA_GLOBAL_RANK,
    )


@pytest.mark.parametrize("kind,payload", [("kv", 0), ("indices", 1)])
def test_decode_uses_point_to_point_with_a_per_payload_tag(kind, payload):
    layer_idx = 3
    expected_tag = layer_idx * 2 + payload

    exchange, mla_calls = _load(_state(True))
    exchange(_comm(True), kind=kind, layer_idx=layer_idx, device=None, is_prefill=False)
    exchange, li_calls = _load(_state(False))
    exchange(_comm(False), kind=kind, layer_idx=layer_idx, device=None, is_prefill=False)

    # The MLA rank receives from the LI rank and vice versa, on matching tags.
    assert mla_calls == [("recv", 1, "pair", expected_tag)]
    assert li_calls == [("send", 0, "pair", expected_tag)]


def test_decode_tags_are_unique_per_layer_and_payload():
    tags = set()
    for layer_idx in range(4):
        for kind in ("kv", "indices"):
            exchange, calls = _load(_state(True))
            exchange(_comm(True), kind=kind, layer_idx=layer_idx, device=None, is_prefill=False)
            tags.add(calls[0][3])
    assert len(tags) == 8


@pytest.mark.parametrize("is_mla_rank", [True, False])
def test_prefill_broadcasts_from_the_li_rank_on_both_roles(is_mla_rank):
    exchange, calls = _load(_state(is_mla_rank))
    exchange(_comm(is_mla_rank), kind="kv", layer_idx=2, device=None, is_prefill=True)

    # Both roles must name the same source: the LI rank's global rank.
    assert calls == [("broadcast", LI_GLOBAL_RANK, "pair", None)]


def test_an_untagged_payload_is_rejected_on_the_decode_path():
    exchange, _ = _load(_state(True))
    with pytest.raises(ValueError, match="no tag for kind"):
        exchange(_comm(True), kind="latent", layer_idx=0, device=None, is_prefill=False)


def test_the_returned_buffer_is_the_static_one():
    comm = _comm(True)
    expected = comm._static_buffer("kv", 0, None)
    exchange, _ = _load(_state(True))
    returned = exchange(comm, kind="kv", layer_idx=0, device=None, is_prefill=False)
    assert returned is expected
