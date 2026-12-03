# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check that V4.1 postprocesses both QLI and QSLI selection."""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

INDEXER_SOURCE = Path(__file__).resolve().parents[3] / "vllm_ascend/models/deepseek_v41/indexer.py"


@pytest.mark.parametrize("uses_candidate_filter,compress_ratio", [(False, 1), (False, 2), (True, 1)])
@pytest.mark.parametrize("low_latency_tp", [False, True])
def test_indexer_selection_postprocesses_operator_output(uses_candidate_filter, compress_ratio, low_latency_tp):
    tree = ast.parse(INDEXER_SOURCE.read_text())
    cls = next(
        node for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "DeepseekV41Indexer"
    )
    method = next(
        node for node in cls.body
        if isinstance(node, ast.FunctionDef) and node.name == "select_quantized"
    )

    # Keep the operator output distinct from the postprocessor output so a
    # direct return cannot silently bypass the visibility/sorting helper.
    selected = torch.tensor([[5, -1, 2], [3, 1, -1]], dtype=torch.int32).unsqueeze(1)
    positions = torch.tensor([2, 3], dtype=torch.int64)
    postprocessed = torch.tensor(
        [[2, -1, -1], [1, 3, -1]] if compress_ratio == 1 else [[-1, -1, -1], [1, -1, -1]],
        dtype=torch.int32,
    )
    candidate_indices = torch.tensor([[[0]], [[1]]], dtype=torch.int32)
    candidate_lengths = torch.ones((2, 1), dtype=torch.int32)
    calls = []

    def qli(**kwargs):
        calls.append("qli")
        return selected, None, candidate_indices, candidate_lengths

    def qsli(**kwargs):
        calls.append("qsli")
        return selected, None

    def postprocess(indices, query_positions, ratio):
        calls.append("postprocess")
        torch.testing.assert_close(indices, selected.squeeze(1))
        assert query_positions is positions
        assert ratio == compress_ratio
        return postprocessed

    namespace = {
        "torch": torch,
        "quant_lightning_indexer": qli,
        "quant_sparse_lightning_indexer": qsli,
        "prepare_indexer_indices": postprocess,
        "wait_for_device_metadata": lambda *args: None,
        "DeviceMetadataStage": SimpleNamespace(INDEXER=object()),
        "MXFP4_VALUES_PER_BYTE": 2,
        "MXFP4_SCALE_PAIR_SIZE": 64,
        "MXFP4_SCALE_PAIR_GROUPS": 2,
    }
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(INDEXER_SOURCE), "exec"), namespace)

    indexer = SimpleNamespace(
        index_topk=3,
        n_heads=1,
        width=128,
        compress_ratio=compress_ratio,
        _low_latency_tp=low_latency_tp,
        _validate_selection=lambda *args, **kwargs: (2, 1, 1),
    )
    metadata = SimpleNamespace(
        query_start_loc=torch.tensor([0, 2]),
        cache_seq_lens=torch.tensor([8]),
        cmp_residual=None,
        block_table=torch.zeros((1, 1), dtype=torch.int32),
        qli_metadata=None,
        qsli_metadata=object(),
    )
    output, returned_candidates, returned_lengths = namespace["select_quantized"](
        indexer,
        torch.zeros((2, 1, 64), dtype=torch.uint8),
        torch.zeros((2, 4), dtype=torch.uint8),
        torch.ones((2, 1)),
        positions,
        (torch.zeros((1, 1, 1, 64)), torch.zeros((1, 1, 1, 4))),
        metadata,
        is_candidate_source=not uses_candidate_filter,
        uses_candidate_filter=uses_candidate_filter,
        candidate_topk_blocks=1,
        candidate_block_size=1,
        candidate_indices=candidate_indices if uses_candidate_filter else None,
        candidate_lengths=candidate_lengths if uses_candidate_filter else None,
        source_cache_folded=torch.zeros((1, 1, 1, 64)) if uses_candidate_filter else None,
    )

    expected_calls = ["qsli" if uses_candidate_filter else "qli"]
    if not low_latency_tp:
        expected_calls.append("postprocess")
    assert calls == expected_calls
    assert output.shape == (2, 3)
    if low_latency_tp:
        torch.testing.assert_close(output, selected.squeeze(1))
    else:
        assert output is postprocessed
    assert returned_candidates is candidate_indices
    assert returned_lengths is candidate_lengths
