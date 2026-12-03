# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU checks for the hoisted compact-row scan of the ratio-2 compressor.

``_compact_to_token_aligned`` spreads the compressor operator's compact
closed-group rows back onto their closing tokens. The per-token row index is a
prefix scan over the step-level ``complete`` mask, so it is identical for every
ratio-2 source layer (V4.1 has three) and the metadata builder publishes it as
``c2_compact_rank`` instead of each layer rescanning. These tests pin both
halves against the pre-hoist formula: the builder's scan, and the consumer's
use of it -- including the clamp that only the consumer can apply.

The consumer was also collapsed from four full-width passes (gather,
zeros_like, where, copy_) to two (gather into the caller's buffer, then mask),
so the equality against the original expression is what guards the rewrite.
"""

import ast
import random
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[3]
COMPRESSOR = ROOT / "vllm_ascend/models/deepseek_v41/compressor.py"
ATTENTION = ROOT / "vllm_ascend/attention/dsa_v41.py"


def _load_spread():
    """Execute the module-level spread helper against a plain torch namespace."""
    tree = ast.parse(COMPRESSOR.read_text())
    fn = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_compact_to_token_aligned"
    )
    namespace = {"torch": torch}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(COMPRESSOR), "exec"), namespace)
    return namespace["_compact_to_token_aligned"]


def _builder_rank(complete: torch.Tensor, num_tokens: int) -> torch.Tensor:
    """Reproduce what build_c2_metadata writes into _c2_compact_rank."""
    rank = torch.zeros(num_tokens, dtype=torch.int64)
    rank.copy_((complete.long().cumsum(0) - 1).clamp_min_(0))
    return rank


def _reference(compact, complete):
    """The pre-hoist, pre-collapse implementation, inlined per layer."""
    rank = complete.long().cumsum(0) - 1
    rank = rank.clamp_(min=0, max=compact.shape[0] - 1)
    gathered = compact[rank]
    return torch.where(complete.unsqueeze(-1), gathered, torch.zeros_like(gathered))


# (num_tokens, closing positions, compact rows emitted)
CASES = [
    # Decode-shaped: every other token closes a group, operator emits exactly
    # the closed rows, so the consumer's clamp can bind.
    (8, [1, 3, 5, 7], 4),
    # Operator pads its output to the token block: the clamp cannot bind and is
    # skipped entirely.
    (8, [1, 3, 5, 7], 8),
    # No group closes in this chunk (a request that starts mid-group).
    (6, [], 3),
    # Only the very last token closes.
    (5, [4], 1),
    # Leading tokens close, trailing ones do not.
    (6, [0, 1], 2),
]


@pytest.mark.parametrize("num_tokens,closing,compact_rows", CASES)
def test_published_rank_reproduces_the_inline_scan(num_tokens, closing, compact_rows):
    width = 4
    complete = torch.zeros(num_tokens, dtype=torch.bool)
    complete[closing] = True
    compact = torch.arange(compact_rows * width, dtype=torch.bfloat16).reshape(compact_rows, width)

    pool = torch.full((num_tokens + 3, width), -7.0, dtype=torch.bfloat16)
    out = pool[:num_tokens]

    spread = _load_spread()
    got = spread(compact, complete, out, _builder_rank(complete, num_tokens))

    assert got is out
    assert torch.equal(got, _reference(compact, complete))
    # The gather writes through the view into the caller's persistent buffer
    # and stops at the token block.
    assert torch.equal(pool[:num_tokens], _reference(compact, complete))
    assert bool((pool[num_tokens:] == -7.0).all())
    # Closing tokens carry their own compact row, in emission order.
    for row, token in enumerate(closing):
        assert torch.equal(out[token], compact[min(row, compact_rows - 1)])
    # Everything else is zeroed; those rows' cache slots are -1.
    kept = set(closing)
    for token in range(num_tokens):
        if token not in kept:
            assert torch.count_nonzero(out[token]) == 0


def test_a_wider_operator_output_is_cast_before_the_gather():
    """An FP32 operator output must still land as BF16, cast on the compact rows.

    ``index_select(out=)`` requires matching dtypes, so the cast cannot be
    dropped; doing it on ``compact`` rather than on the spread rows is also
    strictly less work.
    """
    spread = _load_spread()
    complete = torch.tensor([0, 1, 0, 1], dtype=torch.bool)
    compact = torch.tensor([[1.5, 2.5], [3.5, 4.5]], dtype=torch.float32)
    out = torch.full((4, 2), -7.0, dtype=torch.bfloat16)

    got = spread(compact, complete, out, _builder_rank(complete, 4))

    assert got.dtype == torch.bfloat16
    assert torch.equal(got, _reference(compact, complete).to(torch.bfloat16))


def test_the_collapsed_spread_is_bitwise_identical():
    """Property guard: the rewrite must not move a single bit.

    Gather and select carry no arithmetic, and casting commutes with
    positional indexing, so ``cast(compact)[r]`` and ``cast(compact[r])``
    round once and round the same -- the collapse is a data-movement change,
    not a numerical one. Fuzzed rather than argued, over mixed source/output
    dtypes, magnitudes, mask densities and widths, with the operator's padding
    tail poisoned with inf/NaN. Bit patterns are compared so a NaN carried
    through counts as a match.
    """
    spread = _load_spread()
    rng = random.Random(20261019)
    torch.manual_seed(20261019)
    for _ in range(300):
        num_tokens = rng.randint(1, 37)
        width = rng.choice([1, 2, 8, 512])
        rows = rng.randint(1, num_tokens + 4)
        src_dtype = rng.choice([torch.bfloat16, torch.float32, torch.float16])
        out_dtype = rng.choice([torch.bfloat16, torch.float32])
        complete = torch.rand(num_tokens) < rng.choice([0.0, 0.2, 0.5, 0.9, 1.0])
        compact = (
            torch.randn(rows, width, dtype=torch.float32)
            .mul_(rng.choice([1.0, 1e-4, 1e4]))
            .to(src_dtype)
        )
        if rows > 1 and rng.random() < 0.3:
            compact[-1] = rng.choice([float("inf"), float("nan"), -float("inf")])

        got = spread(
            compact,
            complete,
            torch.empty(num_tokens, width, dtype=out_dtype),
            _builder_rank(complete, num_tokens),
        )
        want = _reference(compact, complete).to(out_dtype)
        bits = torch.int32 if out_dtype == torch.float32 else torch.int16
        assert torch.equal(got.view(bits), want.view(bits)), (
            num_tokens, width, rows, src_dtype, out_dtype
        )


def test_empty_compact_zeroes_the_whole_block():
    spread = _load_spread()
    complete = torch.zeros(4, dtype=torch.bool)
    out = torch.full((4, 3), 5.0)
    got = spread(torch.zeros(0, 3), complete, out, _builder_rank(complete, 4))
    assert torch.count_nonzero(got) == 0


def test_rank_shorter_than_the_token_block_is_rejected():
    """A stale/mis-sliced rank must fail loudly rather than gather garbage."""
    spread = _load_spread()
    complete = torch.zeros(4, dtype=torch.bool)
    short_rank = torch.zeros(3, dtype=torch.int64)
    with pytest.raises(ValueError, match="does not cover the token block"):
        spread(torch.zeros(2, 3), complete, torch.zeros(4, 3), short_rank)


def _calls(source: Path, name: str, *, kind=ast.FunctionDef):
    """Attribute/plain call names appearing anywhere inside a named node."""
    tree = ast.parse(source.read_text())
    node = next(
        n for n in ast.walk(tree) if isinstance(n, kind) and getattr(n, "name", None) == name
    )
    names = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call):
            func = sub.func
            if isinstance(func, ast.Attribute):
                names.add(func.attr)
            elif isinstance(func, ast.Name):
                names.add(func.id)
    return names


def test_the_consumer_no_longer_scans():
    """The per-layer path must gather only -- the scan belongs to the builder."""
    calls = _calls(COMPRESSOR, "_compact_to_token_aligned")
    assert "cumsum" not in calls
    assert "index_select" in calls
    # clamp_max stays: only this call site knows how many rows were emitted.
    assert "clamp_max" in calls
    assert "clamp_" not in calls


def test_the_spread_costs_two_full_width_passes():
    """Gather into the caller's buffer, then mask -- no temporaries.

    ``zeros_like``/``where``/``copy_`` each walked the whole [T, head_dim]
    block; folding them into an ``out=`` gather plus an in-place mask halves
    the traffic. ``masked_fill_`` rather than a multiply, so a padding row
    carrying inf cannot become NaN.
    """
    calls = _calls(COMPRESSOR, "_compact_to_token_aligned")
    assert "masked_fill_" in calls
    for gone in ("zeros_like", "where", "copy_", "mul_"):
        assert gone not in calls, f"{gone} reintroduces a full-width pass"
    # zero_() survives only on the degenerate early return.
    assert "zero_" in calls


def test_pool_projected_passes_the_published_rank():
    source = COMPRESSOR.read_text()
    tree = ast.parse(source)
    fn = next(
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef) and n.name == "pool_projected"
    )
    spread_calls = [
        n
        for n in ast.walk(fn)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id == "_compact_to_token_aligned"
    ]
    assert len(spread_calls) == 1
    assert len(spread_calls[0].args) == 4, "rank must be passed, not recomputed"
    assert "c2_compact_rank" in ast.unparse(spread_calls[0].args[3])


def test_the_builder_owns_the_scan_and_publishes_it():
    source = ATTENTION.read_text()
    # The scan is written into a persistent, address-stable builder buffer
    # (metadata read from inside an ACLGraph must not point at a per-step
    # temporary), with the index dtype the gather already consumed.
    assert "torch.zeros(max_tokens, dtype=torch.int64, device=device)" in source
    assert "if is_compressor_state" in source
    # ...inside the step-level compressor metadata task...
    calls = _calls(ATTENTION, "build_c2_metadata")
    assert "cumsum" in calls
    assert "clamp_min_" in calls
    # ...and reaches the layer through the metadata contract.
    assert "c2_compact_rank: torch.Tensor | None = None" in source
    assert "c2_compact_rank=c2_compact_rank," in source
