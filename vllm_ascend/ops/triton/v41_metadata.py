# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Direct C2 construction for a proven single-request six-token decode."""

import torch
from vllm.triton_utils import tl, triton

C2_DECODE_TOKENS = 6
C2_DECODE_COMPACT_ROWS = 4


@triton.jit
def _build_c2_decode_metadata_kernel(
    positions,
    block_table,
    ring,
    complete,
    ranks,
    source_positions,
    full_cos,
    full_sin,
    source_cos,
    source_sin,
    COMPACT: tl.constexpr,
    HAS_ROPE: tl.constexpr,
    ROPE_DIM: tl.constexpr,
    COS_STRIDE: tl.constexpr,
    SIN_STRIDE: tl.constexpr,
    COS_INNER_STRIDE: tl.constexpr,
    SIN_INNER_STRIDE: tl.constexpr,
    ROPE_BLOCK: tl.constexpr,
    NUM_TOKENS: tl.constexpr,
    COMPACT_ROWS: tl.constexpr,
):
    start = tl.load(positions).to(tl.int64)
    block = tl.load(block_table)
    row = tl.arange(0, 8)
    ring_value = tl.where(
        row == 0, tl.maximum(start, 0), tl.where(row == 1, NUM_TOKENS, tl.where(row == 4, block, 0))
    )
    tl.store(ring + row, ring_value, row < 5)
    is_complete = (start + row) % 2 == 1
    rank = tl.maximum((row + start % 2 + 1) // 2 - 1, 0)
    tl.store(complete + row, is_complete, row < NUM_TOKENS)
    tl.store(ranks + row, rank, row < NUM_TOKENS)
    if COMPACT:
        # Three complete rows, one capacity pad and one scatter sink. Write
        # the pad and sink too: a preceding fallback may have used them.
        source = tl.where(row < 3, start // 2 * 2 + row * 2, 0)
        tl.store(source_positions + row, source, row < COMPACT_ROWS + 1)
        rope_rows = COMPACT_ROWS
    else:
        source = tl.where(is_complete, start + row - 1, 0)
        tl.store(source_positions + row, source, row < NUM_TOKENS)
        rope_rows = NUM_TOKENS
    if HAS_ROPE:
        dim = tl.arange(0, ROPE_BLOCK)
        valid = (row[:, None] < rope_rows) & (dim[None, :] < ROPE_DIM)
        cos = tl.load(full_cos + source[:, None] * COS_STRIDE + dim[None, :] * COS_INNER_STRIDE, mask=valid, other=0)
        sin = tl.load(full_sin + source[:, None] * SIN_STRIDE + dim[None, :] * SIN_INNER_STRIDE, mask=valid, other=0)
        offset = row[:, None] * ROPE_DIM + dim[None, :]
        tl.store(source_cos + offset, cos, valid)
        tl.store(source_sin + offset, sin, valid)


def build_c2_decode_metadata(
    positions: torch.Tensor,
    block_table: torch.Tensor,
    ring: torch.Tensor,
    complete: torch.Tensor,
    ranks: torch.Tensor,
    source_positions: torch.Tensor,
    *,
    compact: bool,
    full_cos: torch.Tensor | None = None,
    full_sin: torch.Tensor | None = None,
    source_cos: torch.Tensor | None = None,
    source_sin: torch.Tensor | None = None,
) -> None:
    """Write stable outputs; the caller proves six nonnegative S+i positions.

    No start position or parity is read back to the host. CPU execution is
    kept for exact formula/fallback tests; the NPU path is one kernel launch,
    including RoPE gathering when its source tables are available.
    """
    has_rope = full_cos is not None and full_sin is not None
    if positions.device.type == "cpu":
        row = torch.arange(C2_DECODE_TOKENS, device=positions.device)
        start = positions[:1]
        is_complete = (start + row).remainder(2) == 1
        ring[0].copy_(start[0].clamp_min(0))
        ring[1].fill_(C2_DECODE_TOKENS)
        ring[2:4].zero_()
        ring[4].copy_(block_table[0, 0])
        complete[:C2_DECODE_TOKENS].copy_(is_complete)
        ranks[:C2_DECODE_TOKENS].copy_(((row + start.remainder(2) + 1) // 2 - 1).clamp_min(0))
        if compact:
            source_positions[: C2_DECODE_COMPACT_ROWS + 1].zero_()
            source_positions[:3].copy_(start // 2 * 2 + row[:3] * 2)
            rope_rows = C2_DECODE_COMPACT_ROWS
        else:
            source_positions[:C2_DECODE_TOKENS].copy_(torch.where(is_complete, start + row - 1, 0))
            rope_rows = C2_DECODE_TOKENS
        if has_rope:
            index = source_positions[:rope_rows]
            torch.index_select(full_cos, 0, index, out=source_cos[:rope_rows])
            torch.index_select(full_sin, 0, index, out=source_sin[:rope_rows])
        return
    rope_dim = full_cos.shape[-1] if has_rope else 1
    _build_c2_decode_metadata_kernel[(1,)](
        positions,
        block_table,
        ring,
        complete,
        ranks,
        source_positions,
        full_cos,
        full_sin,
        source_cos,
        source_sin,
        COMPACT=compact,
        HAS_ROPE=has_rope,
        ROPE_DIM=rope_dim,
        COS_STRIDE=full_cos.stride(0) if has_rope else 0,
        SIN_STRIDE=full_sin.stride(0) if has_rope else 0,
        COS_INNER_STRIDE=full_cos.stride(-1) if has_rope else 0,
        SIN_INNER_STRIDE=full_sin.stride(-1) if has_rope else 0,
        ROPE_BLOCK=triton.next_power_of_2(rope_dim),
        NUM_TOKENS=C2_DECODE_TOKENS,
        COMPACT_ROWS=C2_DECODE_COMPACT_ROWS,
    )
