# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Two launches for proven single-request, six-token V4.1 decode metadata.

The caller owns routing and stable buffers. No device value is inspected by
Python on the NPU path. Stable pointer tables avoid tuple-valued runtime
arguments, which are unsupported by deployed Triton-Ascend 3.2 launchers.
"""

import torch
from vllm.triton_utils import tl, triton

STEP_TOKENS = 6
TABLE_TILE = 128
BUILDER_POINTERS = 9


@triton.jit
def _i32_pointer(binding, offset):
    return tl.load(binding + offset).to(tl.pointer_type(tl.int32))


@triton.jit
def _i64_pointer(binding, offset):
    return tl.load(binding + offset).to(tl.pointer_type(tl.int64))


def bind_input_metadata(tables, slots):
    """Bind once; the plan retains every tensor referenced by these addresses."""
    return torch.tensor(
        [t.data_ptr() for pair in zip(tables, slots) for t in pair], dtype=torch.int64, device=tables[0].device
    )


def bind_builder_metadata(source_tables, source_slots, *outputs):
    if len(outputs) != BUILDER_POINTERS:
        raise ValueError("V4.1 builder binding requires nine destination planes")
    pointers = [t.data_ptr() for pair in zip(source_tables, source_slots) for t in pair]
    pointers.extend(t.data_ptr() for record in zip(*outputs) for t in record)
    return torch.tensor(pointers, dtype=torch.int64, device=source_tables[0].device)


@triton.jit
def _write_input_group(
    binding,
    allocations,
    end,
    row,
    pos,
    g: tl.constexpr,
    is_private: tl.constexpr,
    block_size: tl.constexpr,
    num_cols: tl.constexpr,
    slot_limit: tl.constexpr,
    BLOCKS_PER_ALLOC: tl.constexpr,
    WINDOW: tl.constexpr,
    IN_FLIGHT: tl.constexpr,
    TOKENS: tl.constexpr,
    TILE: tl.constexpr,
):
    table = _i32_pointer(binding, 2 * g)
    slots = _i32_pointer(binding, 2 * g + 1)
    if is_private:
        alloc = tl.load(allocations).to(tl.int64)
        base = 1 + alloc * BLOCKS_PER_ALLOC
        first = tl.maximum((end - WINDOW) // block_size, 0)
        last = tl.maximum((end + IN_FLIGHT - 1) // block_size + 1, 1)
        for offset in range(0, num_cols, TILE):
            col = offset + tl.arange(0, TILE)
            value = tl.where((col >= first) & (col < last), base + col % BLOCKS_PER_ALLOC, 0)
            tl.store(table + col, value, col < num_cols)
        slot = (base + (pos // block_size) % BLOCKS_PER_ALLOC) * block_size
        slot += pos % block_size
    else:
        page = pos // block_size
        block = tl.load(table + page, (row < TOKENS) & (page < num_cols), other=0)
        slot = block.to(tl.int64) * block_size + pos % block_size
    tl.store(slots + row, slot, row < TOKENS)
    # Tile from zero: deployed Ascend lowering requires zero-offset loop
    # views. Mask the six live entries instead of starting the loop at six.
    for offset in range(0, slot_limit, TILE):
        tail = offset + tl.arange(0, TILE)
        tl.store(slots + tail, -1, (tail >= TOKENS) & (tail < slot_limit))


@triton.jit
def _v41_input_metadata_kernel(
    computed,
    accepted,
    valid_count,
    positions,
    seq_lens,
    allocations,
    binding,
    PRIVATE: tl.constexpr,
    BLOCK_SIZES: tl.constexpr,
    COLS: tl.constexpr,
    SLOT_LIMITS: tl.constexpr,
    BLOCKS_PER_ALLOC: tl.constexpr,
    WINDOW: tl.constexpr,
    IN_FLIGHT: tl.constexpr,
    TOKENS: tl.constexpr,
    TILE: tl.constexpr,
):
    count = tl.load(valid_count).to(tl.int64)
    start = tl.load(computed).to(tl.int64) + count
    end = start + TOKENS
    tl.store(computed, start)
    tl.store(accepted, count)
    tl.store(seq_lens, end)
    row = tl.arange(0, 8)
    pos = start + row
    tl.store(positions + row, pos, row < TOKENS)
    for g in tl.static_range(len(PRIVATE)):
        _write_input_group(
            binding,
            allocations,
            end,
            row,
            pos,
            g,
            PRIVATE.value[g],
            BLOCK_SIZES.value[g],
            COLS.value[g],
            SLOT_LIMITS.value[g],
            BLOCKS_PER_ALLOC,
            WINDOW,
            IN_FLIGHT,
            TOKENS,
            TILE,
        )


def build_input_metadata(
    computed,
    accepted,
    valid_count,
    positions,
    seq_lens,
    allocations,
    tables,
    slots,
    *,
    private,
    block_sizes,
    cols,
    slot_limits,
    blocks_per_alloc,
    window,
    in_flight,
    binding=None,
):
    """Advance once and write runner inputs, including legacy slot padding."""
    if computed.device.type == "cpu":
        computed[:1].add_(valid_count)
        accepted[:1].copy_(valid_count)
        positions[:STEP_TOKENS].copy_(computed[:1].long() + torch.arange(STEP_TOKENS))
        seq_lens[:1].copy_(computed[:1] + STEP_TOKENS)
        pos = positions[:STEP_TOKENS]
        for g, (table, slot) in enumerate(zip(tables, slots)):
            size = block_sizes[g]
            if private[g]:
                col = torch.arange(cols[g], dtype=torch.int64)
                first = torch.div(seq_lens[:1].long() - window, size, rounding_mode="floor").clamp_min(0)
                last = ((seq_lens[:1].long() + in_flight - 1) // size + 1).clamp_min(1)
                base = 1 + allocations[:1] * blocks_per_alloc
                table[0].copy_(torch.where((col >= first) & (col < last), base + col % blocks_per_alloc, 0))
                values = (base + (pos // size) % blocks_per_alloc) * size + pos % size
            else:
                page = pos // size
                block = torch.where(page < cols[g], table[0, page.clamp_max(cols[g] - 1)].long(), 0)
                values = block * size + pos % size
            slot[:STEP_TOKENS].copy_(values)
            slot[STEP_TOKENS : slot_limits[g]].fill_(-1)
        return
    if binding is None:
        binding = bind_input_metadata(tables, slots)
    _v41_input_metadata_kernel[(1,)](
        computed,
        accepted,
        valid_count,
        positions,
        seq_lens,
        allocations,
        binding,
        PRIVATE=private,
        BLOCK_SIZES=block_sizes,
        COLS=cols,
        SLOT_LIMITS=slot_limits,
        BLOCKS_PER_ALLOC=blocks_per_alloc,
        WINDOW=window,
        IN_FLIGHT=in_flight,
        TOKENS=STEP_TOKENS,
        TILE=TABLE_TILE,
    )


@triton.jit
def _write_builder_group(
    binding,
    end,
    row,
    pos,
    b: tl.constexpr,
    SOURCE_GROUPS: tl.constexpr,
    POINTERS_PER_BUILDER: tl.constexpr,
    group: tl.constexpr,
    num_cols: tl.constexpr,
    ratio: tl.constexpr,
    kind: tl.constexpr,
    storage: tl.constexpr,
    flat: tl.constexpr,
    compact: tl.constexpr,
    TOKENS: tl.constexpr,
    TILE: tl.constexpr,
):
    base = 2 * SOURCE_GROUPS + POINTERS_PER_BUILDER * b
    source_table = _i32_pointer(binding, 2 * group)
    source_slot = _i32_pointer(binding, 2 * group + 1)
    table = _i32_pointer(binding, base)
    tl.store(_i32_pointer(binding, base + 1), end)
    tl.store(_i32_pointer(binding, base + 2), end - TOKENS)
    tl.store(_i32_pointer(binding, base + 3), end // ratio if kind == 1 else end)
    if kind == 1 and ratio == 2:
        tl.store(_i32_pointer(binding, base + 4), end % 2)
    if kind == 0:
        tl.store(_i64_pointer(binding, base + 5) + row, pos, row < TOKENS)
    for offset in range(0, num_cols, TILE):
        col = offset + tl.arange(0, TILE)
        value = tl.load(source_table + col, col < num_cols, other=0)
        tl.store(table + col, value, col < num_cols)
    if kind != 2:
        if compact:
            # Three completed rows, one capacity pad, one scatter sink.
            start = end - TOKENS
            column = tl.arange(0, 2)
            pair = tl.load(source_slot + 2 * row[:, None] + column[None, :], row[:, None] < 3, other=-1).to(tl.int64)
            # Read a contiguous six-slot tile, then select within registers.
            # Strided dynamic loads emit an unavailable indirect-load dialect
            # in the deployed A5 compiler.
            raw = tl.sum(tl.where(column[None, :] == 1 - start % 2, pair, 0), axis=1)
            value = tl.where((raw >= 0) & ((raw + 1) % 2 == 0), raw // 2, -1)
            tl.store(_i64_pointer(binding, base + 8) + row, tl.where(row < 3, value, -1), row < 5)
        else:
            raw = tl.load(source_slot + row, row < TOKENS, other=-1).to(tl.int64)
            if kind == 1:
                valid = (raw >= 0) & ((raw + 1) % ratio == 0)
                raw = tl.where(valid, raw // ratio, -1)
                if ratio == 2:
                    raw = tl.where(pos % 2 == 1, raw, -1)
            valid = raw >= 0
            mapping = _i32_pointer(binding, base + 6)
            column = tl.arange(0, 2)
            value = tl.where(column[None, :] == 0, (raw // storage)[:, None], (raw % storage)[:, None])
            # One contiguous [T, 2] store avoids offset-one strided views,
            # which deployed Ascend lowering rejects for indirect pointers.
            tl.store(
                mapping + 2 * row[:, None] + column[None, :], tl.where(valid[:, None], value, -1), row[:, None] < TOKENS
            )
            if flat:
                tl.store(_i32_pointer(binding, base + 7) + row, tl.where(valid, raw, -1), row < TOKENS)


@triton.jit
def _v41_builder_metadata_kernel(
    positions,
    seq_lens,
    binding,
    SOURCE_GROUPS: tl.constexpr,
    POINTERS_PER_BUILDER: tl.constexpr,
    GROUPS: tl.constexpr,
    COLS: tl.constexpr,
    RATIOS: tl.constexpr,
    KINDS: tl.constexpr,
    STORAGE: tl.constexpr,
    FLAT: tl.constexpr,
    COMPACT: tl.constexpr,
    TOKENS: tl.constexpr,
    TILE: tl.constexpr,
):
    # Kinds: 0=SWA, 1=compressed KV/index, 2=compressor state.
    end = tl.load(seq_lens).to(tl.int64)
    row = tl.arange(0, 8)
    pos = tl.load(positions + row, row < TOKENS, other=0)
    for b in tl.static_range(len(GROUPS)):
        _write_builder_group(
            binding,
            end,
            row,
            pos,
            b,
            SOURCE_GROUPS,
            POINTERS_PER_BUILDER,
            GROUPS.value[b],
            COLS.value[b],
            RATIOS.value[b],
            KINDS.value[b],
            STORAGE.value[b],
            FLAT.value[b],
            COMPACT.value[b],
            TOKENS,
            TILE,
        )


def build_builder_metadata(
    positions,
    seq_lens,
    source_tables,
    source_slots,
    tables,
    lengths,
    starts,
    cache_lengths,
    residuals,
    output_positions,
    slots_2d,
    slots_flat,
    compact_slots,
    *,
    groups,
    cols,
    ratios,
    kinds,
    storage,
    flat,
    compact,
    binding=None,
):
    """Write all target builders in one launch, leaving metadata tasks intact."""
    if positions.device.type == "cpu":
        for b, table in enumerate(tables):
            table[0].copy_(source_tables[groups[b]][0])
            lengths[b][:1].copy_(seq_lens[:1])
            starts[b][:1].copy_(seq_lens[:1] - STEP_TOKENS)
            cache_lengths[b][:1].copy_(seq_lens[:1] // (ratios[b] if kinds[b] == 1 else 1))
            if kinds[b] == 1 and ratios[b] == 2:
                residuals[b][:1].copy_(seq_lens[:1] % 2)
            if kinds[b] == 0:
                output_positions[b][:STEP_TOKENS].copy_(positions[:STEP_TOKENS])
            if kinds[b] == 2:
                continue
            raw = source_slots[groups[b]][:STEP_TOKENS].long()
            if kinds[b] == 1:
                raw = torch.where((raw >= 0) & ((raw + 1) % ratios[b] == 0), raw // ratios[b], -1)
            if compact[b]:
                # Completion order does not depend on physical slot validity.
                completed = positions[:STEP_TOKENS] % 2 == 1
                compact_slots[b][:5].fill_(-1)
                compact_slots[b][:3].copy_(raw[completed])
            else:
                valid = raw >= 0
                if kinds[b] == 1 and ratios[b] == 2:
                    valid &= positions[:STEP_TOKENS] % 2 == 1
                slots_2d[b][:STEP_TOKENS, 0].copy_(torch.where(valid, raw // storage[b], -1))
                slots_2d[b][:STEP_TOKENS, 1].copy_(torch.where(valid, raw % storage[b], -1))
                if flat[b]:
                    slots_flat[b][:STEP_TOKENS].copy_(torch.where(valid, raw, -1))
        return
    if binding is None:
        binding = bind_builder_metadata(
            source_tables,
            source_slots,
            tables,
            lengths,
            starts,
            cache_lengths,
            residuals,
            output_positions,
            slots_2d,
            slots_flat,
            compact_slots,
        )
    _v41_builder_metadata_kernel[(1,)](
        positions,
        seq_lens,
        binding,
        SOURCE_GROUPS=len(source_tables),
        POINTERS_PER_BUILDER=BUILDER_POINTERS,
        GROUPS=groups,
        COLS=cols,
        RATIOS=ratios,
        KINDS=kinds,
        STORAGE=storage,
        FLAT=flat,
        COMPACT=compact,
        TOKENS=STEP_TOKENS,
        TILE=TABLE_TILE,
    )
