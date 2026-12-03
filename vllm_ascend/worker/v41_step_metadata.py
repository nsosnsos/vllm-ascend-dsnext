# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Stable bindings for the opt-in V4.1 decode metadata kernels."""

import torch

from vllm_ascend.attention.dsa_v41 import DeepseekV41MetadataBuilder
from vllm_ascend.core.deepseek_v41 import (
    DeepseekV41CompressorStateSpec,
    DeepseekV41FullSpec,
    DeepseekV41IndexerFoldedSpec,
    DeepseekV41IndexerSpec,
    DeepseekV41SWASpec,
    is_v41_draft_swa_spec,
)
from vllm_ascend.ops.triton.v41_step_metadata import (
    STEP_TOKENS,
    bind_builder_metadata,
    bind_input_metadata,
    build_builder_metadata,
    build_input_metadata,
)


class V41StepMetadata:
    """Owned by one runner; bindings expire when its input batch is replaced.

    Builders only resize their tables when source column counts change, which
    requires a new input batch. No graph-owned tensor is replaced by this plan.
    """

    def __init__(self):
        self._input_key = None
        self._input_args = None
        self._input_options = None
        self._builder_key = None
        self._builder_args = None
        self._builder_options = None

    def inputs(self, runner, num_tokens: int) -> bool:
        if num_tokens != STEP_TOKENS:
            return False
        multi = runner.input_batch.block_table
        tables = multi.block_tables
        if not tables or any(t.is_mamba_group or t.dcp_world_size != 1 or t.use_hybrid_blocks for t in tables):
            return False
        private = any(t.is_private_circle_group for t in tables)
        if private and not (
            runner._private_circle_active
            and multi._private_circle_installed_this_step
            and multi.private_circle_allocation_ids_gpu is not None
            and multi.private_circle_blocks_per_allocation > 0
            and multi.private_circle_ring_window_tokens
        ):
            return False
        # The unused allocation argument is never loaded for ordinary tables.
        allocations = multi.private_circle_allocation_ids_gpu if private else runner.num_computed_tokens
        blocks = multi.private_circle_blocks_per_allocation if private else 1
        window = multi.private_circle_ring_window_tokens if private else 1
        flight = multi.private_circle_ring_in_flight_tokens if private else 1
        key = (id(runner.input_batch), id(allocations), blocks, window, flight)
        if key != self._input_key:
            if any(t.block_table.gpu.shape[1] == 0 or not t.block_table.gpu.is_contiguous() for t in tables):
                return False
            self._input_args = (
                runner.num_computed_tokens,
                runner.num_accepted_tokens.gpu,
                runner.positions,
                runner.seq_lens,
                allocations,
                tuple(t.block_table.gpu for t in tables),
                tuple(t.slot_mapping.gpu for t in tables),
            )
            self._input_options = dict(
                private=tuple(t.is_private_circle_group for t in tables),
                block_sizes=tuple(t.physical_block_size for t in tables),
                cols=tuple(t.block_table.gpu.shape[1] for t in tables),
                slot_limits=tuple(
                    t.slot_mapping.gpu.numel() if t.is_private_circle_group else t.max_num_batched_tokens
                    for t in tables
                ),
                blocks_per_alloc=blocks,
                window=window,
                in_flight=flight,
                binding=bind_input_metadata(self._input_args[-2], self._input_args[-1]),
            )
            self._input_key = key
        computed, accepted, *rest = self._input_args
        build_input_metadata(computed, accepted, runner.valid_sampled_token_count_gpu, *rest, **self._input_options)
        if private:
            # Preserve the consume-once allocation installation protocol.
            multi._private_circle_installed_this_step = False
        return True

    def builders(self, runner) -> bool:
        key = (id(runner.input_batch), id(runner.attn_groups))
        if key != self._builder_key:
            selected = []
            for gid, groups in enumerate(runner.attn_groups):
                for group in groups:
                    spec = group.kv_cache_spec
                    if is_v41_draft_swa_spec(spec) or isinstance(spec, DeepseekV41IndexerFoldedSpec):
                        continue
                    builder = group.get_metadata_builder(0)
                    if not isinstance(builder, DeepseekV41MetadataBuilder):
                        return False
                    if isinstance(spec, DeepseekV41SWASpec):
                        kind = 0
                    elif isinstance(spec, (DeepseekV41FullSpec, DeepseekV41IndexerSpec)):
                        kind = 1
                    elif isinstance(spec, DeepseekV41CompressorStateSpec):
                        kind = 2
                    else:
                        return False
                    ratio = getattr(spec, "compress_ratio", 1)
                    if ratio not in (1, 2):
                        return False
                    selected.append((gid, builder, spec, kind, ratio))
            if not selected:
                return False
            multi = runner.input_batch.block_table
            for gid, b, spec, kind, ratio in selected:
                source = multi[gid].block_table.gpu
                if b._block_table is None or b._block_table.shape[1] != source.shape[1]:
                    b._block_table = torch.zeros(
                        (b._seq_lens.shape[0] + 1, source.shape[1]), dtype=source.dtype, device=source.device
                    )
                if b._use_compact_c2_slots and b._compact_slot_mapping_flat is None:
                    b._compact_slot_mapping_flat = torch.full(
                        (b._slot_mapping_flat.shape[0] + 1,), -1, dtype=torch.int64, device=source.device
                    )
            bs = [item[1] for item in selected]
            self._builder_args = (
                runner.positions,
                runner.seq_lens,
                tuple(t.block_table.gpu for t in multi.block_tables),
                tuple(t.slot_mapping.gpu for t in multi.block_tables),
                tuple(b._block_table for b in bs),
                tuple(b._seq_lens for b in bs),
                tuple(b._start_pos for b in bs),
                tuple(b._cache_seq_lens for b in bs),
                tuple(b._cmp_residual for b in bs),
                tuple(b._positions for b in bs),
                tuple(b._slot_mapping_2d for b in bs),
                tuple(b._slot_mapping_flat for b in bs),
                tuple(b._compact_slot_mapping_flat if b._use_compact_c2_slots else b._slot_mapping_flat for b in bs),
            )
            self._builder_options = dict(
                binding=bind_builder_metadata(*self._builder_args[2:]),
                groups=tuple(item[0] for item in selected),
                cols=tuple(b._block_table.shape[1] for b in bs),
                ratios=tuple(item[4] for item in selected),
                kinds=tuple(item[3] for item in selected),
                storage=tuple(item[2].storage_block_size for item in selected),
                flat=tuple(item[2].dtype == torch.uint8 for item in selected),
                compact=tuple(b._use_compact_c2_slots for b in bs),
            )
            self._builder_key = key
        build_builder_metadata(*self._builder_args, **self._builder_options)
        return True
