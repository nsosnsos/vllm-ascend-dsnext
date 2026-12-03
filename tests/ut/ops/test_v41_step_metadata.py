# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Standalone CPU checks: pytest --noconftest -q <this file>.

Execute both the CPU wrappers and the actual kernel bodies with an eager TL
adapter. This checks arithmetic/masked stores, not Ascend compilation or streams.
"""

import ast
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "vllm_ascend/ops/triton/v41_step_metadata.py"


class Pointer:
    def __init__(self, data, offset=0):
        self.data = data.view(-1)
        self.offset = offset

    def __add__(self, offset):
        return Pointer(self.data, self.offset + offset)


class EagerTL:
    constexpr = object
    int64 = torch.int64
    static_range = range
    arange = staticmethod(torch.arange)
    where = staticmethod(torch.where)
    sum = staticmethod(torch.sum)

    @staticmethod
    def maximum(a, b):
        return torch.maximum(torch.as_tensor(a), torch.as_tensor(b))

    @staticmethod
    def load(pointer, mask=True, other=0):
        offset, mask = torch.broadcast_tensors(torch.as_tensor(pointer.offset), torch.as_tensor(mask))
        result = torch.full(offset.shape, other, dtype=pointer.data.dtype)
        result[mask] = pointer.data[offset[mask].long()]
        return result

    @staticmethod
    def store(pointer, value, mask=True):
        offset, value, mask = torch.broadcast_tensors(
            torch.as_tensor(pointer.offset), torch.as_tensor(value), torch.as_tensor(mask)
        )
        pointer.data[offset[mask].long()] = value[mask].to(pointer.data.dtype)


class ConstTuple(tuple):
    @property
    def value(self):
        return self


@pytest.fixture
def ops(monkeypatch):
    # Load only the real kernel source; importing vllm_ascend requires NPU deps.
    monkeypatch.setitem(
        sys.modules, "vllm.triton_utils", SimpleNamespace(tl=EagerTL, triton=SimpleNamespace(jit=lambda fn: fn))
    )
    spec = importlib.util.spec_from_file_location("isolated_v41_step_metadata", SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # Resolve the bound addresses to eager pointers. Real Ascend tests exercise
    # the integer-address load/cast using the actual Triton compiler.
    module._i32_pointer = lambda binding, offset: binding[offset]
    module._i64_pointer = lambda binding, offset: binding[offset]
    return module


def pointer_args(args):
    return tuple(tuple(Pointer(v) for v in x) if isinstance(x, tuple) else Pointer(x) for x in args)


def input_case(start, count, size, cols):
    tables = (
        torch.arange(cols, dtype=torch.int32).reshape(1, -1) + 7,
        torch.full((1, cols), 77, dtype=torch.int32),
        torch.tensor([[13]], dtype=torch.int32),
        torch.full((1, cols), 33, dtype=torch.int32),
    )
    slots = tuple(torch.full((21,), 919, dtype=torch.int32) for _ in tables)
    args = (
        torch.tensor([start], dtype=torch.int32),
        torch.tensor([-7], dtype=torch.int32),
        torch.tensor([count], dtype=torch.int64),
        torch.full((10,), -13, dtype=torch.int64),
        torch.tensor([-5], dtype=torch.int32),
        torch.tensor([3], dtype=torch.int64),
        tables,
        slots,
    )
    options = dict(
        private=(False, True, False, True),
        block_sizes=(size, size, 16, size),
        cols=(cols, cols, 1, cols),
        slot_limits=(17, 21, 17, 21),
        blocks_per_alloc=5,
        window=512,
        in_flight=6,
    )
    return args, options


def reference_inputs(args, options):
    old, _, count, _, _, alloc, tables, _ = args
    start = int(old[0]) + int(count[0])
    pos = list(range(start, start + 6))
    expected_tables, expected_slots = [], []
    for g, table in enumerate(tables):
        size = options["block_sizes"][g]
        values = table[0].tolist()
        if options["private"][g]:
            base = 1 + int(alloc[0]) * 5
            first = max(0, (start + 6 - 512) // size)
            last = max(1, (start + 6 + 6 - 1) // size + 1)
            values = [base + c % 5 if first <= c < last else 0 for c in range(len(values))]
            mapped = [(base + (p // size) % 5) * size + p % size for p in pos]
        else:
            mapped = [(values[p // size] if p // size < len(values) else 0) * size + p % size for p in pos]
        expected_tables.append(values)
        expected_slots.append(
            mapped + [-1] * (options["slot_limits"][g] - 6) + [919] * (21 - options["slot_limits"][g])
        )
    return start, pos, expected_tables, expected_slots


@pytest.mark.parametrize("body", [False, True], ids=["cpu-wrapper", "kernel-body"])
@pytest.mark.parametrize("start", [0, 1, 119, 120, 121, 126, 127, 128, 506, 511, 512, 636, 1021, 1048564])
@pytest.mark.parametrize("count", range(1, 7))
@pytest.mark.parametrize("size", [128, 256])
def test_inputs_match_legacy_geometry(ops, body, start, count, size):
    args, options = input_case(start, count, size, 8192 if start > 1000000 else 17)
    expected_start, pos, tables, slots = reference_inputs(args, options)
    addresses = [t.data_ptr() for t in args[:6]]
    rng = torch.get_rng_state().clone()
    if body:
        binding = tuple(Pointer(t) for pair in zip(args[6], args[7]) for t in pair)
        ops._v41_input_metadata_kernel(
            *pointer_args(args[:6]),
            binding,
            PRIVATE=ConstTuple(options["private"]),
            BLOCK_SIZES=ConstTuple(options["block_sizes"]),
            COLS=ConstTuple(options["cols"]),
            SLOT_LIMITS=ConstTuple(options["slot_limits"]),
            BLOCKS_PER_ALLOC=5,
            WINDOW=512,
            IN_FLIGHT=6,
            TOKENS=6,
            TILE=128,
        )
    else:
        ops.build_input_metadata(*args, **options)
    assert args[0].tolist() == [expected_start]
    assert args[1].tolist() == [count]
    assert args[2].tolist() == [count]
    assert args[3].tolist() == pos + [-13] * 4
    assert args[4].tolist() == [expected_start + 6]
    assert args[5].tolist() == [3]
    assert [t[0].tolist() for t in args[6]] == tables
    assert [t.tolist() for t in args[7]] == slots
    assert addresses == [t.data_ptr() for t in args[:6]]
    assert torch.equal(rng, torch.get_rng_state())


def builder_case(start):
    # Includes separate physical groups with identical ratios, compact and
    # noncompact C2, uint8 flat slots, and compressor state with no slots.
    kinds, ratios, groups = (0, 1, 1, 1, 1, 2), (1, 1, 2, 2, 2, 2), (0, 1, 1, 1, 2, 2)
    source_tables = tuple(torch.arange(131, dtype=torch.int32).reshape(1, -1) + i * 100 for i in range(3))
    source_slots = tuple(torch.arange(start, start + 6, dtype=torch.int32) + 128 * i for i in range(3))
    # An invalid completed slot must retain its compact row, not shift rows.
    source_slots[1][1 - start % 2] = -1

    def vectors(n, dtype=torch.int32):
        return tuple(torch.full((n,), -91, dtype=dtype) for _ in kinds)

    args = (
        torch.arange(start, start + 6),
        torch.tensor([start + 6], dtype=torch.int32),
        source_tables,
        source_slots,
        tuple(torch.full((2, 131), -91, dtype=torch.int32) for _ in kinds),
        vectors(2),
        vectors(2),
        vectors(2),
        vectors(2),
        vectors(8, torch.int64),
        tuple(torch.full((8, 2), -91, dtype=torch.int32) for _ in kinds),
        vectors(8),
        vectors(8, torch.int64),
    )
    options = dict(
        groups=groups,
        cols=(131,) * 6,
        ratios=ratios,
        kinds=kinds,
        storage=(128, 128, 64, 64, 64, 16),
        flat=(True, True, True, True, False, False),
        compact=(False, False, True, False, True, False),
    )
    return args, options


@pytest.mark.parametrize("body", [False, True], ids=["cpu-wrapper", "kernel-body"])
@pytest.mark.parametrize("start", [0, 1, 122, 123, 127, 128, 509, 512, 8191])
def test_builder_outputs_and_unused_tails(ops, body, start):
    args, options = builder_case(start)
    original_sources = tuple(t.clone() for t in args[2] + args[3])
    addresses = [t.data_ptr() for group in args[4:] for t in group]
    if body:
        binding = tuple(Pointer(t) for pair in zip(args[2], args[3]) for t in pair)
        binding += tuple(Pointer(t) for record in zip(*args[4:]) for t in record)
        ops._v41_builder_metadata_kernel(
            *pointer_args(args[:2]),
            binding,
            SOURCE_GROUPS=len(args[2]),
            POINTERS_PER_BUILDER=9,
            **{k.upper(): ConstTuple(v) for k, v in options.items()},
            TOKENS=6,
            TILE=128,
        )
    else:
        ops.build_builder_metadata(*args, **options)
    for b, kind in enumerate(options["kinds"]):
        g, ratio = options["groups"][b], options["ratios"][b]
        assert torch.equal(args[4][b][0], args[2][g][0])
        assert (args[4][b][1] == -91).all()
        assert args[5][b].tolist() == [start + 6, -91]
        assert args[6][b].tolist() == [start, -91]
        assert args[7][b].tolist() == [(start + 6) // (ratio if kind == 1 else 1), -91]
        assert args[8][b].tolist() == ([(start + 6) % 2, -91] if kind == 1 and ratio == 2 else [-91, -91])
        assert args[9][b].tolist() == (list(range(start, start + 6)) + [-91] * 2 if kind == 0 else [-91] * 8)
        if kind == 2:
            assert (args[10][b] == -91).all()
            continue
        raw = args[3][g].long()
        if kind == 1:
            raw = torch.where((raw >= 0) & ((raw + 1) % ratio == 0), raw // ratio, -1)
        complete = args[0] % 2 == 1
        if options["compact"][b]:
            # Independent legacy cumsum/scatter reference, including sink.
            rank = complete.cumsum(0) - 1
            expected = torch.full((5,), -1, dtype=torch.int64)
            expected.scatter_(0, torch.where(complete, rank, 4), raw)
            assert torch.equal(args[12][b][:5], expected)
            assert (args[12][b][5:] == -91).all()
            assert (args[10][b] == -91).all()
        else:
            valid = raw >= 0
            if kind == 1 and ratio == 2:
                valid &= complete
            size = options["storage"][b]
            expected = torch.stack((torch.where(valid, raw // size, -1), torch.where(valid, raw % size, -1)), dim=1)
            assert torch.equal(args[10][b][:6], expected)
            assert (args[10][b][6:] == -91).all()
            if options["flat"][b]:
                assert torch.equal(args[11][b][:6], torch.where(valid, raw, -1))
                assert (args[11][b][6:] == -91).all()
    assert addresses == [t.data_ptr() for group in args[4:] for t in group]
    for before, after in zip(original_sources, args[2] + args[3]):
        assert torch.equal(before, after)


@pytest.fixture
def integration(ops, monkeypatch):
    names = (
        "DeepseekV41SWASpec",
        "DeepseekV41FullSpec",
        "DeepseekV41IndexerSpec",
        "DeepseekV41CompressorStateSpec",
        "DeepseekV41IndexerFoldedSpec",
        "DeepseekV41DraftSWASpec",
        "DeepseekV41A5DraftSWASpec",
    )
    types = {name: type(name, (), {}) for name in names}
    types["is_v41_draft_swa_spec"] = lambda spec: isinstance(
        spec, (types["DeepseekV41DraftSWASpec"], types["DeepseekV41A5DraftSWASpec"])
    )
    builder_cls = type("DeepseekV41MetadataBuilder", (), {})
    monkeypatch.setitem(
        sys.modules, "vllm_ascend.attention.dsa_v41", SimpleNamespace(DeepseekV41MetadataBuilder=builder_cls)
    )
    monkeypatch.setitem(sys.modules, "vllm_ascend.core.deepseek_v41", SimpleNamespace(**types))
    monkeypatch.setitem(sys.modules, "vllm_ascend.ops.triton.v41_step_metadata", ops)
    path = ROOT / "vllm_ascend/worker/v41_step_metadata.py"
    spec = importlib.util.spec_from_file_location("isolated_step_plan", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    # Execute the real builder prefix through its coordinate/slot writes,
    # stopping before RoPE and vendor metadata calls unavailable on CPU.
    tree = ast.parse((ROOT / "vllm_ascend/attention/dsa_v41.py").read_text(encoding="utf8"))
    helpers = {
        "compressed_slot_mapping",
        "_build_c2_complete_mask",
        "_c2_compact_capacity",
        "_c2_compact_scatter_index",
        "_cache_coordinates",
        "_step_cache_coordinates",
    }
    defs = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in helpers]
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == builder_cls.__name__)
    build = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "build")
    end = next(
        i
        for i, n in enumerate(build.body)
        if isinstance(n, ast.Assign)
        and isinstance(n.value, ast.Call)
        and isinstance(n.value.func, ast.Name)
        and n.value.func.id == "_request_counts"
    )
    build.body = (
        build.body[:end]
        + ast.parse("return block_table, slots, slot_mapping_flat, coordinates, cmp_residual_buffer, positions").body
    )
    env = {**types, "torch": torch, "Any": object, "_validate_batch_layout": lambda *a, **k: None}
    exec(compile(ast.fix_missing_locations(ast.Module(body=defs + [build], type_ignores=[])), str(path), "exec"), env)
    builder_cls.build_prefix = env["build"]
    return module, types, builder_cls


def make_runner():
    args, options = input_case(122, 3, 128, 17)
    tables = []
    for i, table in enumerate(args[6]):
        tables.append(
            SimpleNamespace(
                is_mamba_group=False,
                dcp_world_size=1,
                use_hybrid_blocks=False,
                is_private_circle_group=options["private"][i],
                physical_block_size=options["block_sizes"][i],
                max_num_batched_tokens=options["slot_limits"][i],
                block_table=SimpleNamespace(gpu=table),
                slot_mapping=SimpleNamespace(gpu=args[7][i]),
            )
        )

    class Multi(SimpleNamespace):
        def __getitem__(self, index):
            return self.block_tables[index]

    multi = Multi(
        block_tables=tables,
        private_circle_allocation_ids_gpu=args[5],
        _private_circle_installed_this_step=True,
        private_circle_blocks_per_allocation=5,
        private_circle_ring_window_tokens=512,
        private_circle_ring_in_flight_tokens=6,
    )
    return SimpleNamespace(
        input_batch=SimpleNamespace(block_table=multi),
        _private_circle_active=True,
        num_computed_tokens=args[0],
        num_accepted_tokens=SimpleNamespace(gpu=args[1]),
        valid_sampled_token_count_gpu=args[2],
        positions=args[3],
        seq_lens=args[4],
    )


def test_plan_consumes_installation_and_rebinds(integration):
    module, _, _ = integration
    runner = make_runner()
    plan = module.V41StepMetadata()
    before = runner.num_computed_tokens.clone()
    assert not plan.inputs(runner, 5)
    assert torch.equal(before, runner.num_computed_tokens)
    assert plan.inputs(runner, 6)
    assert runner.num_computed_tokens.item() == 125
    assert not runner.input_batch.block_table._private_circle_installed_this_step
    assert not plan.inputs(runner, 6)
    assert runner.num_computed_tokens.item() == 125  # no double advance
    runner.input_batch.block_table._private_circle_installed_this_step = True
    assert plan.inputs(runner, 6)
    assert runner.num_computed_tokens.item() == 128
    old_key = plan._input_key
    replacement = make_runner()
    assert plan.inputs(replacement, 6)
    assert plan._input_key != old_key
    assert replacement.num_computed_tokens.item() == 125


@pytest.mark.parametrize("unsupported", ["use_hybrid_blocks", "is_mamba_group", "dcp_world_size"])
def test_input_plan_rejects_unsupported_before_writing(integration, unsupported):
    module, _, _ = integration
    runner = make_runner()
    setattr(runner.input_batch.block_table[0], unsupported, 2 if unsupported == "dcp_world_size" else True)
    assert not module.V41StepMetadata().inputs(runner, 6)
    assert runner.num_computed_tokens.item() == 122
    assert runner.input_batch.block_table._private_circle_installed_this_step


@pytest.mark.parametrize("compact", [False, True])
@pytest.mark.parametrize("start", [0, 1, 121, 122, 126, 127, 510, 511])
def test_actual_builder_prefix_fused_then_fallback(integration, compact, start):
    module, types, builder_cls = integration
    runner = make_runner()
    runner.num_computed_tokens.fill_(start)
    plan = module.V41StepMetadata()
    assert plan.inputs(runner, 6)
    groups = []
    for name, ratio in [
        ("DeepseekV41SWASpec", 1),
        ("DeepseekV41FullSpec", 1),
        ("DeepseekV41FullSpec", 2),
        ("DeepseekV41IndexerSpec", 2),
        ("DeepseekV41CompressorStateSpec", 2),
        ("DeepseekV41DraftSWASpec", 1),
        ("DeepseekV41A5DraftSWASpec", 1),
    ]:
        spec = types[name]()
        spec.compress_ratio, spec.storage_block_size, spec.dtype = ratio, 128 // ratio, torch.uint8
        b = builder_cls()
        b.kv_cache_spec, b._supports_device_ops, b._block_table = spec, True, None
        b._seq_lens, b._start_pos, b._cache_seq_lens, b._cmp_residual = [
            torch.full((1,), -1, dtype=torch.int32) for _ in range(4)
        ]
        b._positions = torch.zeros(21, dtype=torch.int64)
        b._slot_mapping = torch.full((21,), -1, dtype=torch.int32)
        b._slot_mapping_2d = torch.full((21, 2), -1, dtype=torch.int32)
        b._slot_mapping_flat = torch.full((21,), -1, dtype=torch.int32)
        b._use_compact_c2_slots = compact and ratio == 2 and name != "DeepseekV41CompressorStateSpec"
        b._compact_slot_mapping_flat = None
        groups.append(SimpleNamespace(kv_cache_spec=spec, get_metadata_builder=lambda index, b=b: b))
    runner.attn_groups = [groups]  # same framework group: shared mapping owners
    common = SimpleNamespace(
        num_reqs=1,
        num_input_tokens=6,
        num_actual_tokens=6,
        slot_mapping=runner.input_batch.block_table[0].slot_mapping.gpu[:6],
        block_table_tensor=runner.input_batch.block_table[0].block_table.gpu,
        seq_lens=runner.seq_lens,
        query_start_loc=torch.tensor([0, 6], dtype=torch.int32),
        query_start_loc_cpu=torch.tensor([0, 6], dtype=torch.int32),
        positions=runner.positions,
    )

    def run(fused):
        shared, coords, outputs, owners = {}, {}, [], []
        for group in groups:
            b = group.get_metadata_builder(0)
            table, slots, flat, coordinate, residual, pos = b.build_prefix(
                0, common, common_v41_metadata=shared, common_v41_coordinate_cache=coords, fused_step_metadata=fused
            )
            outputs.extend(
                t.clone()
                for t in (
                    table,
                    slots,
                    flat,
                    residual,
                    pos,
                    coordinate["seq_lens"],
                    coordinate["start_pos"],
                    coordinate["cache_seq_lens"],
                )
                if t is not None
            )
            owners.append(slots.data_ptr())
        return outputs, owners

    baseline, owners = run(False)
    # Mixed groups may still visit draft builders. The target-only launch
    # does not fill these, so their build must execute the ordinary writes.
    for group in groups:
        if types["is_v41_draft_swa_spec"](group.kv_cache_spec):
            b = group.get_metadata_builder(0)
            for name in ("_block_table", "_seq_lens", "_start_pos", "_cache_seq_lens", "_positions"):
                getattr(b, name).fill_(-12345)
    assert plan.builders(runner)
    actual, fused_owners = run(True)
    assert owners == fused_owners
    assert all(torch.equal(a, b) for a, b in zip(baseline, actual))
    fallback, fallback_owners = run(False)
    assert owners == fallback_owners
    assert all(torch.equal(a, b) for a, b in zip(baseline, fallback))


@pytest.mark.parametrize(
    "changes,expected",
    [
        ({}, True),
        ({"num_tokens_padded": 8}, False),
        ({"num_reqs_padded": 2}, False),
        ({"for_cudagraph_capture": True}, False),
        ({"skip_gdn_state_update": True}, False),
        ({"single_request_contiguous_positions": False}, False),
        ({"ubatch_slices": [1]}, False),
    ],
)
def test_actual_runner_builder_routing_clears_stale_flags(changes, expected):
    tree = ast.parse((ROOT / "vllm_ascend/worker/model_runner_v1.py").read_text(encoding="utf8"))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "NPUModelRunner")
    fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_build_attention_metadata")
    end = next(
        i
        for i, n in enumerate(fn.body)
        if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Attribute) and t.attr == "_v41_fused_builders_ready" for t in n.targets)
    )
    fn.body = fn.body[: end + 1] + ast.parse("return self._v41_fused_builders_ready").body
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    env = {"STEP_TOKENS": 6}
    exec(
        compile(ast.fix_missing_locations(ast.Module(body=[future, fn], type_ignores=[])), "runner_route", "exec"), env
    )
    calls = []
    runner = SimpleNamespace(
        kv_cache_config=SimpleNamespace(kv_cache_groups=[1]),
        _v41_fused_input_ready=True,
        _v41_fused_builders_ready=True,
        _v41_step_metadata=SimpleNamespace(builders=lambda r: calls.append(r) or True),
    )
    options = dict(num_tokens=6, num_reqs=1, max_query_len=6, single_request_contiguous_positions=True)
    options.update(changes)
    assert env[fn.name](runner, **options) is expected
    assert len(calls) == int(expected)
