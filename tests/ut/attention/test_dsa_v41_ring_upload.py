# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Replay delayed C2 metadata uploads without importing torch or CANN."""

import ast
import unittest
from pathlib import Path
from types import SimpleNamespace

SOURCE = Path(__file__).resolve().parents[3] / "vllm_ascend/attention/dsa_v41.py"


class _Rows:
    def __init__(self, storage, start=0, end=None):
        self.storage = storage
        self.start = start
        self.end = len(storage) if end is None else end

    def numpy(self):
        return self

    def __getitem__(self, key):
        if isinstance(key, tuple):
            slot, span = key
            return _Rows(self.storage[slot], span.start or 0, span.stop)
        return self.storage[self.start + key]

    def __setitem__(self, key, value):
        self.storage[self.start + key] = value

    def snapshot(self):
        return self.storage[self.start:self.end]


class _CopyQueue:
    def __init__(self):
        self.pending = []
        self.received = []

    def __getitem__(self, key):
        return self

    def copy_(self, source, *, non_blocking):
        if non_blocking:
            self.pending.append(source)
        else:
            self.received.append(source.snapshot())

    def drain(self):
        self.received.extend(source.snapshot() for source in self.pending)
        self.pending.clear()


class _Vector:
    def __init__(self, values):
        self.values = list(values)

    def __getitem__(self, key):
        return _Vector(self.values[key])

    def int(self):
        return self

    def __sub__(self, other):
        return _Vector(a - b for a, b in zip(self.values, other.values))

    def __lt__(self, value):
        return _Vector(v < value for v in self.values)

    def clamp_min(self, value):
        return _Vector(max(v, value) for v in self.values)

    def clamp_max(self, value):
        return _Vector(min(v, value) for v in self.values)

    def copy_(self, source):
        self.values[:] = source.values


class _Ring:
    def __init__(self):
        self.rows = [_Vector([0, 0]) for _ in range(5)]

    def __getitem__(self, key):
        if isinstance(key, slice):
            def copy_rows(source):
                for row in self.rows[key]:
                    row.copy_(source)

            return SimpleNamespace(copy_=copy_rows)
        return self.rows[key]


class TestC2RingUpload(unittest.TestCase):
    def setUp(self):
        tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
        helper = next(
            node for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "_build_c2_ring_rows_from_host"
        )

        def empty(size, *, dtype, device, pin_memory):
            self.assertEqual(device, "cpu")
            return _Rows([None] * size)

        namespace = {"Any": object, "torch": SimpleNamespace(Tensor=object, int32=object(), empty=empty)}
        exec(compile(ast.Module(body=[helper], type_ignores=[]), str(SOURCE), "exec"), namespace)
        self.build = namespace[helper.name]

    def exercise(self, pinned):
        queue = _CopyQueue()
        # Also support the old helper for a negative-control replay: the
        # delayed queue must reveal reuse on its third upload.
        legacy = [[0] * 12 for _ in range(2)]
        builder = SimpleNamespace(
            _c2_ring_metadata=queue,
            _c2_ring_host_pinned=pinned,
            _c2_ring_slot=0,
            _c2_ring_host=_Rows(legacy),
            _c2_ring_host_view=[_Rows(row) for row in legacy],
        )
        expected = []
        for boundaries, live, tokens, skip in (
            ([0, 2, 5], 2, 5, False),
            ([0, 1, 7], 2, 7, False),
            ([0, 6, 8], 2, 8, False),
            ([0, 1, 3], 1, 1, False),
            ([0, 2, 4], 2, 4, True),
            ([0, 7, 9, 9], 2, 9, False),
        ):
            n = len(boundaries) - 1
            ring = [object() for _ in range(5)]
            used = self.build(builder, ring, _Rows(boundaries), n, live, tokens, skip)
            self.assertIs(used, ring[1])
            counts = [
                max(min(end, tokens) - start, 0) if i < live and not skip else 0
                for i, (start, end) in enumerate(zip(boundaries, boundaries[1:]))
            ]
            expected.append(counts + boundaries[:-1] * 2)
        return queue, expected

    def test_delayed_uploads_preserve_each_batches_original_rows(self):
        queue, expected = self.exercise(pinned=True)
        self.assertEqual(queue.received, [])
        queue.drain()
        self.assertEqual(queue.received, expected)

    def test_pageable_fallback_consumes_rows_synchronously(self):
        queue, expected = self.exercise(pinned=False)
        self.assertEqual(queue.pending, [])
        self.assertEqual(queue.received, expected)

    def test_host_path_requires_low_latency_tp(self):
        tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
        # Execute the production dispatch and device fallback. The upload
        # itself is exercised separately with the delayed-copy queue above.
        branch = next(
            node for node in ast.walk(tree)
            if isinstance(node, ast.If) and any(
                isinstance(statement, ast.Assign) and any(
                    isinstance(child, ast.Call)
                    and isinstance(child.func, ast.Name)
                    and child.func.id == "_build_c2_ring_rows_from_host"
                    for child in ast.walk(statement)
                ) for statement in node.body
            )
        )
        for enabled in (False, True):
            for has_host_boundaries in (False, True):
                for skip in (False, True):
                    with self.subTest(enabled=enabled, host=has_host_boundaries, skip=skip):
                        calls = []
                        ring = _Ring()
                        counts = [0, 0] if skip else [2, 0]

                        def upload(*args):
                            calls.append(args)
                            ring[1].copy_(_Vector(counts))
                            ring[2:4].copy_(_Vector([0, 2]))
                            return ring[1]

                        namespace = {
                            "self": SimpleNamespace(
                                _low_latency_tp=enabled,
                                _start_pos=_Vector([11, 0]),
                                _seq_lens=_Vector([13, 0]),
                                _row_index=_Vector([0, 1]),
                            ),
                            "common": SimpleNamespace(query_start_loc=_Vector([0, 2, 5])),
                            "query_start_loc_cpu": _Rows([0, 2, 5]) if has_host_boundaries else None,
                            "num_reqs": 2, "num_actual_reqs": 1, "num_actual_tokens": 2,
                            "skip_ring_state": skip, "ring_meta": ring,
                            "_build_c2_ring_rows_from_host": upload,
                            "torch": SimpleNamespace(
                                zeros_like=lambda v: _Vector([0] * len(v.values)),
                                where=lambda condition, yes, no: _Vector(
                                    value if keep else no
                                    for keep, value in zip(condition.values, yes.values)
                                ),
                            ),
                        }
                        exec(compile(ast.Module(body=[branch], type_ignores=[]), str(SOURCE), "exec"), namespace)
                        self.assertEqual(bool(calls), enabled and has_host_boundaries)
                        self.assertEqual([row.values for row in ring.rows[:4]], [[11, 0], counts, [0, 2], [0, 2]])


if __name__ == "__main__":
    unittest.main()
