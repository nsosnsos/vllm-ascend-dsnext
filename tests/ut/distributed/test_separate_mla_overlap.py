# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU checks for the separate-MLA side-stream overlaps.

Two kinds of thing are pinned here. First the event choreography of
``pair_stream`` / ``join_pair_exchange`` and of ``compressor_stream`` /
``join_compressor``, executed against a recording stream/event stub. Second
the issue order inside ``_forward_mla_rank`` and ``_forward_li_rank``: the
overlaps only exist because each side stream is issued before the main-stream
work it hides behind and joined just before its first consumer, and nothing
else would fail if that order were quietly undone.
"""

import ast
from contextlib import contextmanager, nullcontext
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[3]
COMM_SOURCE = ROOT / "vllm_ascend/distributed/separate_mla.py"
ATTENTION_SOURCE = ROOT / "vllm_ascend/attention/dsa_v41.py"
INDEXER_SOURCE = ROOT / "vllm_ascend/models/deepseek_v41/indexer.py"


class _Recorder:
    def __init__(self):
        self.events = []
        self.streams = []

    def event(self, name):
        return SimpleNamespace(
            name=name,
            record=lambda stream: self.events.append(f"record {name} on {stream.name}"),
        )

    def stream(self, name):
        stream = SimpleNamespace(
            name=name,
            wait_event=lambda event: self.events.append(f"{name} waits {event.name}"),
        )
        self.streams.append(stream)
        return stream

    def tensor(self, name):
        """A stand-in for a main-stream tensor handed to a side stream."""
        return SimpleNamespace(
            name=name,
            record_stream=lambda stream: self.events.append(f"keep {name} for {stream.name}"),
        )


ALL_OVERLAP_METHODS = (
    "_side_resources",
    "pair_stream",
    "join_pair_exchange",
    "compressor_stream",
    "join_compressor",
)


def _load_comm(overlap=True, wanted=ALL_OVERLAP_METHODS):
    """Execute the overlap methods against a recording stream/event stub.

    ``current_stream`` follows the stream-switch nesting, so a transfer issued
    from inside another side stream records its handoff against that stream
    rather than against the main one -- which is exactly what the LI rank
    does. Each ``Stream()`` is a fresh named stream, so a test can tell the
    exchange stream and the compressor stream apart.
    """
    tree = ast.parse(COMM_SOURCE.read_text())
    cls = next(
        node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "SeparateMLAComm"
    )
    body = [node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name in wanted]
    assert len(body) == len(wanted), f"missing methods: {set(wanted) - {n.name for n in body}}"
    recorder = _Recorder()
    main = recorder.stream("main")
    active = [main]

    @contextmanager
    def npu_stream_switch(stream, *, enabled=True):
        recorder.events.append(f"enter {stream.name}")
        active.append(stream)
        yield
        active.pop()
        recorder.events.append(f"exit {stream.name}")

    namespace = {
        "contextmanager": contextmanager,
        "npu_stream_switch": npu_stream_switch,
        "torch": SimpleNamespace(
            # The signatures are annotated and exec'd without
            # ``from __future__ import annotations``, so the names in them
            # have to resolve at definition time.
            Tensor=object,
            npu=SimpleNamespace(
                current_stream=lambda: active[-1],
                # streams[0] is the main stream, so the first side stream is side1.
                Stream=lambda: recorder.stream(f"side{len(recorder.streams)}"),
                Event=lambda: recorder.event(f"event{len(recorder.events)}"),
            )
        ),
    }
    exec(compile(ast.Module(body=body, type_ignores=[]), str(COMM_SOURCE), "exec"), namespace)
    comm = SimpleNamespace(
        _overlap=overlap,
        _stream=None,
        _done_event=None,
        _ready_events={},
        _compressor_stream_handle=None,
        _compressor_ready=None,
        _compressor_done=None,
    )
    for name in wanted:
        setattr(comm, name, partial(namespace[name], comm))
    return comm, recorder


def test_pair_stream_hands_off_through_events_and_join_waits():
    comm, recorder = _load_comm()

    with comm.pair_stream("kv"):
        recorder.events.append("transfer")
    comm.join_pair_exchange()

    ready = comm._ready_events["kv"].name
    done = comm._done_event.name
    assert recorder.events == [
        # The main stream publishes how far it has got...
        f"record {ready} on main",
        "enter side1",
        # ...the side stream picks up from exactly there.
        f"side1 waits {ready}",
        "transfer",
        f"record {done} on side1",
        "exit side1",
        # The main stream only blocks once it needs the result.
        f"main waits {done}",
    ]


def test_each_payload_gets_its_own_ready_event_and_one_shared_done():
    comm, _ = _load_comm()

    with comm.pair_stream("kv"):
        pass
    with comm.pair_stream("indices"):
        pass

    # Two transfers can be in flight without sharing a handoff event, while a
    # single join covers both because the done event is re-recorded.
    assert comm._ready_events["kv"] is not comm._ready_events["indices"]
    assert len(comm._ready_events) == 2
    assert comm._done_event is not None


def test_disabling_the_overlap_leaves_the_main_stream_alone():
    comm, recorder = _load_comm(overlap=False)

    with comm.pair_stream("kv"):
        recorder.events.append("transfer")
    comm.join_pair_exchange()

    assert recorder.events == ["transfer"]
    assert comm._stream is None


def _source_order_calls(node, *, bare=False):
    """Attribute-call names under ``node``, in source order (pre-order DFS).

    ``ast.walk`` is breadth-first, so it would report a top-level call before
    one nested in an earlier ``with`` block — the opposite of what the issue
    order needs to be checked against. ``bare`` also collects calls through a
    plain name, which is how a callback argument gets invoked.
    """
    names = []
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        names.append(node.func.attr)
    elif bare and isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        names.append(node.func.id)
    elif isinstance(node, ast.withitem):
        inner = node.context_expr
        if isinstance(inner, ast.Call) and isinstance(inner.func, ast.Attribute):
            names.append(inner.func.attr)
    for child in ast.iter_child_nodes(node):
        names += _source_order_calls(child, bare=bare)
    return names


def _mla_statement_order():
    """Names called in ``_forward_mla_rank``, in source order."""
    tree = ast.parse(ATTENTION_SOURCE.read_text(encoding="utf-8"))
    cls = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "DeepseekV41EagerAttentionImpl"
    )
    method = next(
        node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "_forward_mla_rank"
    )
    return _source_order_calls(method)


@pytest.mark.parametrize(
    "earlier,later", [("pair_stream", "separate_mla_preprocess"), ("join_pair_exchange", "_attention")]
)
def test_mla_rank_issues_transfers_before_compute_and_joins_before_attention(earlier, later):
    order = _mla_statement_order()
    assert earlier in order and later in order
    assert order.index(earlier) < order.index(later), (
        f"{earlier} must be issued before {later} or the pair exchange stops "
        "overlapping with local compute"
    )


def test_compressor_stream_hands_off_through_events_and_join_waits():
    comm, recorder = _load_comm()
    x = recorder.tensor("x")

    with comm.compressor_stream(x):
        recorder.events.append("compressor + index K")
    comm.join_compressor()

    ready = comm._compressor_ready.name
    done = comm._compressor_done.name
    assert recorder.events == [
        # The main stream publishes how far it has got...
        f"record {ready} on main",
        # ...its tensors stay reserved while the branch reads them...
        "keep x for side1",
        "enter side1",
        # ...and the branch picks up from exactly there.
        f"side1 waits {ready}",
        "compressor + index K",
        f"record {done} on side1",
        "exit side1",
        # The main stream only blocks once it needs the index K cache.
        f"main waits {done}",
    ]


def test_every_branch_input_is_kept_alive_for_the_compressor_stream():
    comm, recorder = _load_comm()
    tensors = [recorder.tensor(name) for name in ("hidden", "positions", "cos", "sin")]

    with comm.compressor_stream(*tensors):
        pass

    # Each main-stream input the branch reads must be recorded against the
    # side stream, or the caching allocator can hand its memory to a later
    # main-stream allocation while the branch is still reading it.
    kept = [event for event in recorder.events if event.startswith("keep ")]
    assert kept == [f"keep {name} for side1" for name in ("hidden", "positions", "cos", "sin")]


def test_the_nested_kv_send_leaves_the_compressor_event_free_of_hccl():
    comm, recorder = _load_comm()

    with comm.compressor_stream():
        recorder.events.append("index K")
        with comm.pair_stream("kv"):
            recorder.events.append("send")

    compressor, exchange = comm._compressor_stream_handle, comm._stream
    # Two distinct streams: the transfer does not serialize with the branch.
    assert compressor.name == "side1" and exchange.name == "side2"
    # The send hands off from the compressor stream (not from main), so it is
    # ordered after the KV it carries...
    assert f"side2 waits {comm._ready_events['kv'].name}" in recorder.events
    assert f"record {comm._ready_events['kv'].name} on side1" in recorder.events
    # ...while the compressor completion event, which the main stream joins
    # before the lightning indexer, is recorded on the compressor stream and
    # therefore never waits for HCCL. That is join_pair_exchange's job.
    assert f"record {comm._compressor_done.name} on side1" in recorder.events
    assert f"record {comm._done_event.name} on side2" in recorder.events


def test_disabling_the_overlap_leaves_the_compressor_on_the_main_stream():
    comm, recorder = _load_comm(overlap=False)
    x = recorder.tensor("x")

    with comm.compressor_stream(x):
        recorder.events.append("compressor + index K")
    comm.join_compressor()

    assert recorder.events == ["compressor + index K"]
    assert comm._compressor_stream_handle is None


def _li_method():
    tree = ast.parse(ATTENTION_SOURCE.read_text())
    cls = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "DeepseekV41EagerAttentionImpl"
    )
    return next(
        node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "_forward_li_rank"
    )


@pytest.mark.parametrize("later", ["wq_a", "q_norm", "_indexer_forward_separate"])
def test_li_rank_issues_the_compressor_branch_before_its_q_path(later):
    order = _source_order_calls(_li_method())
    assert "compressor_stream" in order and later in order
    assert order.index("compressor_stream") < order.index(later), (
        "the compressor branch must be enqueued before the Q/W path or it has "
        "nothing on the main stream left to hide behind"
    )


def test_li_rank_carries_the_compressor_join_into_the_indexer():
    """The join belongs after the Q/W prologue, so it travels as a callback."""
    method = _li_method()
    call = next(
        node
        for node in ast.walk(method)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "_indexer_forward_separate"
    )
    assert "before_select" in {keyword.arg for keyword in call.keywords}
    # Joining in the method body instead would block the main stream before
    # the prologue, which is the work the branch is meant to hide behind.
    assert "join_compressor" not in _source_order_calls(method)


def test_the_indexer_joins_between_the_prologue_and_the_scoring():
    tree = ast.parse(INDEXER_SOURCE.read_text())
    cls = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "DeepseekV41Indexer"
    )
    select = next(
        node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "select"
    )
    order = _source_order_calls(select, bare=True)
    # The empty-token path joins first and returns, so take the last of each.
    assert order.index("_prologue_qw") < len(order) - 1 - order[::-1].index("before_select")
    assert (
        len(order) - 1 - order[::-1].index("before_select")
        < order.index("select_quantized")
    )


@pytest.mark.parametrize("ratio,expected_rows", [(2, 2), (1, 4)])
def test_received_kv_uses_compact_row_count_on_a5(ratio, expected_rows):
    class Rows(list):
        @property
        def shape(self):
            return (len(self),)

    tree = ast.parse(ATTENTION_SOURCE.read_text(encoding="utf-8"))
    method = next(
        node for cls in ast.walk(tree) if isinstance(cls, ast.ClassDef)
        for node in cls.body
        if isinstance(node, ast.FunctionDef) and node.name == "_scatter_received_kv"
    )
    namespace = {
        "get_ascend_device_type": lambda: "a5",
        "AscendDeviceType": SimpleNamespace(A5="a5"),
        "_slots_for_cache_write": lambda metadata, cache: [10, 11, 12, 13],
    }
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(ATTENTION_SOURCE), "exec"), namespace)
    stored = []
    receiver = SimpleNamespace(
        role=SimpleNamespace(compress_ratio=ratio),
        _store_compressed_kv=lambda cache, slots, rows: stored.append((slots, rows)),
    )
    attn = SimpleNamespace(long_kv_cache=SimpleNamespace(kv_cache=[object()]))
    metadata = SimpleNamespace(
        compressor=SimpleNamespace(
            cache=SimpleNamespace(compact_slot_mapping_flat=Rows([20, 21]))
        )
    )
    namespace["_scatter_received_kv"](receiver, attn, [0, 1, 2, 3], Rows([0, 1, 2, 3]), metadata)
    assert stored[0][1] == list(range(expected_rows))
    assert stored[0][0] == ([20, 21] if ratio == 2 else [10, 11, 12, 13])


def _run_local_prolog(device="a5", prefill=False, limit=False, graph=True, overlap=True):
    """Execute the production prolog against stream-aware tensor/operation stubs."""
    events = []
    active = ["main"]
    event_count = [0]

    class Stream:
        def __init__(self, name):
            self.name = name

        def record_event(self):
            name = f"event{event_count[0]}"
            event_count[0] += 1
            events.append(("record", name, self.name))
            return name

        def wait_event(self, event):
            events.append(("wait", event, self.name))

    main, aux = Stream("main"), Stream("aux")

    class Tensor:
        dtype = "bf16"

        def __init__(self, name):
            self.name = name

        def record_stream(self, stream):
            events.append(("keep", self.name, stream.name))

        def view(self, *shape):
            return self

        def unsqueeze(self, dim):
            return self

        def squeeze(self, dim):
            return self

        def to(self, dtype):
            return self

    def op(name, output):
        def run(*args):
            events.append(("op", name, active[-1]))
            return Tensor(output)

        return run

    @contextmanager
    def switch(stream):
        active.append(stream.name)
        yield
        active.pop()

    @contextmanager
    def core_scope(cube, vector):
        events.append(("limit", (cube, vector), active[-1]))
        yield

    config = SimpleNamespace(
        multistream_separate_mla_prolog_overlap=overlap,
        separate_mla_prolog_limit_core=limit,
        ascend_compilation_config=SimpleNamespace(enable_npugraph_ex=graph),
    )
    namespace = {
        "get_ascend_config": lambda: config,
        "get_ascend_device_type": lambda: device,
        "AscendDeviceType": SimpleNamespace(A3="a3", A5="a5"),
        "dsv4_dsa_overlap_stream": lambda: aux,
        "npu_stream_switch": switch,
        "nullcontext": nullcontext,
        "torch": SimpleNamespace(
            npu=SimpleNamespace(
                current_stream=lambda: main,
                npugraph_ex=SimpleNamespace(scope=SimpleNamespace(limit_core_num=core_scope)),
            ),
            ops=SimpleNamespace(
                _C_ascend=SimpleNamespace(
                    inplace_partial_rotary_mul=lambda tensor, *a, **kw: events.append(
                        ("rope", tensor.name, active[-1])
                    ),
                )
            ),
        ),
    }
    tree = ast.parse(ATTENTION_SOURCE.read_text(encoding="utf-8"))
    method = next(
        node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == "separate_mla_preprocess"
    )
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(ATTENTION_SOURCE), "exec"), namespace)
    impl = SimpleNamespace(
        _mla_prolog_core_nums=(24, 48),
        _reshape_query_heads=lambda q, dim: q,
        _scatter_swa_kv=lambda attn, kv, metadata: events.append(("store", kv.name, active[-1])),
        preprocess=op("single_stream", "single"),
    )
    attn = SimpleNamespace(
        wq_a=op("wq_a", "qa"),
        q_norm=op("q_norm", "qr"),
        wq_b=op("wq_b", "q"),
        wkv=op("wkv", "kv"),
        kv_norm=op("kv_norm", "kv"),
        head_dim=512,
        nope_head_dim=448,
    )
    result = namespace["separate_mla_preprocess"](
        impl,
        attn,
        Tensor("hidden"),
        Tensor("cos"),
        Tensor("sin"),
        SimpleNamespace(num_prefills=int(prefill)),
    )
    return events, result


@pytest.mark.parametrize("device", ["a3", "a5"])
@pytest.mark.parametrize("prefill", [False, True])
@pytest.mark.parametrize("limit", [False, True])
@pytest.mark.parametrize("graph", [False, True])
def test_local_prolog_streams_fences_and_decode_core_partition(device, prefill, limit, graph):
    events, (q, qr) = _run_local_prolog(device, prefill, limit, graph)
    assert (q.name, qr.name) == ("q", "qr")
    for op in ("wq_a", "q_norm", "wq_b"):
        assert ("op", op, "main") in events
    for op in ("wkv", "kv_norm"):
        assert ("op", op, "aux") in events
    assert ("rope", "kv", "aux") in events
    assert ("rope", "q", "main") in events
    assert events.count(("store", "kv", "main")) == 1
    # Producer/consumer fences preserve correctness without waiting for the
    # entire auxiliary stream before WQ_B can overlap KV Vector operations.
    assert events.index(("record", "event0", "main")) < events.index(("wait", "event0", "aux"))
    assert events.index(("record", "event1", "aux")) < events.index(("wait", "event1", "main"))
    assert events.index(("wait", "event1", "main")) < events.index(("op", "wq_b", "main"))
    assert events.index(("rope", "q", "main")) < events.index(("wait", "event2", "main"))
    assert events.index(("record", "event2", "aux")) < events.index(("wait", "event2", "main"))
    assert events.index(("wait", "event2", "main")) < events.index(("store", "kv", "main"))
    qa_before_start = events.index(("op", "wq_a", "main")) < events.index(("record", "event0", "main"))
    assert qa_before_start is (device == "a3")
    for name in ("hidden", "cos", "sin"):
        assert ("keep", name, "aux") in events
    assert ("keep", "kv", "main") in events
    scopes = [event for event in events if event[0] == "limit"]
    assert scopes == (
        [("limit", (12, 24), "aux"), ("limit", (24, 48), "main")] if limit and graph and not prefill else []
    )


def test_local_prolog_can_fall_back_without_touching_streams():
    events, result = _run_local_prolog(overlap=False)
    assert result.name == "single"
    assert events == [("op", "single_stream", "main")]


def test_window_only_mla_layers_use_the_local_prolog_policy():
    tree = ast.parse(ATTENTION_SOURCE.read_text(encoding="utf-8"))
    cls = next(
        node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "DeepseekV41EagerAttentionImpl"
    )
    forward = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "forward")
    # Compressed layers return through forward_separate earlier. This branch
    # must still select the new policy for MLA ranks on window-only layers.
    branch = next(
        node for node in ast.walk(forward) if isinstance(node, ast.If) and "is_mla_rank" in ast.unparse(node.test)
    )
    assert "self.separate_mla_preprocess" in ast.unparse(branch.body[0])


@pytest.mark.parametrize("graph", [False, True])
@pytest.mark.parametrize("limit", [False, True])
def test_local_prolog_core_counts_are_queried_at_construction(graph, limit):
    calls = []
    config = SimpleNamespace(
        multistream_separate_mla_prolog_overlap=True,
        separate_mla_prolog_limit_core=limit,
        ascend_compilation_config=SimpleNamespace(enable_npugraph_ex=graph),
    )

    def stream_limit(stream):
        calls.append(stream)
        return {"cube_core_num": 24}

    tree = ast.parse(ATTENTION_SOURCE.read_text(encoding="utf-8"))
    cls = next(
        node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "DeepseekV41EagerAttentionImpl"
    )
    init = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "__init__")
    namespace = {
        "get_ascend_config": lambda: config,
        "separate_mla_enable": lambda: True,
        "get_ascend_device_type": lambda: "a5",
        "AscendDeviceType": SimpleNamespace(A3="a3", A5="a5"),
        "torch": SimpleNamespace(npu=SimpleNamespace(current_stream=lambda: "main", get_stream_limit=stream_limit)),
    }
    exec(compile(ast.Module(body=[init], type_ignores=[]), str(ATTENTION_SOURCE), "exec"), namespace)
    impl = SimpleNamespace()
    namespace["__init__"](impl, "layer", SimpleNamespace(is_kv_source=False), None, None, None)
    assert calls == (["main"] if graph and limit else [])
    assert impl._mla_prolog_core_nums == ((24, 48) if graph and limit else None)
