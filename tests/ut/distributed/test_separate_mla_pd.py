# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU config and connector regression tests for TP4/TP8 split PD.

Run directly with Python or collect with pytest. Connector methods are loaded
from their AST so these protocol tests need neither CANN nor a running vLLM.
"""

from __future__ import annotations

import ast
import ctypes
import importlib.util
import threading
import time
import unittest
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location("separate_mla_pd", ROOT / "vllm_ascend/separate_mla_pd.py")
pd = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(pd)


def load_method(path, class_name, method_name, **namespace):
    tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == class_name)
    method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == method_name)
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"), namespace)
    return namespace[method_name]


CONNECTOR = "vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_hybrid_connector.py"


def config(role="kv_producer", tp_size=8):
    extra = {
        "prefill": {"tp_size": tp_size, "dp_size": 1},
        "decode": {"tp_size": tp_size, "dp_size": 1},
    }
    return SimpleNamespace(
        parallel_config=SimpleNamespace(
            tensor_parallel_size=tp_size,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
        ),
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(num_attention_heads=64, o_groups=8)),
        kv_transfer_config=SimpleNamespace(
            kv_connector="MooncakeHybridConnector",
            kv_connector_module_path=None,
            kv_role=role,
            get_from_extra_config=lambda key, default: extra.get(key, default),
        ),
    ), extra


class TestSeparateMLAPDConfig(unittest.TestCase):
    def validate(self, vc):
        validate = load_method(
            "vllm_ascend/ascend_config.py",
            "SeparateMLAConfig",
            "_validate_preconditions",
            Any=object,
            validate_separate_mla_pd_config=pd.validate_separate_mla_pd_config,
        )
        validate(SimpleNamespace(enabled=True), vc)

    def test_both_roles_accept_tp4_and_tp8(self):
        for tp_size in (4, 8):
            for role in ("kv_producer", "kv_consumer"):
                with self.subTest(tp_size=tp_size, role=role):
                    self.validate(config(role, tp_size)[0])

    def test_no_transfer_keeps_existing_tp4_support(self):
        vc, _ = config(tp_size=4)
        vc.kv_transfer_config = None
        self.validate(vc)

    def test_rejects_unsupported_connector_and_role(self):
        for field, value in (
            ("kv_connector", "MooncakeLayerwiseConnector"),
            ("kv_connector_module_path", "custom.connector"),
            ("kv_role", "kv_both"),
        ):
            with self.subTest(field=field):
                vc, _ = config()
                setattr(vc.kv_transfer_config, field, value)
                with self.assertRaises(AssertionError):
                    self.validate(vc)

    def test_rejects_unequal_or_unspecified_tp(self):
        for role in ("prefill", "decode"):
            for topology in ({"tp_size": 4}, {}, None):
                with self.subTest(role=role, topology=topology):
                    vc, extra = config()
                    extra[role] = topology
                    with self.assertRaises(AssertionError):
                        self.validate(vc)
            vc, extra = config(tp_size=4)
            extra[role]["tp_size"] = 8
            with self.subTest(role=role, local_tp=4), self.assertRaises(AssertionError):
                self.validate(vc)
        for tp_size in (2, 16):
            vc, _ = config(tp_size=tp_size)
            with self.subTest(tp_size=tp_size), self.assertRaises(AssertionError):
                self.validate(vc)

    def test_rejects_parallel_modes(self):
        for name in ("pipeline_parallel_size", "prefill_context_parallel_size", "decode_context_parallel_size"):
            with self.subTest(name=name):
                vc, _ = config()
                setattr(vc.parallel_config, name, 2)
                with self.assertRaises(AssertionError):
                    self.validate(vc)
        for role in ("prefill", "decode"):
            vc, extra = config()
            extra[role]["pp_size"] = 2
            with self.assertRaises(AssertionError):
                self.validate(vc)


class TestSeparateMLAPDHandshake(unittest.TestCase):
    def make_thread(self, local, remote):
        sock = Mock()
        meta = SimpleNamespace(
            separate_mla_layout=remote,
            folded_cache_layout_version=1,
            block_size=128,
            kv_caches_base_addr=[1000, 2000],
            block_strides=[512, 256],
            block_lens=[512, 256],
            addr_group_idx=[[0], [1]],
            engine_id="P",
            te_rpc_port=9000,
        )
        thread = SimpleNamespace(
            separate_mla_layout=local,
            _folded_cache_layout_version=1,
            block_size=128,
            private_circle_group_layouts={},
            vllm_config=SimpleNamespace(cache_config=SimpleNamespace(block_size=128)),
            block_len_per_addr=[512, 256],
            block_stride_per_addr=[512, 256],
            addr_group_idx=[[0], [1]],
            encoder=SimpleNamespace(encode=lambda value: value),
            decoder=SimpleNamespace(decode=lambda value: meta),
            _get_remote_socket=Mock(return_value=sock),
            _return_remote_socket=Mock(),
            remote_metadata_lock=threading.Lock(),
            kv_caches_base_addr=defaultdict(dict),
            remote_te_port=defaultdict(dict),
            local_engine_id="D",
        )
        method = load_method(
            CONNECTOR,
            "KVCacheRecvingThread",
            "_get_remote_metadata",
            zmq=SimpleNamespace(Socket=type(sock)),
            GET_META_MSG=b"meta",
            ensure_zmq_send=Mock(),
            ensure_zmq_recv=Mock(return_value=b"metadata"),
            validate_separate_mla_pd_peer=pd.validate_separate_mla_pd_peer,
            logger=Mock(),
        )
        return thread, meta, method

    def test_all_ranks_use_same_role_peer(self):
        mapping = load_method(CONNECTOR, "MooncakeConnectorWorker", "_get_remote_ranks_for_req")
        for tp_size in (4, 8):
            worker = SimpleNamespace(_prefill_tp_size=tp_size, _decode_tp_size=tp_size, _prefill_pp_size=1)
            peers = mapping(worker, "request")
            self.assertEqual(peers, [[rank] for rank in range(tp_size)])
            for rank, (peer,) in enumerate(peers):
                with self.subTest(tp_size=tp_size, rank=rank):
                    local = pd.separate_mla_pd_layout(True, tp_size, rank)
                    remote = pd.separate_mla_pd_layout(True, tp_size, peer)
                    thread, _, handshake = self.make_thread(local, remote)
                    handshake(thread, "P", 30000 + peer)
                    self.assertEqual(thread.kv_caches_base_addr["P"][30000 + peer], [1000, 2000])

    def test_mismatches_fail_before_addresses_are_published(self):
        local = pd.separate_mla_pd_layout(True, 8, 0)
        for remote in (
            None,
            {**local, "tp_rank": 1},
            {**local, "tp_rank": 2},
            {**local, "tp_size": 4},
            {**local, "tp_size": 16},
            {**local, "version": 2},
            {**local, "tp_rank": -1},
        ):
            with self.subTest(remote=remote):
                thread, _, handshake = self.make_thread(local, remote)
                with self.assertRaises(RuntimeError):
                    handshake(thread, "P", 30000)
                self.assertEqual(dict(thread.kv_caches_base_addr), {})
                self.assertEqual(dict(thread.remote_te_port), {})
        with self.assertRaises(RuntimeError):
            pd.validate_separate_mla_pd_peer(None, local)
        tp4 = pd.separate_mla_pd_layout(True, 4, 0)
        with self.assertRaises(RuntimeError):
            pd.validate_separate_mla_pd_peer(tp4, local)

    def test_cache_layout_mismatch_fails_before_addresses_are_published(self):
        local = pd.separate_mla_pd_layout(True, 8, 1)
        for field, value in (
            ("folded_cache_layout_version", 0),
            ("block_size", 256),
            ("block_strides", [512, 512]),
            ("block_lens", [128, 256]),
            ("addr_group_idx", [[1], [0]]),
            ("kv_caches_base_addr", [1000]),
        ):
            with self.subTest(field=field):
                thread, meta, handshake = self.make_thread(local, local)
                setattr(meta, field, value)
                with self.assertRaises(RuntimeError):
                    handshake(thread, "P", 30001)
                self.assertEqual(dict(thread.kv_caches_base_addr), {})

    def test_non_split_peers_keep_legacy_handshake(self):
        thread, meta, handshake = self.make_thread(None, None)
        thread._folded_cache_layout_version = meta.folded_cache_layout_version = 0
        handshake(thread, "P", 30000)
        self.assertEqual(thread.remote_te_port["P"][30000], 9000)

    def test_same_rank_pull_copies_full_state_and_window_groups(self):
        """Exercise real transfer descriptors against host buffers on all ranks."""
        tree = ast.parse((ROOT / CONNECTOR).read_text(encoding="utf-8"))
        group_fn = next(
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "group_concurrent_contiguous"
        )
        namespace = {"np": np}
        exec(compile(ast.Module(body=[group_fn], type_ignores=[]), CONNECTOR, "exec"), namespace)
        transfer = load_method(
            CONNECTOR,
            "KVCacheRecvingThread",
            "_transfer_kv_cache_all_groups",
            group_concurrent_contiguous=namespace["group_concurrent_contiguous"],
            MambaSpec=type("MambaSpec", (), {}),
            time=time,
            logger=Mock(),
            get_ip=lambda: "D",
        )
        lengths = [32, 16, 24]  # Full (long KV + index), ring state, SWA.
        remote_ids, local_ids = [[1], [2], [0]], [[2], [1], [3]]
        for tp_size in (4, 8):
            for rank in range(tp_size):
                with self.subTest(tp_size=tp_size, rank=rank):
                    source = [
                        (ctypes.c_ubyte * (4 * size))(*([rank * 10 + group + 1] * (4 * size)))
                        for group, size in enumerate(lengths)
                    ]
                    target = [(ctypes.c_ubyte * (4 * size))(*([255] * (4 * size))) for size in lengths]

                    def read(session, local_addrs, remote_addrs, sizes):
                        for local_addr, remote_addr, size in zip(local_addrs, remote_addrs, sizes):
                            ctypes.memmove(local_addr, remote_addr, size)
                        return 0

                    thread = SimpleNamespace(
                        remote_metadata_lock=threading.Lock(),
                        kv_caches_base_addr={
                            "P": {30000 + rank: [ctypes.addressof(buf) for buf in source]},
                            "D": {40000 + rank: [ctypes.addressof(buf) for buf in target]},
                        },
                        remote_te_port={"P": {30000 + rank: 9000 + rank}},
                        local_engine_id="D",
                        local_handshake_port=40000 + rank,
                        block_len_per_addr=lengths,
                        block_stride_per_addr=lengths,
                        addr_group_idx=[[0], [1], [2]],
                        _prefill_pp_size=1,
                        hma_group_size=3,
                        kv_cache_specs=[None] * 3,
                        tp_rank=rank,
                        engine=SimpleNamespace(batch_transfer_sync_read=read),
                    )
                    transfer(
                        thread,
                        {
                            "remote_request_id": "request",
                            "remote_engine_id": "P",
                            "remote_host": "P",
                            "remote_handshake_port": 30000 + rank,
                            "remote_block_ids": remote_ids,
                            "local_block_ids": local_ids,
                        },
                    )
                    for group, size in enumerate(lengths):
                        first = local_ids[group][0] * size
                        self.assertEqual(bytes(target[group][first : first + size]), bytes([rank * 10 + group + 1] * size))
                        self.assertTrue(all(value == 255 for value in target[group][:first]))
                        self.assertTrue(all(value == 255 for value in target[group][first + size :]))


if __name__ == "__main__":
    unittest.main()
