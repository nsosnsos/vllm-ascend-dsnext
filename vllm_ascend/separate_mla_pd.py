# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Topology contract for same-rank, TP4/TP8 separate-MLA PD transfers."""

from typing import Any

SEPARATE_MLA_PD_TP_SIZES = (4, 8)
SEPARATE_MLA_PD_LAYOUT_VERSION = 1


def validate_separate_mla_pd_config(vllm_config: Any) -> None:
    """Reject topologies for which a same-rank pull cannot preserve roles."""
    transfer = vllm_config.kv_transfer_config
    if transfer is None:
        return
    if transfer.kv_connector != "MooncakeHybridConnector" or transfer.kv_connector_module_path is not None:
        raise AssertionError("separate_mla PD requires the built-in MooncakeHybridConnector.")
    if transfer.kv_role not in ("kv_producer", "kv_consumer"):
        raise AssertionError("separate_mla PD requires kv_producer or kv_consumer.")
    parallel = vllm_config.parallel_config
    tp_size = parallel.tensor_parallel_size
    if tp_size not in SEPARATE_MLA_PD_TP_SIZES:
        raise AssertionError(f"separate_mla PD requires local TP in {SEPARATE_MLA_PD_TP_SIZES}.")
    for name in ("pipeline_parallel_size", "prefill_context_parallel_size", "decode_context_parallel_size"):
        if getattr(parallel, name, 1) != 1:
            raise AssertionError("separate_mla PD requires PP=PCP=DCP=1.")
    for role in ("prefill", "decode"):
        topology = transfer.get_from_extra_config(role, {})
        if not isinstance(topology, dict) or topology.get("tp_size") != tp_size:
            raise AssertionError(
                f"separate_mla PD requires {role}.tp_size={tp_size} in kv_connector_extra_config."
            )
        if topology.get("pp_size", 1) != 1:
            raise AssertionError(f"separate_mla PD requires {role}.pp_size=1.")


def separate_mla_pd_layout(enabled: bool, tp_size: int, tp_rank: int) -> dict[str, int] | None:
    """Advertise the local TP rank; parity determines its MLA/LI role."""
    if not enabled:
        return None
    if tp_size not in SEPARATE_MLA_PD_TP_SIZES or not 0 <= tp_rank < tp_size:
        raise ValueError(f"Invalid separate_mla PD topology: TP={tp_size}, rank={tp_rank}.")
    return {"version": SEPARATE_MLA_PD_LAYOUT_VERSION, "tp_size": tp_size, "tp_rank": tp_rank}


def validate_separate_mla_pd_peer(local: dict[str, int] | None, remote: dict[str, int] | None) -> None:
    """Validate before publishing remote addresses or reading any KV bytes."""
    if local is None and remote is None:
        return
    if local is None or remote is None:
        raise RuntimeError("Mooncake separate_mla PD requires both P and D to enable separate_mla.")
    for layout in (local, remote):
        if (
            layout.get("version") != SEPARATE_MLA_PD_LAYOUT_VERSION
            or layout.get("tp_size") not in SEPARATE_MLA_PD_TP_SIZES
            or not isinstance(layout.get("tp_rank"), int)
            or not 0 <= layout["tp_rank"] < layout["tp_size"]
        ):
            raise RuntimeError(f"Unsupported Mooncake separate_mla PD layout: {layout}.")
    if local != remote:
        raise RuntimeError(f"Mooncake separate_mla PD requires identical TP ranks: local={local}, remote={remote}.")
