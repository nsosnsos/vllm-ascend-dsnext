# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Full-head attention followed by group-aligned O-projection TP."""


def validate_o_proj_tp_layout(num_heads: int, num_groups: int, tp_size: int) -> None:
    if tp_size <= 1:
        raise ValueError("low_latency_tp requires tensor_parallel_size > 1")
    if num_heads <= 0 or num_groups <= 0 or num_heads % num_groups or num_groups % tp_size:
        raise ValueError(
            "low_latency_tp requires heads divisible by O groups and O groups divisible by TP: "
            f"heads={num_heads}, groups={num_groups}, tp_size={tp_size}"
        )


def select_o_proj_heads(output, *, num_heads: int, tp_size: int, tp_rank: int):
    """Select complete, contiguous O groups without communicating Q or KV."""
    if output.ndim != 3 or output.shape[1] != num_heads:
        raise ValueError("low_latency_tp expects full-head attention output in TND layout")
    if tp_size <= 0 or num_heads % tp_size or not 0 <= tp_rank < tp_size:
        raise ValueError("Invalid O-projection TP head partition")
    heads_per_rank = num_heads // tp_size
    return output[:, tp_rank * heads_per_rank : (tp_rank + 1) * heads_per_rank].contiguous()
