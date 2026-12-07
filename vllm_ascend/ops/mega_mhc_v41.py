# SPDX-License-Identifier: Apache-2.0
"""DeepGEMM-Ascend MegaMHC adapter for shifted DeepSeek V4.1 mHC."""

from dataclasses import dataclass

import torch
from torch import nn


@dataclass
class MegaMHCLazyPost:
    """Post state produced by one sub-layer and consumed by the next MegaMHC call."""

    residual: torch.Tensor
    post_mix: torch.Tensor
    comb_res_mix: torch.Tensor
    pre_mix: torch.Tensor


@torch.library.custom_op("vllm_ascend::mega_mhc", mutates_args=())
def _mega_mhc_custom_op(
    x: torch.Tensor,
    residual: torch.Tensor,
    prev_mix: torch.Tensor,
    post_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
    hc_fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rmsnorm_weight: torch.Tensor,
    hc_mult: int,
    hc_norm_eps: float,
    hc_pre_eps: float,
    hc_post_scale: float,
    sinkhorn_eps: float,
    num_sinkhorn_iters: int,
    rmsnorm_eps: float,
    rmsnorm_scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Execute the opaque CANN MegaMHC kernel behind a compiler-visible custom op.

    The DeepGEMM pybind11 entrypoint is deliberately called only inside this
    implementation. Dynamo sees the registered custom op rather than trying
    to trace through DeepGEMM's decorate_context wrapper and C++ extension.
    All output buffers are allocated here and are owned by the returned tuple.
    """
    import deep_gemm

    new_residual = torch.empty_like(residual)
    new_prev_mix = torch.empty_like(prev_mix)
    new_post_mix = torch.empty_like(post_mix)
    new_comb_res_mix = torch.empty_like(comb_res_mix)
    y_bf16 = torch.empty_like(x, dtype=torch.bfloat16)

    deep_gemm.mega_mhc(
        x,
        residual,
        prev_mix,
        post_mix,
        comb_res_mix,
        fn=hc_fn,
        mix_scales=hc_scale,
        mix_bases=hc_base,
        hc_mult=hc_mult,
        hc_norm_eps=hc_norm_eps,
        hc_pre_eps=hc_pre_eps,
        hc_post_scale=hc_post_scale,
        sinkhorn_eps=sinkhorn_eps,
        num_sinkhorn_iters=num_sinkhorn_iters,
        rmsnorm_weight=rmsnorm_weight,
        rmsnorm_eps=rmsnorm_eps,
        rmsnorm_scale=rmsnorm_scale,
        new_residual=new_residual,
        new_prev_mix=new_prev_mix,
        new_post_mix=new_post_mix,
        new_comb_res_mix=new_comb_res_mix,
        y_bf16=y_bf16,
        y_fp8=None,
        y_gemm_sf=None,
        y_routed_sf=None,
        y_shared_sf=None,
        shared_sf_block_m=0,
    )
    return y_bf16, new_residual, new_prev_mix, new_post_mix, new_comb_res_mix


@_mega_mhc_custom_op.register_fake
def _mega_mhc_custom_op_fake(
    x: torch.Tensor,
    residual: torch.Tensor,
    prev_mix: torch.Tensor,
    post_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
    hc_fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rmsnorm_weight: torch.Tensor,
    hc_mult: int,
    hc_norm_eps: float,
    hc_pre_eps: float,
    hc_post_scale: float,
    sinkhorn_eps: float,
    num_sinkhorn_iters: int,
    rmsnorm_eps: float,
    rmsnorm_scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Describe output metadata without executing the device-specific kernel."""
    return (
        torch.empty_like(x, dtype=torch.bfloat16),
        torch.empty_like(residual),
        torch.empty_like(prev_mix),
        torch.empty_like(post_mix),
        torch.empty_like(comb_res_mix),
    )


@torch.no_grad()
def mega_mhc_post_pre_norm(
    *,
    x: torch.Tensor,
    lazy_post: MegaMHCLazyPost,
    hc_fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    hc_mult: int,
    hc_norm_eps: float,
    hc_pre_eps: float,
    hc_post_scale: float,
    sinkhorn_eps: float,
    num_sinkhorn_iters: int,
    layer_norm: nn.Module,
) -> tuple[torch.Tensor, MegaMHCLazyPost]:
    """Fuse previous HC Post, current HC Pre and current RMSNorm in DeepGEMM-Ascend.

    The custom-op boundary keeps the pybind11 implementation opaque to Dynamo.
    Its fake implementation supplies output metadata for tracing; the real
    DeepGEMM/CANN kernel still executes during eager dispatch and graph capture.
    """
    if x.ndim != 2 or lazy_post.residual.ndim != 3:
        raise ValueError("MegaMHC expects x [T,H] and residual [T,hc_mult,H]")
    num_tokens, hidden_size = x.shape
    if lazy_post.residual.shape != (num_tokens, hc_mult, hidden_size):
        raise ValueError("MegaMHC lazy residual shape does not match x and hc_mult")
    shifted_prev_mix = lazy_post.pre_mix
    if shifted_prev_mix.shape != (num_tokens, hc_mult, 1):
        raise ValueError("MegaMHC shifted pre-mix must have shape [T,hc_mult,1]")

    y, new_residual, new_prev_mix, new_post_mix, new_comb_res_mix = _mega_mhc_custom_op(
        x,
        lazy_post.residual,
        shifted_prev_mix,
        lazy_post.post_mix,
        lazy_post.comb_res_mix,
        hc_fn,
        hc_scale,
        hc_base,
        layer_norm.weight,
        hc_mult,
        hc_norm_eps,
        hc_pre_eps,
        hc_post_scale,
        sinkhorn_eps,
        num_sinkhorn_iters,
        layer_norm.variance_epsilon,
        float(getattr(layer_norm, "out_scale", 1.0)),
    )
    return y, MegaMHCLazyPost(
        residual=new_residual,
        post_mix=new_post_mix,
        comb_res_mix=new_comb_res_mix,
        pre_mix=new_prev_mix,
    )
