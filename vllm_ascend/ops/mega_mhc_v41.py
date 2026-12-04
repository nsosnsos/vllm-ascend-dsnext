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

    The CANN implementation writes all intermediate HC state into caller-owned
    tensors. Keep this adapter limited to tensor preparation and state handoff;
    the actual fused kernel remains in the installed DeepGEMM-Ascend package.
    """
    import deep_gemm

    if x.ndim != 2 or lazy_post.residual.ndim != 3:
        raise ValueError("MegaMHC expects x [T,H] and residual [T,hc_mult,H]")
    num_tokens, hidden_size = x.shape
    if lazy_post.residual.shape != (num_tokens, hc_mult, hidden_size):
        raise ValueError("MegaMHC lazy residual shape does not match x and hc_mult")
    shifted_prev_mix = lazy_post.pre_mix
    if shifted_prev_mix.shape != (num_tokens, hc_mult, 1):
        raise ValueError("MegaMHC shifted pre-mix must have shape [T,hc_mult,1]")

    new_residual = torch.empty_like(lazy_post.residual)
    new_prev_mix = torch.empty_like(shifted_prev_mix)
    new_post_mix = torch.empty_like(lazy_post.post_mix)
    new_comb_res_mix = torch.empty_like(lazy_post.comb_res_mix)
    y_bf16 = torch.empty_like(x, dtype=torch.bfloat16)

    deep_gemm.mega_mhc(
        x,
        lazy_post.residual,
        shifted_prev_mix,
        lazy_post.post_mix,
        lazy_post.comb_res_mix,
        fn=hc_fn,
        mix_scales=hc_scale,
        mix_bases=hc_base,
        hc_mult=hc_mult,
        hc_norm_eps=hc_norm_eps,
        hc_pre_eps=hc_pre_eps,
        hc_post_scale=hc_post_scale,
        sinkhorn_eps=sinkhorn_eps,
        num_sinkhorn_iters=num_sinkhorn_iters,
        rmsnorm_weight=layer_norm.weight,
        rmsnorm_eps=layer_norm.variance_epsilon,
        rmsnorm_scale=getattr(layer_norm, "out_scale", 1.0),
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
    return y_bf16, MegaMHCLazyPost(
        residual=new_residual,
        post_mix=new_post_mix,
        comb_res_mix=new_comb_res_mix,
        pre_mix=new_prev_mix,
    )
