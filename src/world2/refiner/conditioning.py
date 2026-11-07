"""Proxy-video + context-view conditioning for the refiner DiT (ADR-011).

The condition is concatenated to the noisy latents along the channel axis, as Wan 2.1 I2V does with
its image latents: ``[x_t (z) | proxy latents (z) | context-view latent broadcast over time (z)]``
→ ``3 z`` channels. The DiT's ``patch_embedding`` (a Conv3d, kernel = stride = patch size) is widened
to ``3 z`` input channels with the pretrained weights on the first ``z`` channels and **zeros** on the
new ones, so at step 0 the network is exactly the text-to-video model and the conditioning path is
learned from zero together with the LoRA. No ControlNet copy, no extra blocks: ≈ 0.3 M new
parameters for Wan 1.3B (inner 1536 × 32 channels × 4 patch cells).
"""

from __future__ import annotations

import torch
from torch import nn


def expand_patch_embedding(transformer: nn.Module, extra_channels: int) -> nn.Conv3d:
    """Replace ``transformer.patch_embedding`` by a Conv3d taking ``extra_channels`` more input
    channels (zero-initialised, trainable, fp32 master weights). Returns the new layer."""
    old = transformer.patch_embedding
    assert isinstance(old, nn.Conv3d), type(old)
    new = nn.Conv3d(
        old.in_channels + extra_channels,
        old.out_channels,
        kernel_size=old.kernel_size,  # type: ignore[arg-type]
        stride=old.stride,  # type: ignore[arg-type]
        padding=old.padding,  # type: ignore[arg-type]
        bias=old.bias is not None,
        device=old.weight.device,
        dtype=torch.float32,
    )
    with torch.no_grad():
        new.weight.zero_()
        new.weight[:, : old.in_channels] = old.weight.float()
        if old.bias is not None and new.bias is not None:
            new.bias.copy_(old.bias.float())
    new.weight.requires_grad_(True)
    if new.bias is not None:
        new.bias.requires_grad_(True)
    transformer.patch_embedding = new
    return new


def build_condition(proxy_latents: torch.Tensor, context_latent: torch.Tensor) -> torch.Tensor:
    """``(B, z, f, h, w)`` proxy latents + ``(B, z, 1, h, w)`` context-view latent → ``(B, 2 z, f, h, w)``."""
    f = proxy_latents.shape[2]
    ctx = context_latent[:, :, :1].expand(-1, -1, f, -1, -1)
    return torch.cat([proxy_latents, ctx], dim=1)


def with_condition(x_t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
    return torch.cat([x_t, cond.to(x_t.dtype)], dim=1)
