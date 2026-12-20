"""Single-camera gsplat training with ordered pixel gradients and repeatable sampling.

Projection, spherical harmonics and alpha compositing use gsplat's CUDA operators.
The MCMC strategy consumes no per-pixel metadata.
"""

from __future__ import annotations

import math
from typing import Any

import torch
from torch.overrides import TorchFunctionMode


class OrderedSampling(TorchFunctionMode):
    """Use the checkpointed CPU generator for gsplat's multinomial draws.

    CUDA sampling can select different rows even with identical weights and RNG
    state. Scope this override to the strategy update in the current thread.
    Leave the noise injection and the rest of gsplat's MCMC update on device.
    """

    def __torch_function__(
        self, func: Any, types: Any, args: tuple[Any, ...] = (), kwargs: dict[str, Any] | None = None
    ) -> Any:
        if func is torch.multinomial and args and args[0].is_cuda:
            weights, *rest = args
            return torch.multinomial(weights.cpu(), *rest, **(kwargs or {})).to(weights.device)
        return func(*args, **(kwargs or {}))


class _PerTile(torch.autograd.Function):
    """Gather one row per intersection. Sum the gradients in tile order, including empty segments."""

    @staticmethod
    def forward(ctx: Any, rows: torch.Tensor, indices: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(indices, counts)
        return torch.index_select(rows, 0, indices)

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> tuple[torch.Tensor, None, None]:
        indices, counts = ctx.saved_tensors
        if not indices.numel():
            return grad.new_zeros((counts.numel(), grad.shape[1])), None, None
        order = torch.argsort(indices, stable=True)
        by_gaussian = torch.index_select(grad, 0, order)
        # isect_tiles computed both lengths and indices in the same call.
        reduced = torch.segment_reduce(by_gaussian, "sum", lengths=counts, unsafe=True)
        return reduced, None, None


def ordered_rasterization(
    means: torch.Tensor,
    quats: torch.Tensor,
    scales: torch.Tensor,
    opacities: torch.Tensor,
    colors: torch.Tensor,
    viewmat: torch.Tensor,
    intrinsics: torch.Tensor,
    width: int,
    height: int,
    *,
    sh_degree: int,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Unpacked pinhole RGB for one camera. Keep gsplat imports off the CPU path."""
    import gsplat

    if viewmat.shape != (1, 4, 4) or intrinsics.shape != (1, 3, 3):
        raise ValueError("ordered rasterization requires exactly one camera")
    radii, xy, depth, conic, _ = gsplat.fully_fused_projection(
        means, None, quats, scales, viewmat, intrinsics, width, height, opacities=opacities
    )
    directions = means[None] - torch.inverse(viewmat)[:, None, :3, 3]
    # Each colour channel atomically adds a derivative to the same direction.
    # Split the three contributions into a pair and a singleton, then let
    # autograd add the two gradients. Keep the gradient to means in both.
    active = (radii > 0).all(dim=-1)
    rgb = gsplat.spherical_harmonics(sh_degree, directions, colors[None], masks=active)
    if sh_degree > 0:
        blue = gsplat.spherical_harmonics(sh_degree, directions, colors[None], masks=active)
        rgb = torch.cat((rgb[..., :2], blue[..., 2:]), dim=-1)
    rgb = (rgb + 0.5).clamp_min(0.0)

    # gsplat 1.5.3 accumulates one value per warp per intersection. An 8x8
    # tile has just two warps. Either order gives the same two-term sum from
    # zero. Distinct rows prevent races between tiles touching the same splat.
    tile = 8
    cols, rows = math.ceil(width / tile), math.ceil(height / tile)
    counts, keys, indices = gsplat.isect_tiles(xy, radii, depth, tile, cols, rows, n_images=1)
    offsets = gsplat.isect_offset_encode(keys, 1, cols, rows)
    packed = torch.cat((xy[0], conic[0], rgb[0], opacities[:, None]), dim=-1)
    unique = _PerTile.apply(packed, indices, counts.reshape(-1))
    ids = torch.arange(indices.numel(), dtype=indices.dtype, device=indices.device)
    pixels, alpha = gsplat.rasterize_to_pixels(
        unique[None, :, :2],
        unique[None, :, 2:5],
        unique[None, :, 5:8],
        unique[None, :, 8],
        width,
        height,
        tile,
        offsets,
        ids,
    )
    return pixels, alpha, {"means2d": xy, "radii": radii}
