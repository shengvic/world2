"""Kaggle T4 control for the single-camera ordered reduction used during reconstruction."""

from __future__ import annotations

import json

import pytest
import torch

from world2.recon.ordered import ordered_rasterization


def parity() -> dict[str, float]:
    from gsplat import rasterization

    # Mixed depths and tile crossings, a partial last tile, culled splats and all four SH bands.
    generator = torch.Generator().manual_seed(13)
    n = 4096
    xyz = torch.randn(n, 3, generator=generator)
    xyz[:, 2] += 3
    values = [
        xyz,
        torch.randn(n, 4, generator=generator),
        0.01 + 0.13 * torch.rand(n, 3, generator=generator),
        torch.rand(n, generator=generator),
        0.15 * torch.randn(n, 16, 3, generator=generator),
    ]
    view = torch.eye(4, device="cuda")[None]
    intrinsics = torch.tensor([[150, 0, 76], [0, 153, 55], [0, 0, 1]], dtype=torch.float, device="cuda")[None]

    def render(*, ordered: bool) -> list[torch.Tensor]:
        tensors = [x.cuda().requires_grad_() for x in values]
        args = (*tensors, view, intrinsics, 153, 111)
        if ordered:
            rgb, alpha, _ = ordered_rasterization(*args, sh_degree=3)
        else:
            rgb, alpha, _ = rasterization(*args, sh_degree=3, packed=False, tile_size=8)
        loss = (rgb.square().sum() + 0.1 * alpha.sum()) / 1000
        return [rgb.detach(), alpha.detach(), *torch.autograd.grad(loss, tensors)]

    ref = render(ordered=False)
    ordered = render(ordered=True)
    again = render(ordered=True)
    print("Repeat differences", [int((a != b).sum()) for a, b in zip(ordered, again, strict=True)], flush=True)
    differences = {}
    for i, key in enumerate(("rgb", "alpha", "means", "quats", "scales", "opacities", "sh")):
        assert torch.isfinite(ordered[i]).all() and torch.equal(ordered[i], again[i]), key
        if i < 2:
            assert torch.equal(ordered[i], ref[i]), key
        else:
            torch.testing.assert_close(ordered[i], ref[i], atol=2e-6, rtol=1e-4)
        differences[key] = float((ref[i] - ordered[i]).abs().max())
    return differences


@pytest.mark.gpu
def test_gradient_order_and_parity() -> None:
    parity()


if __name__ == "__main__":
    print(json.dumps(parity(), allow_nan=False))
