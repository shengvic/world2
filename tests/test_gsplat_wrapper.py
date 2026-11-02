"""The gsplat wrapper, exercised with a fake ``gsplat`` module (no CUDA here)."""

from __future__ import annotations

import sys
import types
from typing import Any

import torch

from world2.capture.synthetic import SimRoomSpec, make_simroom
from world2.render.backend import GsplatRenderer


def test_gsplat_renderer_composites_background_itself(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    # gsplat 1.5.3 asserts a wrong `backgrounds` shape in packed mode (smoke kernel v4 failed on it),
    # so the wrapper must not pass one and must composite like CpuSplatRenderer.
    room = make_simroom(SimRoomSpec(image_w=32, image_h=24, spacing=0.5))
    cam = room.cameras[0]
    seen: dict[str, Any] = {}

    def fake_rasterization(means, quats, scales, opacities, colors, viewmats, Ks, width, height, **kw):  # type: ignore[no-untyped-def]
        seen.update(kw)
        assert means.shape[0] == colors.shape[0] and viewmats.shape == (1, 4, 4) and Ks.shape == (1, 3, 3)
        g = torch.Generator().manual_seed(0)
        seen["out"] = torch.rand(1, height, width, 4, generator=g)
        seen["alphas"] = torch.rand(1, height, width, 1, generator=g)
        return seen["out"], seen["alphas"], {}

    mod = types.ModuleType("gsplat")
    mod.rasterization = fake_rasterization  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "gsplat", mod)

    bg = torch.tensor([0.9, 0.5, 0.1])
    rgb, depth, alpha = GsplatRenderer(device="cpu").render_torch(room.gaussians, cam, background=bg)
    out, alphas = seen["out"], seen["alphas"]
    assert "backgrounds" not in seen and seen["render_mode"] == "RGB+ED" and seen["packed"] is True
    assert rgb.shape == (cam.h, cam.w, 3) and torch.allclose(rgb, out[0, ..., :3] + (1 - alphas[0]) * bg)
    assert torch.equal(depth, out[0, ..., 3]) and torch.equal(alpha, alphas[0, ..., 0])

    rgb0, _, _ = GsplatRenderer(device="cpu").render_torch(room.gaussians, cam)  # default background: black
    assert torch.allclose(rgb0, out[0, ..., :3])
