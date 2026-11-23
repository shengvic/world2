"""A configurable projection filter avoids front-biased depths on dense oblique surfaces."""

import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from world2.common.budget import TimeBudget
from world2.common.camera import Camera
from world2.common.paths import Workspace
from world2.render.backend import CpuSplatRenderer, GsplatRenderer
from world2.render.mesh2splat import surface_gaussians
from world2.stages import StageContext


def test_stage_smoothing_reduces_oblique_plane_depth_bias(tmp_path: Path) -> None:
    cam = replace(Camera.look_at("plane", [2.64, 2.1, 2.2], [0, 0, 0], 256, 192), w=32, h=24, cx=16, cy=12)
    spacing = 0.03
    u = np.arange(-1.0 + spacing / 2, 1.0, spacing)
    x, y = np.meshgrid(u, u, indexing="ij")
    xyz = np.stack([x.ravel(), y.ravel(), np.zeros(x.size)], axis=-1)
    gs = surface_gaussians(xyz, np.broadcast_to([0, 0, 1], xyz.shape), np.array([0.6, 0.6, 0.6]), spacing)
    rays = cam.ray_dirs()
    depth = -cam.position[2] / rays[..., 2] * (rays @ cam.R.T)[..., 2]
    baseline = CpuSplatRenderer().render(gs, cam)
    context = StageContext(
        "rollouts", "simroom", {"renderer": "cpu", "renderer_eps2d": 0.05}, Workspace(tmp_path), TimeBudget.unlimited()
    )
    candidate = context.renderer().render(gs, cam)
    assert np.median(abs(baseline.depth - depth)) > 0.02
    assert np.median(abs(candidate.depth - depth)) < 0.02
    assert candidate.alpha.min() > 0.98


@pytest.mark.parametrize("renderer", [CpuSplatRenderer, GsplatRenderer])
@pytest.mark.parametrize("value", [-0.1, float("inf"), float("nan")])
def test_smoothing_rejects_invalid_values(renderer, value: float) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(ValueError, match="eps2d"):
        renderer(eps2d=value)


def test_cuda_adapter_forwards_explicit_projection_filter(monkeypatch: pytest.MonkeyPatch) -> None:
    from world2.recon.gaussians import GaussianSet

    # CUDA is external to CPU CI. Keep our real renderer; substitute only the gsplat boundary.
    def rasterization(*args, eps2d, **kwargs):  # type: ignore[no-untyped-def]
        w, h = args[7:9]
        out = torch.zeros(1, h, w, 4)
        out[..., 3] = eps2d
        return out, torch.ones(1, h, w, 1), {}

    monkeypatch.setitem(sys.modules, "gsplat", SimpleNamespace(rasterization=rasterization))
    gs = GaussianSet.from_points(np.array([[0.0, 0.0, 1.0]]), np.ones((1, 3)), 0.03)
    cam = Camera("test", 2, 2, 10, 10, 1, 1, np.eye(3), np.zeros(3))
    out = GsplatRenderer(device="cpu", eps2d=0.05).render(gs, cam)
    assert np.allclose(out.depth, 0.05)
