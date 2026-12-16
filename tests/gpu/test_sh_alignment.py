"""Exercise full directional colour in the CUDA rasterizer before learning from a new proxy."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

from world2.common.camera import Camera
from world2.recon.gaussians import GaussianSet
from world2.render.backend import GsplatRenderer


def render_check() -> dict[str, float]:
    rng = np.random.default_rng(2206)
    xyz = rng.uniform(-0.7, 0.7, (79, 3))
    gs = GaussianSet.from_points(xyz, rng.uniform(0.3, 0.7, xyz.shape), sh_degree=3, scale=0.13)
    gs.shN[:] = torch.as_tensor(rng.normal(0, 0.10, tuple(gs.shN.shape)))
    gs.opacities_logit.fill_(2)
    gs.scales_log[:, 0] -= 0.6
    T = np.eye(4)
    scale = 1.7
    T[:3, :3] = Rotation.from_rotvec([0.63, -1.21, 1.53]).as_matrix() * scale
    T[:3, 3] = [0.45, 0.1, 1.1]
    aligned = gs.aligned_to_world(T)
    broken = gs.transformed(T, rotate_sh=False)
    renderer = GsplatRenderer()
    rows = []
    for eye in [[2.1, 0.9, 0.5], [1.9, -1.4, 0.2], [-2.1, -1.1, 1.3]]:
        cam = Camera.look_at("frame", eye, [0, 0, 0], 128, 96, 60)
        ref = renderer.render(gs, cam)
        out = renderer.render(aligned, cam.transformed(T))
        old = renderer.render(broken, cam.transformed(T))
        mask = (ref.alpha > 0.1) & (out.alpha > 0.1)
        assert mask.sum() > 100
        rows.append(
            [
                np.abs(ref.rgb - out.rgb).mean(),
                np.abs(ref.alpha - out.alpha).mean(),
                np.abs(ref.depth[mask] - out.depth[mask] / scale).mean(),
                np.abs(ref.rgb - old.rgb).mean(),
            ]
        )
    rgb, alpha, depth, _ = np.max(rows, axis=0)
    control = np.min(rows, axis=0)[3]
    return dict(
        max_view_rgb_mae=float(rgb),
        max_view_alpha_mae=float(alpha),
        max_view_depth_mae=float(depth),
        min_control_rgb_mae=float(control),
    )


def check_result(result: dict[str, float]) -> None:
    # A numerical self-consistency check. The unrotated control must expose the original fault in every view.
    assert result["min_control_rgb_mae"] > 1e-3, result
    assert result["max_view_rgb_mae"] < 1e-4, result
    assert result["max_view_alpha_mae"] < 1e-4, result
    assert result["max_view_depth_mae"] < 1e-4, result


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_full_sh_frame_change() -> None:
    check_result(render_check())


if __name__ == "__main__":
    result = render_check()
    Path(sys.argv[1]).write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(result, flush=True)
    check_result(result)
