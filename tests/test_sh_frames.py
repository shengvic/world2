"""Photometric invariants of a change of world coordinates, independent of the CPU DC-only renderer."""

from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

from world2.common.camera import Camera
from world2.recon.gaussians import GaussianSet


def _scene(degree: int) -> GaussianSet:
    rng = np.random.default_rng(2206)
    xyz = rng.uniform(-0.75, 0.75, (53, 3))
    gs = GaussianSet.from_points(xyz, rng.uniform(0.25, 0.75, xyz.shape), sh_degree=degree, scale=0.13)
    gs.shN[:] = torch.as_tensor(rng.normal(0, 0.08, tuple(gs.shN.shape)), dtype=gs.shN.dtype)
    gs.object_ids[:] = torch.arange(len(gs)) % 4
    return gs


def _rgb(gs: GaussianSet, camera: Camera) -> np.ndarray:
    # The signed Cartesian 3DGS basis (first band is -y, z, -x). No fitting or rotation code here.
    d = gs.means.numpy() - camera.position
    x, y, z = (d / np.linalg.norm(d, axis=1, keepdims=True)).T
    Y = np.stack(
        [
            -0.488602512 * y,
            0.488602512 * z,
            -0.488602512 * x,
            1.09254843 * x * y,
            -1.09254843 * y * z,
            0.315391565 * (3 * z * z - 1),
            -1.09254843 * z * x,
            0.546274215 * (x * x - y * y),
            -0.59004359 * y * (3 * x * x - y * y),
            2.890611443 * x * y * z,
            -0.457045799 * y * (5 * z * z - 1),
            0.373176333 * z * (5 * z * z - 3),
            -0.457045799 * x * (5 * z * z - 1),
            1.445305721 * z * (x * x - y * y),
            -0.59004359 * x * (x * x - 3 * y * y),
        ],
        axis=1,
    )
    return (
        0.5 + 0.282094792 * gs.sh0.numpy()[:, 0, :] + np.einsum("nk,nkc->nc", Y[:, : gs.shN.shape[1]], gs.shN.numpy())
    )


def _similarity() -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = Rotation.from_rotvec([0.62, -1.22, 1.53]).as_matrix() * 1.7
    T[:3, 3] = [0.3, -0.8, 1.5]
    return T


@pytest.mark.parametrize("degree", [0, 1, 2, 3])
def test_reframing_camera_and_splats_preserves_directional_rgb(degree: int) -> None:
    # Leaving the directional bands in the old frame, using R instead of R^T, or mixing bands fails this.
    gs = _scene(degree)
    original = gs.clone()
    T = _similarity()
    moved = gs.transformed(T)
    assert torch.equal(moved.sh0, original.sh0)
    assert torch.equal(moved.object_ids, original.object_ids)
    assert torch.equal(gs.shN, original.shN)
    for eye in [[2.0, 1.0, 0.4], [-1.7, -0.4, 2.4], [0.6, 2.0, -1.2]]:
        cam = Camera.look_at("check", eye, [0, 0, 0], 128, 96, 60)
        aligned = cam.transformed(T)
        uv, z = cam.project(gs.means.numpy())
        moved_uv, moved_z = aligned.project(moved.means.numpy())
        np.testing.assert_allclose(moved_uv, uv, atol=4e-5)
        np.testing.assert_allclose(moved_z, 1.7 * z, atol=2e-6)
        np.testing.assert_allclose(_rgb(moved, aligned), _rgb(original, cam), atol=2e-6)
    torch.testing.assert_close(moved.transformed(np.linalg.inv(T)).shN, gs.shN, atol=2e-6, rtol=0)


def test_directional_colour_is_a_single_bake_in_proxy_and_ply(tmp_path: Path) -> None:
    gs = _scene(3)
    T = _similarity()
    aligned = gs.aligned_to_world(T)
    aligned.save_pt(tmp_path / "proxy.pt")
    loaded = GaussianSet.load_pt(tmp_path / "proxy.pt")
    assert loaded.meta["sh_frame"] == "world2.world-sh/1"
    assert "sh_frame" not in gs.meta
    with pytest.raises(ValueError, match="already"):
        loaded.aligned_to_world(T)
    loaded.save_ply(tmp_path / "export.ply")
    cam = Camera.look_at("check", [3, 2, 1], [0, 0, 0], 96, 72, 60)
    exported = GaussianSet.load_ply(tmp_path / "export.ply")
    np.testing.assert_allclose(_rgb(exported, cam.transformed(T)), _rgb(gs, cam), atol=2e-6)


def test_translation_and_scale_leave_sh_bit_exact() -> None:
    gs = _scene(3)
    T = np.diag([2.8, 2.8, 2.8, 1.0])
    T[:3, 3] = [0.4, 0.3, -0.5]
    assert torch.equal(gs.transformed(T).shN, gs.shN)


def test_reject_reflection_and_shear_in_alignment() -> None:
    for bad in (np.diag([-1.0, 1.0, 1.0, 1.0]), np.diag([2.0, 1.0, 1.0, 1.0]), np.diag([0.0, 0.0, 0.0, 1.0])):
        with pytest.raises(ValueError, match="similarity"):
            _scene(3).transformed(bad)
