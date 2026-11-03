import numpy as np
import torch

from world2.recon.gaussians import GaussianSet
from world2.render.backend import CpuSplatRenderer, seg_from_channels
from world2.render.mesh2splat import box_to_gaussians, program_to_gaussians


def test_ply_and_pt_roundtrip(tmp_path) -> None:  # type: ignore[no-untyped-def]
    gs = GaussianSet.from_points(
        np.random.default_rng(0).normal(size=(50, 3)), np.random.default_rng(1).uniform(size=(50, 3)), 0.03, sh_degree=1
    )
    gs.save_ply(tmp_path / "a.ply")
    back = GaussianSet.load_ply(tmp_path / "a.ply")
    assert torch.allclose(back.means, gs.means) and torch.allclose(back.shN, gs.shN) and back.sh_degree == 1
    gs.save_pt(tmp_path / "a.pt")
    assert torch.allclose(GaussianSet.load_pt(tmp_path / "a.pt").quats, gs.quats)


def test_transform_and_concat() -> None:
    gs = box_to_gaussians(
        np.array([1, 1, 1.0]), np.zeros(3), np.array([1, 0, 0, 0.0]), np.array([1, 0, 0.0]), spacing=0.5, object_id=3
    )
    T = np.eye(4)
    T[:3, 3] = [1, 2, 3]
    moved = gs.transformed(T)
    assert torch.allclose(moved.means - gs.means, torch.tensor([1.0, 2.0, 3.0]).expand_as(gs.means))
    both = GaussianSet.concat([gs, moved])
    assert len(both) == 2 * len(gs) and (both.object_ids == 3).all()
    assert len(both.by_object(3)) == len(both)


def test_composite_background_matches_cpu_renderer_background(renderer: CpuSplatRenderer) -> None:
    """The gsplat path composites the background itself; it must equal the CPU renderer's own."""
    import torch

    from world2.render.backend import composite_background

    rgb = torch.rand(5, 7, 3)
    alpha = torch.rand(5, 7)
    bg = torch.tensor([0.2, 0.5, 0.9])
    out = composite_background(rgb * alpha[..., None], alpha, bg)
    expect = rgb * alpha[..., None] + (1 - alpha)[..., None] * bg
    assert torch.allclose(out, expect)
    assert torch.allclose(composite_background(torch.zeros(2, 2, 3), torch.zeros(2, 2), bg)[1, 1], bg)


def test_cpu_renderer_renders_box_in_front(renderer: CpuSplatRenderer) -> None:
    from world2.common.camera import Camera

    gs = box_to_gaussians(
        np.array([1, 1, 1.0]), np.array([0, 0, 0.5]), np.array([1, 0, 0, 0.0]), np.array([0.2, 0.9, 0.2]), spacing=0.08
    )
    cam = Camera.look_at("c", [3, 0, 1.0], [0, 0, 0.5], 64, 48, 60)
    out = renderer.render(gs, cam, background=np.array([0, 0, 0.0]))
    centre = out.rgb[24, 32]
    assert centre[1] > 0.5 and out.alpha[24, 32] > 0.5
    assert 2.0 < out.depth[24, 32] < 3.2  # the near face is 2.5 m away
    assert out.alpha[0, 0] < 0.1  # background corner is empty


def test_seg_channels_argmax(simroom, renderer: CpuSplatRenderer) -> None:  # type: ignore[no-untyped-def]
    from world2.capture.synthetic import id_colors

    gs = simroom.gaussians
    onehot = id_colors(gs, simroom.id_list)
    out = renderer.render(gs, simroom.cameras[0], colors=onehot)
    seg = seg_from_channels(out.rgb, [-1, *simroom.id_list], out.alpha)
    ids = set(np.unique(seg).tolist())
    assert -1 in ids and len(ids & set(simroom.id_list)) >= 3


def test_program_to_gaussians_modes(simroom) -> None:  # type: ignore[no-untyped-def]
    prox = program_to_gaussians(simroom.program, spacing=0.3, mode="proxy")
    ids = program_to_gaussians(simroom.program, spacing=0.3, mode="ids", include_room=False)
    assert (ids.object_ids >= 0).all() and len(prox) > len(ids)
