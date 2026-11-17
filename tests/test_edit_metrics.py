"""S3 slice 3: edit measurements, the stable tie order of the CPU renderer and the edit cameras (S3-A6).

Rulings 11–13, 15, 16, 21, 28. Fixture `edit_room` (ruling 23): IDs chair 2, cabinet 3, table 4, bin 6, box 7;
`edit_room_fine` is used by the two A6 tests only.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
import torch

from world2.capture.synthetic import SimRoomSpec
from world2.common.camera import Camera
from world2.eval.edit_metrics import (
    LOCALITY_MIN_DB,
    PSNR_CAP_DB,
    dilate,
    hole_fraction,
    locality_psnr,
    order_check_psnr_db,
    psnr,
    residue_ratio,
)
from world2.proxy.edit import EditFile, apply_edits, edited_ids
from world2.proxy.program import SceneProgram
from world2.recon.gaussians import GaussianSet
from world2.render.backend import CpuSplatRenderer, RenderOutput
from world2.render.edit import edit_splats
from world2.render.edit_clips import (
    ClipConfig,
    absent_side,
    crosses,
    drive_candidates,
    drive_endpoints,
    drive_sites,
    edit_camera_grids,
    edit_site,
    orbit_cameras,
    primary_site,
    proxy_masks,
    render_views,
    renderer_device,
    renderer_kind,
    site_target,
    site_waypoint,
    snap_endpoint,
)
from world2.render.mesh2splat import program_to_gaussians
from world2.sim.rollout import robot_grid

EditRoom = tuple[SimRoomSpec, SceneProgram, GaussianSet]
AddInterior = Callable[[GaussianSet, SceneProgram, int, int, int], GaussianSet]
BOX_MOVE: dict[str, Any] = {"op": "move", "id": 7, "by": {"dpos": [0.6, -0.6]}}
BG = np.array([0.9, 0.9, 0.9])
COARSE = ClipConfig(orbit_views=8, image_w=48, image_h=36)
FINE = ClipConfig(orbit_views=8, image_w=64, image_h=48)


def _file(program: SceneProgram, ops: list[dict[str, Any]]) -> EditFile:
    return EditFile.model_validate(
        {"schema": "world2.edits/1", "scene": program.name, "name": "t", "base_program_sha": program.sha(), "ops": ops}
    )


def _edit(
    program: SceneProgram, splats: GaussianSet, ops: list[dict[str, Any]]
) -> tuple[SceneProgram, GaussianSet, dict[str, list[int]]]:
    after = apply_edits(program, _file(program, ops))
    out, _ = edit_splats(splats, program, after)
    return after, out, edited_ids(program, after)


def _cams(before: SceneProgram, after: SceneProgram, ids: dict[str, list[int]], cfg: ClipConfig) -> list[Camera]:
    centre, radius, height = edit_site(before, after, ids)
    cams, _ = orbit_cameras(before, after, centre, radius, height, cfg)
    return cams


def _locality(room: EditRoom, splats: GaussianSet, renderer: CpuSplatRenderer) -> dict[str, Any]:
    _, before, _ = room
    after, out, ids = _edit(before, splats, [BOX_MOVE])
    cams = _cams(before, after, ids, FINE)
    assert len(cams) == 8
    rb = render_views(before, splats, cams, renderer, background=BG)
    ra = render_views(after, out, cams, renderer, background=BG)
    spacing = float(splats.meta["spacing"])
    mb = proxy_masks(before, ids, cams, renderer, spacing)
    ma = proxy_masks(after, ids, cams, renderer, spacing)
    loc = locality_psnr(rb.rgb, ra.rgb, dilate(mb | ma))
    loc["hole_fraction"] = hole_fraction(mb, ra.alpha)
    return loc


def _independent_mask(program: SceneProgram, oid: int, cams: list[Camera], renderer: CpuSplatRenderer) -> np.ndarray:
    """The proxy-geometry mask of ``oid``, rendered here without ``proxy_masks`` (ruling 11, steps 1–4)."""
    g = program_to_gaussians(program, 0.25, mode="proxy", textured=False, seed=0)
    hit = (g.object_ids == oid).float()
    cols = torch.stack([1.0 - hit, hit, torch.zeros_like(hit)], 1)
    out = []
    for cam in cams:
        r = renderer.render(g, cam, colors=cols)
        out.append((r.rgb[..., 1] > r.rgb[..., 0]) & (r.alpha >= 0.2))
    return np.stack(out)


def _skirt(gs: GaussianSet, program: SceneProgram, margin: float = 0.6) -> torch.Tensor:
    """Background rows of the floor slab (z < 0.1) within the box footprint grown by ``margin``."""
    box = program.object_by_id(7)
    hx, hy = box.bbox_size()[0] / 2, box.bbox_size()[1] / 2
    c = np.asarray(box.pose.pos)
    m = gs.means
    return (
        (gs.object_ids == -1)
        & (m[:, 2] < 0.1)
        & ((m[:, 0] - c[0]).abs() < hx + margin)
        & ((m[:, 1] - c[1]).abs() < hy + margin)
    )


# ---- stable tie order of the CPU renderer (ruling 13) ---------------------------------------------


def _tied(colors: list[list[float]], opacities: list[float]) -> tuple[GaussianSet, torch.Tensor]:
    n = len(colors)
    mean = torch.tensor([[2.0, 0.0, 0.0]]).expand(n, 3).clone()
    gs = GaussianSet(
        mean,
        torch.tensor([[1.0, 0.0, 0.0, 0.0]]).expand(n, 4).clone(),
        torch.full((n, 3), math.log(0.05)),
        torch.logit(torch.tensor(opacities)),
        torch.zeros(n, 1, 3),
        torch.zeros(n, 0, 3),
        torch.full((n,), -1, dtype=torch.int64),
    )
    return gs, torch.tensor(colors)


def _over(colors: torch.Tensor, opacities: list[float]) -> np.ndarray:
    """Front-to-back composite in row order on a black background (each footprint centred on the pixel)."""
    out, trans = np.zeros(3), 1.0
    for c, a in zip(colors.numpy(), opacities, strict=True):
        out += trans * a * c
        trans *= 1.0 - a
    return out


def test_cpu_render_equal_depth_follows_row_order() -> None:
    # Every Gaussian sits on the ray through pixel (4, 4)'s centre at the same camera depth. Red (0.6) over blue
    # (0.9) are the first two rows; 198 faint tied rows follow because torch's CPU argsort happens to keep ties in
    # order for 128 elements or fewer, so two rows alone cannot show the unstable sort (ruling F3).
    cam = Camera.look_at("tie", [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], 9, 9, 60.0)
    red, blue = [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]
    greys = [[0.5, 0.5, 0.5]] * 198
    colors = [red, blue, *greys]
    opac = [0.6, 0.9, *[0.02] * len(greys)]
    gs, cols = _tied(colors, opac)
    r = CpuSplatRenderer().render(gs, cam, colors=cols)
    np.testing.assert_allclose(r.rgb[4, 4], _over(cols, opac), atol=1e-5)
    swap = torch.tensor([1, 0, *range(2, len(colors))])
    r2 = CpuSplatRenderer().render(gs.subset(swap), cam, colors=cols[swap])
    np.testing.assert_allclose(r2.rgb[4, 4], _over(cols[swap], [opac[i] for i in swap.tolist()]), atol=1e-5)
    assert not np.allclose(r.rgb[4, 4], r2.rgb[4, 4], atol=1e-3)


def test_order_check_is_100_on_cpu(edit_room: EditRoom, renderer: CpuSplatRenderer) -> None:
    _, program, gs = edit_room
    ids = {"moved": [4], "removed": [], "created": [], "untouched": []}
    cams = _cams(program, program, ids, ClipConfig(orbit_views=4, image_w=48, image_h=36))
    assert len(cams) == 4
    assert bool((gs.object_ids[-1] != 4).item())  # the table's rows are not already last
    assert order_check_psnr_db(gs, 4, cams, renderer) == PSNR_CAP_DB


# ---- S3-A6: locality ---------------------------------------------------------------------------


@pytest.mark.slow
def test_clean_move_locality_at_least_40db(edit_room_fine: EditRoom, renderer: CpuSplatRenderer) -> None:
    loc = _locality(edit_room_fine, edit_room_fine[2], renderer)
    assert loc["min"] >= LOCALITY_MIN_DB, loc
    assert loc["pass"] is True
    assert loc["threshold_db"] == 40.0
    assert loc["hole_fraction"] is not None and math.isfinite(loc["hole_fraction"])


@pytest.mark.slow
def test_dragged_background_fails_locality(edit_room_fine: EditRoom, renderer: CpuSplatRenderer) -> None:
    _, program, gs = edit_room_fine
    skirt = _skirt(gs, program)
    assert int(skirt.sum()) == 242
    dragged = gs.clone()
    dragged.object_ids[skirt] = 7
    loc = _locality(edit_room_fine, dragged, renderer)
    assert loc["pass"] is False, loc
    assert isinstance(loc["worst_view"], int)


@pytest.mark.slow
def test_locality_mask_covers_proxy_not_labels(edit_room: EditRoom, renderer: CpuSplatRenderer) -> None:
    _, before, gs = edit_room
    after, _, ids = _edit(before, gs, [BOX_MOVE])
    cams = _cams(before, after, ids, COARSE)
    mb = proxy_masks(before, ids, cams, renderer, 0.25)
    ma = proxy_masks(after, ids, cams, renderer, 0.25)
    ib, ia = _independent_mask(before, 7, cams, renderer), _independent_mask(after, 7, cams, renderer)
    np.testing.assert_array_equal(mb, ib)
    np.testing.assert_array_equal(ma, ia)
    np.testing.assert_array_equal(mb | ma, ib | ia)
    for program, mask in ((before, mb), (after, ma)):
        centre = np.asarray(program.object_by_id(7).pose.pos)[None]
        for v, cam in enumerate(cams):
            uv, z = cam.project(centre)
            if z[0] > 0 and bool(cam.in_image(uv)[0]):
                assert mask[v].any(), (program.name, v)
    # labels differ from the proxy: drag the floor skirt onto the box; the label mask grows, the proxy mask cannot
    dragged = gs.clone()
    dragged.object_ids[_skirt(gs, before)] = 7
    labels = render_views(before, dragged, cams, renderer).seg == 7
    assert labels.shape == mb.shape
    assert not np.array_equal(labels, mb)
    assert int((labels & ~mb).sum()) > 0


def test_mask_render_uses_colors_argument(edit_room: EditRoom, renderer: CpuSplatRenderer) -> None:
    _, program, gs = edit_room
    after, _, ids = _edit(program, gs, [BOX_MOVE])
    cams = _cams(program, after, ids, COARSE)[:2]
    calls: list[tuple[GaussianSet, torch.Tensor | None]] = []

    class Spy(CpuSplatRenderer):
        def render(self, g: GaussianSet, cam: Camera, **kw: Any) -> RenderOutput:
            calls.append((g, kw.get("colors")))
            return super().render(g, cam, **kw)

    proxy_masks(after, ids, cams, Spy(), 0.25)
    assert len(calls) == len(cams)
    reference = program_to_gaussians(after, 0.25, mode="proxy", textured=False, seed=0)
    for g, cols in calls:
        assert cols is not None and cols.shape == (len(g), 3)
        assert torch.equal(g.sh0, reference.sh0)
        hit = g.object_ids == 7
        assert torch.equal(cols[:, 1], hit.float()) and torch.equal(cols[:, 0], (~hit).float())
        assert bool((cols[:, 2] == 0).all())


def test_psnr_cap_and_empty_views() -> None:
    a = np.random.default_rng(0).random((6, 8, 3)).astype(np.float32)
    assert psnr(a, a) == PSNR_CAP_DB
    assert psnr(a, a * 0.5, np.ones((6, 8), bool)) is None
    full = np.ones((2, 6, 8), bool)
    loc = locality_psnr(np.stack([a, a]), np.stack([a, a * 0.5]), full)
    assert loc["per_view"] == [None, None]
    assert loc["pass"] is None and loc["min"] is None and loc["worst_view"] is None
    assert locality_psnr(np.stack([a]), np.stack([a]), np.zeros((1, 6, 8), bool))["min"] == PSNR_CAP_DB
    loose = locality_psnr(np.stack([a]), np.stack([a * 0.5]), np.zeros((1, 6, 8), bool), threshold_db=1.0)
    assert loose["threshold_db"] == 1.0 and loose["pass"] is True


# ---- residue (ruling 28) -----------------------------------------------------------------------


def test_residue_not_measurable_on_plain_fixture(edit_room: EditRoom) -> None:
    _, before, gs = edit_room
    _, out, ids = _edit(before, gs, [BOX_MOVE])
    res = residue_ratio(gs, out, before, ids["moved"])
    assert res["per_id"]["7"] is None
    assert res["max"] is None and res["measurable"] is False and res["warn"] is None
    assert res["threshold"] == 0.10


def test_residue_flags_left_behind_gaussians(edit_room: EditRoom, add_interior: AddInterior) -> None:
    _, before, gs = edit_room
    filled = add_interior(gs, before, 7, 200, 0)
    filled.object_ids[-100:] = -1
    _, out, ids = _edit(before, filled, [BOX_MOVE])
    res = residue_ratio(filled, out, before, ids["moved"])
    assert res["measurable"] is True
    assert res["max"] > 0.10 and res["warn"] is True
    assert residue_ratio(filled, out, before, ids["moved"], threshold=0.6)["warn"] is False


def test_residue_clean_move_with_interior_gaussians(edit_room: EditRoom, add_interior: AddInterior) -> None:
    _, before, gs = edit_room
    filled = add_interior(gs, before, 7, 200, 0)
    _, out, ids = _edit(before, filled, [BOX_MOVE])
    res = residue_ratio(filled, out, before, ids["moved"])
    assert res["measurable"] is True
    assert res["max"] < 0.05 and res["warn"] is False


# ---- holes -------------------------------------------------------------------------------------


@pytest.mark.slow
def test_hole_fraction_bounds(edit_room: EditRoom, renderer: CpuSplatRenderer) -> None:
    _, before, gs = edit_room
    after, out, ids = _edit(before, gs, [{"op": "remove", "id": 7}])
    cams = _cams(before, after, ids, COARSE)
    h = hole_fraction(proxy_masks(before, ids, cams, renderer, 0.25), render_views(after, out, cams, renderer).alpha)
    assert h is not None and 0.0 <= h <= 1.0
    add = {"op": "add", "object": {"name": "crate", "cls": "box", "shape": {"type": "box", "size": [0.4, 0.4, 0.4]}}}
    add["object"]["pose"] = {"pos": [1.0, 0.5, 0.2]}
    after2, out2, ids2 = _edit(before, gs, [add])
    cams2 = _cams(before, after2, ids2, COARSE)
    mb = proxy_masks(before, ids2, cams2, renderer, 0.25)
    assert not mb.any()
    assert hole_fraction(mb, render_views(after2, out2, cams2, renderer).alpha) is None


# ---- cameras (rulings 15, 16) ------------------------------------------------------------------


def test_eye_height_uses_ceiling_height(edit_room: EditRoom) -> None:
    _, program, _ = edit_room
    ids = {"moved": [2], "removed": [], "created": [], "untouched": []}  # chair: 0.9 m tall, top at 0.9
    open_top = program.copy_with(room=program.room.model_copy(update={"ceiling_height": None}))
    assert edit_site(open_top, open_top, ids)[2] == pytest.approx(0.9 + 0.8)
    low = program.copy_with(room=program.room.model_copy(update={"ceiling_height": 1.5}))
    assert edit_site(low, low, ids)[2] == pytest.approx(1.3)


def test_orbit_cameras_fixed_and_free(edit_room: EditRoom) -> None:
    _, before, gs = edit_room
    after, _, ids = _edit(before, gs, [BOX_MOVE])
    centre, radius, height = edit_site(before, after, ids)
    cams, dropped = orbit_cameras(before, after, centre, radius, height, COARSE)
    again, dropped2 = orbit_cameras(before, after, centre, radius, height, COARSE)
    assert dropped == dropped2 and len(cams) + dropped == COARSE.orbit_views and len(cams) > 0
    for a, b in zip(cams, again, strict=True):
        assert a.to_dict() == b.to_dict()
    gb, ga = edit_camera_grids(before, after, height)  # R2-fix: the eye-height grids the orbit plans on
    for cam in cams:
        eye = cam.position[:2]
        assert gb.is_free(eye) and ga.is_free(eye)
        assert cam.w == 48 and cam.h == 36


def test_drive_candidates_cross_site() -> None:
    site = np.array([-0.5, 1.5])
    cands = drive_candidates(site, seed=3)
    assert len(cands) == 24
    for start, goal in cands:
        d = goal - start
        t = float(np.clip(np.dot(site - start, d) / np.dot(d, d), 0.0, 1.0))
        assert np.linalg.norm(start + t * d - site) < 1e-9
    lengths = [float(np.linalg.norm(g - s)) / 2 for s, g in cands]
    assert lengths == pytest.approx([1.5] * 8 + [2.0] * 8 + [1.2] * 8)
    first = cands[0][1] - site
    assert math.degrees(math.atan2(first[1], first[0])) == pytest.approx(3 * 22.5)
    again = drive_candidates(site, seed=3)
    assert all(np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]) for a, b in zip(cands, again, strict=True))
    assert not np.array_equal(drive_candidates(site, seed=0)[0][0], cands[0][0])


ADD_ON_TABLE: dict[str, Any] = {  # inside the table's inflated footprint: no free robot cell in its region
    "op": "add",
    "object": {
        "name": "cup",
        "cls": "box",
        "shape": {"type": "box", "size": [0.2, 0.2, 0.2]},
        "pose": {"pos": [0.0, -0.4, 0.55]},
        "mobility": "dynamic",
    },
}


def test_drive_sites_in_op_order_and_primary_is_first(edit_room: EditRoom) -> None:
    _, program, splats = edit_room
    after, _, _ = _edit(program, splats, [ADD_ON_TABLE, BOX_MOVE])
    sites = drive_sites(program, after)
    assert [(oid, kind) for _, oid, kind in sites] == [(8, "add"), (7, "move")]
    first = primary_site(program, after)
    assert first is not None and first[1:] == (8, "add")
    np.testing.assert_allclose(sites[1][0], [-0.5, 1.5, 0.2])
    assert absent_side("move") == "after" and absent_side("remove") == "after"
    assert absent_side("add") == "before" and absent_side("duplicate") == "before"
    assert site_target(program, after, sites[1]) is program.object_by_id(7)
    assert site_target(program, after, sites[0]) is after.object_by_id(8)


def test_site_waypoint_in_target_region_or_none(edit_room: EditRoom) -> None:
    _, program, splats = edit_room
    after, _, _ = _edit(program, splats, [ADD_ON_TABLE, BOX_MOVE])
    box = program.object_by_id(7)
    w = site_waypoint(robot_grid(after), box, np.array([-0.5, 1.5]), 0.3)
    assert w is not None
    assert robot_grid(after).is_free(w)
    assert crosses(np.array([[w[0], w[1], 0.0]]), box, 0.3).tolist() == [0]
    grid = robot_grid(after)
    free = [grid.cell_to_world((int(r), int(c))) for r, c in grid.free_cells()]
    inside = [p for p in free if crosses(np.array([[p[0], p[1], 0.0]]), box, 0.3).size]
    best = min(float(np.linalg.norm(p - [-0.5, 1.5])) for p in inside)
    assert float(np.linalg.norm(w - [-0.5, 1.5])) == pytest.approx(best)
    # the cup on the table: the table's inflated footprint covers its whole region in the absent (before) world
    assert site_waypoint(robot_grid(program), after.object_by_id(8), np.array([0.0, -0.4]), 0.3) is None


def test_snapped_endpoints_free_in_both_grids(edit_room: EditRoom) -> None:
    _, program, splats = edit_room
    after, _, _ = _edit(program, splats, [BOX_MOVE])
    grids = (robot_grid(program), robot_grid(after))
    site = np.array([-0.5, 1.5])
    nominal = drive_candidates(site, seed=0)
    snapped = drive_endpoints(grids, site, seed=0)
    assert len(snapped) == 24
    kept = 0
    for (s0, g0), pair, d in zip(nominal, snapped, [1.5] * 8 + [2.0] * 8 + [1.2] * 8, strict=True):
        if pair is None:
            continue
        kept += 1
        start, goal = pair
        for p, p0 in ((start, s0), (goal, g0)):
            assert all(g.is_free(p) for g in grids)
            assert float(np.linalg.norm(p - p0)) <= d / 2 + 1e-9
        assert grids[0].world_to_cell(start) != grids[0].world_to_cell(goal)
    assert kept > 0
    # a nominal point already on a cell free in both grids snaps to that cell's centre
    free = grids[0].cell_to_world((25, 20))
    assert all(g.is_free(free) for g in grids)
    np.testing.assert_allclose(snap_endpoint(grids, free + 0.01, 0.75), free)


def test_snap_beyond_half_distance_rejects(edit_room: EditRoom) -> None:
    _, program, _ = edit_room
    grids = (robot_grid(program),)
    inside_table = np.array([0.0, -0.4])  # the nearest free cell is ~0.9 m away
    assert snap_endpoint(grids, inside_table, 0.6) is None
    near = snap_endpoint(grids, inside_table, 1.0)
    assert near is not None and grids[0].is_free(near)
    far_out = np.array([10.0, 10.0])
    assert snap_endpoint(grids, far_out, 0.75) is None


def test_crosses_detects_footprint_entry(edit_room: EditRoom) -> None:
    _, program, _ = edit_room
    box = program.object_by_id(7)  # 0.4 m box at (-0.5, 1.5)
    xs = np.linspace(-2.0, 1.0, 31)  # 0.1 m steps along y = 1.5
    through = np.stack([xs, np.full_like(xs, 1.5), np.zeros_like(xs)], 1)
    hits = crosses(through, box, 0.3)
    expected = np.nonzero(np.abs(xs + 0.5) <= 0.2 + 0.3 + 1e-9)[0]
    np.testing.assert_array_equal(hits, expected)
    away = np.stack([xs, np.full_like(xs, 1.5 + 0.2 + 0.3 + 1.0), np.zeros_like(xs)], 1)
    assert crosses(away, box, 0.3).size == 0


def test_renderer_kind_and_device() -> None:
    r = CpuSplatRenderer()
    assert renderer_kind(r) == "cpu"
    assert renderer_device(r) == "cpu"
