"""S3 slice 2: `edit_splats` on net per-object geometry, order-preserving (S3-A4, S3-A5; ruling 14).

Fixture `edit_room` (ruling 23): IDs chair 2, cabinet 3, table 4, bin 6, box 7; 3,696 Gaussians, spacing 0.25.
Renders are 48 x 36 on the CPU renderer.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import torch

from world2.capture.synthetic import SimRoomSpec
from world2.proxy.edit import EditError, EditFile, apply_edits
from world2.proxy.program import SceneObject, SceneProgram
from world2.recon.gaussians import GaussianSet
from world2.render.backend import CpuSplatRenderer
from world2.render.compositor import SceneAssets, compose
from world2.render.edit import edit_splats
from world2.render.mesh2splat import program_to_gaussians
from world2.render.palette import category_color, id_color
from world2.sim.cameras import fixed_camera

EditRoom = tuple[SimRoomSpec, SceneProgram, GaussianSet]
TENSORS = ("means", "quats", "scales_log", "opacities_logit", "sh0", "shN")
ALL_TENSORS = (*TENSORS, "object_ids")
SPACING = 0.25
BOX_ADD: dict[str, Any] = {
    "op": "add",
    "object": {
        "name": "crate_a",
        "cls": "box",
        "shape": {"type": "box", "size": [0.4, 0.4, 0.4]},
        "pose": {"pos": [1.0, 0.5, 0.2]},
    },
}


def _file(program: SceneProgram, ops: list[dict[str, Any]], name: str = "t") -> EditFile:
    return EditFile.model_validate(
        {"schema": "world2.edits/1", "scene": program.name, "name": name, "base_program_sha": program.sha(), "ops": ops}
    )


def _edit(
    room: EditRoom, ops: list[dict[str, Any]], splats: GaussianSet | None = None
) -> tuple[SceneProgram, SceneProgram, GaussianSet, dict[str, Any]]:
    _, before, gs = room
    after = apply_edits(before, _file(before, ops))
    out, report = edit_splats(gs if splats is None else splats, before, after)
    return before, after, out, report


def _rows(gs: GaussianSet, oid: int) -> GaussianSet:
    return gs.subset(gs.object_ids == oid)


def _assert_all_equal(a: GaussianSet, b: GaussianSet) -> None:
    assert len(a) == len(b)
    for k in ALL_TENSORS:
        assert torch.equal(getattr(a, k), getattr(b, k)), k


def _rigid(means: torch.Tensor, T: np.ndarray) -> np.ndarray:
    m = means.double().numpy()
    return m @ T[:3, :3].T + T[:3, 3]


def _inside_box(means: torch.Tensor, obj: SceneObject, tol: float) -> bool:
    T = obj.pose.matrix()
    local = (means.double().numpy() - T[:3, 3]) @ T[:3, :3]
    half = np.asarray(obj.bbox_size()) / 2
    return bool(np.all(np.abs(local) <= half + tol))


# ---- S3-A4: moved rows, untouched rows, errors --------------------------------------------------


def test_moved_centres_follow_rigid_transform(edit_room: EditRoom) -> None:
    before, after, out, report = _edit(edit_room, [{"op": "move", "id": 7, "to": {"pos": [1.0, 0.5], "yaw_deg": 30}}])
    gs = edit_room[2]
    T = after.object_by_id(7).pose.matrix() @ np.linalg.inv(before.object_by_id(7).pose.matrix())
    src, dst = _rows(gs, 7), _rows(out, 7)
    assert len(dst) == len(src) > 0
    np.testing.assert_allclose(dst.means.double().numpy(), _rigid(src.means, T), atol=1e-5)
    assert report["ops"][0]["n_gaussians"] == len(src)
    assert report["ops"][0]["appearance"] == "splat"
    assert report["n_before"] == report["n_after"] == len(gs)


def test_untouched_and_background_bit_identical(edit_room: EditRoom) -> None:
    _, _, out, _ = _edit(edit_room, [{"op": "move", "id": 7, "to": {"pos": [1.0, 0.5], "yaw_deg": 30}}])
    gs = edit_room[2]
    for oid in (-1, 2, 3, 4, 6):
        a, b = _rows(out, oid), _rows(gs, oid)
        assert len(a) == len(b) > 0
        for k in TENSORS:
            assert torch.equal(getattr(a, k), getattr(b, k)), (oid, k)


def test_index_order_preserved(edit_room: EditRoom) -> None:
    gs = edit_room[2]
    perm = torch.randperm(len(gs), generator=torch.Generator().manual_seed(0))
    shuffled = gs.subset(perm)
    shuffled.sh0 = shuffled.sh0.clone()
    shuffled.sh0[:, 0, 0] = torch.arange(len(gs), dtype=torch.float32)  # each row carries its input index
    ops = [
        {"op": "move", "id": 7, "by": {"dpos": [0.5, -0.5], "dyaw_deg": 20}},
        {"op": "remove", "id": 6},
        {"op": "duplicate", "id": 2, "by": {"dpos": [-0.8, 0.0]}},
        BOX_ADD,
    ]
    _, after, out, _ = _edit(edit_room, ops, shuffled)
    assert sorted(int(k) for k in after.meta["edit"]["created"]) == [8, 9]
    ids = out.object_ids
    kept = ~((ids == 8) | (ids == 9))
    marks = out.sh0[kept, 0, 0]
    assert bool((marks[1:] > marks[:-1]).all())
    expected = torch.nonzero(shuffled.object_ids != 6).squeeze(1).to(torch.float32)
    assert torch.equal(marks, expected)
    n_kept = int(kept.sum())
    tail = ids[n_kept:]
    n8, n9 = int((ids == 8).sum()), int((ids == 9).sum())
    assert n8 > 0 and n9 > 0
    assert torch.equal(tail, torch.cat([torch.full((n8,), 8), torch.full((n9,), 9)]))


def test_move_of_object_without_gaussians_errors(edit_room: EditRoom) -> None:
    gs = edit_room[2]
    no_chair = gs.subset(gs.object_ids != 2)
    with pytest.raises(EditError, match=r"object 2 has no Gaussians"):
        _edit(edit_room, [{"op": "move", "id": 2, "by": {"dpos": [0.3, 0.0]}}], no_chair)


def test_before_must_be_the_programs_base(edit_room: EditRoom) -> None:
    """Final review M4: ``before`` must be the program the edit file was applied to (``base_program_sha``)."""
    _, before, gs = edit_room
    after = apply_edits(before, _file(before, [{"op": "remove", "id": 6}]))
    other = apply_edits(before, _file(before, [{"op": "move", "id": 2, "by": {"dpos": [0.3, 0.0]}}]))
    assert other.sha() != before.sha()
    with pytest.raises(EditError, match=r"base_program_sha"):
        edit_splats(gs, other, after)


# ---- created objects and chains (ruling 6) ------------------------------------------------------


def test_add_then_duplicate_samples_once(edit_room: EditRoom) -> None:
    ops = [BOX_ADD, {"op": "duplicate", "id": 8, "to": {"pos": [-1.0, -1.0], "yaw_deg": 45}}]
    _, after, out, report = _edit(edit_room, ops)
    gs = edit_room[2]
    assert after.meta["edit"]["created"] == {"8": {"from": None, "root": None}, "9": {"from": 8, "root": None}}
    r8, r9 = _rows(out, 8), _rows(out, 9)
    single = program_to_gaussians(
        after.copy_with(objects=[after.object_by_id(8)]), SPACING, mode="proxy", include_room=False, seed=0
    )
    assert len(r8) == len(single) > 0
    assert len(out) == len(gs) + len(r8) + len(r9)
    assert report["ops"][0]["appearance"] == "proxy" and report["ops"][0]["n_gaussians"] == len(r8)
    assert report["ops"][1]["appearance"] == "proxy" and report["ops"][1]["n_gaussians"] == len(r9) > 0
    assert _inside_box(r8.means, after.object_by_id(8), SPACING)
    assert _inside_box(r9.means, after.object_by_id(9), SPACING)


def test_duplicate_of_duplicate_uses_root_rows(edit_room: EditRoom) -> None:
    ops = [
        {"op": "duplicate", "id": 7, "by": {"dpos": [0.6, 0.0]}},
        {"op": "duplicate", "id": 8, "to": {"pos": [1.0, -1.0], "yaw_deg": 45}},
    ]
    before, after, out, report = _edit(edit_room, ops)
    assert after.meta["edit"]["created"]["9"] == {"from": 8, "root": 7}
    T = after.object_by_id(9).pose.matrix() @ np.linalg.inv(before.object_by_id(7).pose.matrix())
    src, dst = _rows(edit_room[2], 7), _rows(out, 9)
    assert len(dst) == len(src)
    np.testing.assert_allclose(dst.means.double().numpy(), _rigid(src.means, T), atol=1e-5)
    assert report["ops"][1]["appearance"] == "splat"


def test_move_then_move_composes(edit_room: EditRoom) -> None:
    _, after2, out2, _ = _edit(
        edit_room,
        [
            {"op": "move", "id": 7, "by": {"dpos": [0.5, 0.0], "dyaw_deg": 20}},
            {"op": "move", "id": 7, "by": {"dpos": [0.0, 0.3], "dyaw_deg": 10}},
        ],
    )
    final = after2.object_by_id(7).pose
    _, _, out1, _ = _edit(
        edit_room, [{"op": "move", "id": 7, "to": {"pos": list(final.pos), "quat": list(final.quat)}}]
    )
    a, b = _rows(out2, 7), _rows(out1, 7)
    np.testing.assert_allclose(a.means.numpy(), b.means.numpy(), atol=1e-5)
    np.testing.assert_allclose(a.quats.numpy(), b.quats.numpy(), atol=1e-5)


def test_move_then_remove_drops_rows(edit_room: EditRoom) -> None:
    _, _, out, report = _edit(
        edit_room, [{"op": "move", "id": 7, "by": {"dpos": [0.5, 0.0]}}, {"op": "remove", "id": 7}]
    )
    gs = edit_room[2]
    n7 = int((gs.object_ids == 7).sum())
    assert int((out.object_ids == 7).sum()) == 0
    assert len(out) == len(gs) - n7 == report["n_after"]
    assert [op["n_gaussians"] for op in report["ops"]] == [n7, n7]
    assert report["ops"][1]["appearance"] is None


def test_duplicate_then_remove_source_keeps_copy(edit_room: EditRoom) -> None:
    ops = [{"op": "duplicate", "id": 7, "by": {"dpos": [0.6, -0.4]}}, {"op": "remove", "id": 7}]
    before, after, out, report = _edit(edit_room, ops)
    assert after.meta["edit"]["created"] == {"8": {"from": 7, "root": 7}}
    gs = edit_room[2]
    assert int((out.object_ids == 7).sum()) == 0
    src, dst = _rows(gs, 7), _rows(out, 8)
    T = after.object_by_id(8).pose.matrix() @ np.linalg.inv(before.object_by_id(7).pose.matrix())
    np.testing.assert_allclose(dst.means.double().numpy(), _rigid(src.means, T), atol=1e-5)
    assert torch.equal(dst.sh0, src.sh0)
    assert report["ops"][0]["appearance"] == "splat"


def test_add_then_remove_changes_no_rows(edit_room: EditRoom) -> None:
    _, _, out, report = _edit(edit_room, [BOX_ADD, {"op": "remove", "id": 8}])
    _assert_all_equal(out, edit_room[2])
    assert report["transient"] == [8]
    for op in report["ops"]:
        assert op["transient"] is True and op["n_gaussians"] == 0 and op["appearance"] is None


def test_duplicate_then_remove_copy_appends_nothing(edit_room: EditRoom) -> None:
    _, _, out, report = _edit(
        edit_room, [{"op": "duplicate", "id": 7, "by": {"dpos": [0.6, 0.0]}}, {"op": "remove", "id": 8}]
    )
    assert report["n_after"] == report["n_before"]
    _assert_all_equal(out, edit_room[2])
    assert report["transient"] == [8]


def test_add_duplicate_remove_source_samples_copy_only(edit_room: EditRoom) -> None:
    ops = [BOX_ADD, {"op": "duplicate", "id": 8, "to": {"pos": [-1.0, -1.0]}}, {"op": "remove", "id": 8}]
    _, after, out, report = _edit(edit_room, ops)
    gs = edit_room[2]
    assert int((out.object_ids == 8).sum()) == 0
    r9 = _rows(out, 9)
    assert len(r9) > 0 and len(out) == len(gs) + len(r9)
    assert report["ops"][1]["appearance"] == "proxy" and report["ops"][1]["transient"] is False
    assert report["ops"][0]["transient"] is True and report["ops"][2]["transient"] is True
    assert _inside_box(r9.means, after.object_by_id(9), SPACING)


def test_add_colour_follows_proxy_mode(edit_room: EditRoom) -> None:
    crate = {**BOX_ADD, "object": {**BOX_ADD["object"], "name": "crate_b", "cls": "crate"}}
    box = {**BOX_ADD, "object": {**BOX_ADD["object"], "pose": {"pos": [-1.0, -1.0, 0.2]}}}
    _, _, out, _ = _edit(edit_room, [crate, box])
    c8, c9 = _rows(out, 8).colors_rgb(), _rows(out, 9).colors_rgb()
    np.testing.assert_allclose(c8.numpy(), np.broadcast_to(id_color(8), c8.shape), atol=1e-5)
    np.testing.assert_allclose(c9.numpy(), np.broadcast_to(category_color("box"), c9.shape), atol=1e-5)


def test_move_undone_is_bit_identical(edit_room: EditRoom) -> None:
    _, _, out, _ = _edit(
        edit_room,
        [{"op": "move", "id": 7, "by": {"dpos": [0.5, 0.0]}}, {"op": "move", "id": 7, "by": {"dpos": [-0.5, 0.0]}}],
    )
    _assert_all_equal(out, edit_room[2])


def test_set_leaves_splat_bit_identical(edit_room: EditRoom) -> None:
    ops = [
        {"op": "set", "id": 7, "name": "crate", "cls": "crate", "mass": 3.0, "color": [0.9, 0.1, 0.1]},
        {"op": "set", "id": 4, "mobility": "dynamic"},
    ]
    _, after, out, report = _edit(edit_room, ops)
    _assert_all_equal(out, edit_room[2])
    assert report["n_before"] == report["n_after"] == len(edit_room[2])
    for entry, oid in zip(report["ops"], (7, 4), strict=True):
        assert (entry["kind"], entry["id"], entry["appearance"]) == ("set", oid, None)
        assert entry["n_gaussians"] == int((edit_room[2].object_ids == oid).sum()) > 0
        assert entry["sh_rotated"] is None and entry["transient"] is False
    assert after.object_by_id(7).color == [0.9, 0.1, 0.1]


def test_input_splat_not_mutated(edit_room: EditRoom) -> None:
    gs = edit_room[2]
    copy = gs.clone()
    ops = [
        {"op": "move", "id": 7, "by": {"dpos": [0.5, -0.5], "dyaw_deg": 20}},
        {"op": "remove", "id": 6},
        {"op": "duplicate", "id": 2, "by": {"dpos": [-0.8, 0.0]}},
        BOX_ADD,
    ]
    _edit(edit_room, ops)
    _assert_all_equal(gs, copy)
    assert gs.meta == copy.meta


def test_rotation_records_view_dependent_flag(edit_room: EditRoom) -> None:
    gs = edit_room[2]
    deg1 = GaussianSet(
        gs.means,
        gs.quats,
        gs.scales_log,
        gs.opacities_logit,
        gs.sh0,
        torch.randn(len(gs), 3, 3, generator=torch.Generator().manual_seed(0)),
        gs.object_ids,
        dict(gs.meta),
    )
    _, _, out, report = _edit(edit_room, [{"op": "move", "id": 7, "by": {"dyaw_deg": 30}}], deg1)
    op = report["ops"][0]
    assert op["view_dependent"] is True and op["sh_rotated"] is False
    assert torch.equal(_rows(out, 7).shN, _rows(deg1, 7).shN)


# ---- S3-A5: the compositor shows the object at its new pose -------------------------------------


def _ray_box_z(cam: Any, u: int, v: int, obj: SceneObject) -> float:
    """Camera-z of the first hit of the ray through pixel (u, v) on the object's oriented box (slab test)."""
    d_cam = np.array([(u + 0.5 - cam.cx) / cam.fx, (v + 0.5 - cam.cy) / cam.fy, 1.0])
    origin, d_world = cam.position, cam.R.T @ d_cam  # ray parameter = camera z
    T = obj.pose.matrix()
    o_loc, d_loc = (origin - T[:3, 3]) @ T[:3, :3], d_world @ T[:3, :3]
    half = np.asarray(obj.bbox_size()) / 2
    with np.errstate(divide="ignore"):
        t1, t2 = (-half - o_loc) / d_loc, (half - o_loc) / d_loc
    t_near, t_far = float(np.max(np.minimum(t1, t2))), float(np.min(np.maximum(t1, t2)))
    assert t_near <= t_far and t_far > 0, "the ray through the new centre misses the box"
    return t_near


@pytest.mark.slow
@pytest.mark.parametrize(("oid", "new_pos"), [(4, [-1.8, 1.0]), (7, [1.0, 0.0])], ids=["table-static", "box-dynamic"])
def test_compose_shows_object_at_new_pose(
    edit_room: EditRoom, renderer: CpuSplatRenderer, oid: int, new_pos: list[float]
) -> None:
    _, before_prog, _ = edit_room
    assert before_prog.object_by_id(oid).mobility == ("static" if oid == 4 else "dynamic")
    before, after, out, _ = _edit(edit_room, [{"op": "move", "id": oid, "to": {"pos": new_pos}}])
    cam = fixed_camera(np.array([0.0, -2.3, 2.6]), np.array([0.0, 0.4, 0.0]), 48, 36)
    old_c, new_c = np.asarray(before.object_by_id(oid).pose.pos), np.asarray(after.object_by_id(oid).pose.pos)
    uv, z = cam.project(np.stack([old_c, new_c]))
    assert (z > 0).all() and cam.in_image(uv).all()
    assert float(np.linalg.norm(uv[0] - uv[1])) >= 10.0  # risk line: the two centres are far apart in the image

    modes = ("rgb", "depth", "seg")
    fa = compose(SceneAssets.from_program(after, out), {}, None, cam, renderer, modes)
    fb = compose(SceneAssets.from_program(before, edit_room[2]), {}, None, cam, renderer, modes)
    assert fa.seg is not None and fa.depth is not None and fa.rgb is not None and fb.rgb is not None

    ys, xs = np.mgrid[0 : cam.h, 0 : cam.w]
    pix = np.stack([xs + 0.5, ys + 0.5], -1)

    def near(c: np.ndarray) -> np.ndarray:
        return np.linalg.norm(pix - c, axis=-1) <= 3.0

    assert bool((fa.seg[near(uv[1])] == oid).any())
    assert not bool((fa.seg[near(uv[0])] == oid).any())

    u, v = int(np.floor(uv[1, 0])), int(np.floor(uv[1, 1]))
    z_hit = _ray_box_z(cam, u, v, after.object_by_id(oid))
    assert abs(float(fa.depth[v, u]) - z_hit) <= max(0.05, 1.5 * SPACING)

    mask = fa.seg == oid
    assert float(np.abs(fa.rgb[mask].astype(np.float64) - fb.rgb[mask].astype(np.float64)).mean()) > 0.02
