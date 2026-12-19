import numpy as np
import pytest

from world2.eval.proxy_metrics import box_iou_3d, match_objects
from world2.proxy.lift import lift_masks
from world2.proxy.objects import objects_from_lift
from world2.proxy.planes import architecture_mask, estimate_room, fit_floor, floor_alignment
from world2.proxy.program import SceneProgram
from world2.proxy.refine import GeometricRefiner, proxy_mask_agreement
from world2.proxy.segment import load_masks, save_masks


def test_lift_breaks_equal_size_ties_by_root() -> None:
    from world2.common.camera import Camera
    from world2.proxy.segment import ViewMasks
    from world2.recon.gaussians import GaussianSet

    sizes = np.arange(20) % 3 + 1
    labels = np.repeat(np.arange(len(sizes)), sizes)
    cam = Camera("front", len(labels), 1, 1, 1, 0.5, 0.5, np.eye(3), np.zeros(3))
    xyz = np.column_stack((np.arange(len(labels)), np.zeros(len(labels)), np.ones(len(labels))))
    gs = GaussianSet.from_points(xyz, np.ones_like(xyz))
    view = ViewMasks(cam.name, labels[None].astype(np.int16))
    result = lift_masks(gs, [view], [cam], min_views=1, min_gaussians=1)
    ranked = sorted(range(len(sizes)), key=lambda i: (-sizes[i], i))
    assert [g.members for g in result.groups] == [[(cam.name, i)] for i in ranked]
    np.testing.assert_array_equal(result.object_ids, np.argsort(ranked)[labels])


def _lift(rendered):  # type: ignore[no-untyped-def]
    room = rendered.room
    excl = architecture_mask(room.gaussians.means.numpy(), room.program.room, 0.2)
    res = lift_masks(room.gaussians, rendered.views, room.cameras, None, depth_tol=0.2, exclude=excl)
    return res, excl


@pytest.mark.slow
def test_lift_groups_are_pure(rendered) -> None:  # type: ignore[no-untyped-def]
    res, _ = _lift(rendered)
    gt = rendered.room.gaussians.object_ids.numpy()
    assert len(res.groups) >= 5
    purities = []
    for gid in range(len(res.groups)):
        sel = res.object_ids == gid
        vals, cnt = np.unique(gt[sel], return_counts=True)
        purities.append(cnt.max() / sel.sum())
    assert float(np.mean(purities)) > 0.9
    names = {g.names.most_common(1)[0][0] for g in res.groups if g.names}
    assert {"bed", "sofa", "cabinet"} <= names


@pytest.mark.slow
def test_objects_match_ground_truth(rendered) -> None:  # type: ignore[no-untyped-def]
    room = rendered.room
    res, _ = _lift(rendered)
    objs, remap = objects_from_lift(
        room.gaussians, res.object_ids, res.groups, room.program.bounds(), room.spec.height, spacing=0.2, min_points=10
    )
    prog = room.program.copy_with(objects=objs)
    m = match_objects(prog, room.program)
    assert m["recovered_frac"] >= 0.8 and m["class_acc"] >= 0.5
    assert remap.max() == len(objs) - 1


@pytest.mark.slow
def test_refiner_does_not_decrease_agreement(rendered) -> None:  # type: ignore[no-untyped-def]
    room = rendered.room
    res, _ = _lift(rendered)
    objs, remap = objects_from_lift(
        room.gaussians, res.object_ids, res.groups, room.program.bounds(), room.spec.height, spacing=0.2
    )
    prog = room.program.copy_with(objects=objs[:3])
    membership = {o.id: res.groups[int(np.unique(res.object_ids[remap == o.id])[0])].members for o in prog.objects}
    before = proxy_mask_agreement(prog, rendered.views, room.cameras, membership)
    refined, reports = GeometricRefiner(max_iter=10).refine(prog, rendered.views, room.cameras, membership)
    after = proxy_mask_agreement(refined, rendered.views, room.cameras, membership)
    for oid in before:
        assert after[oid] >= before[oid] - 1e-6
    assert len(reports) == len(prog.objects)


@pytest.mark.slow
def test_refinement_respects_geometry_trust_region(rendered) -> None:  # type: ignore[no-untyped-def]
    room = rendered.room
    res, _ = _lift(rendered)
    objs, remap = objects_from_lift(
        room.gaussians, res.object_ids, res.groups, room.program.bounds(), room.spec.height, spacing=0.2, min_points=10
    )
    program = room.program.copy_with(objects=objs)
    membership = {o.id: res.groups[int(np.unique(res.object_ids[remap == o.id])[0])].members for o in objs}
    refined, reports = GeometricRefiner(max_iter=10, max_shift=0.05, max_scale=0.1, max_yaw=0.1).refine(
        program, rendered.views, room.cameras, membership
    )
    for old, new in zip(objs, refined.objects, strict=True):
        assert np.max(np.abs(np.array(old.pose.pos[:2]) - new.pose.pos[:2])) <= 0.05 + 1e-8
        assert abs(old.pose.yaw - new.pose.yaw) <= 0.1 + 1e-8
        ratios = np.array(new.bbox_size()) / old.bbox_size()
        assert np.all((ratios >= 0.9 - 1e-8) & (ratios <= 1.1 + 1e-8))
    assert all(r.iou_after >= r.iou_before for r in reports)


def test_planes_and_room(simroom) -> None:  # type: ignore[no-untyped-def]
    pts = simroom.gaussians.means.numpy()
    plane = fit_floor(pts)
    assert abs(plane.normal[2]) > 0.99 and abs(plane.offset) < 0.08
    T = floor_alignment(plane)
    assert np.allclose(T[:3, :3], np.eye(3), atol=0.05)
    room, yaw = estimate_room(pts[pts[:, 2] < 2.5])
    xmin, xmax, ymin, ymax = room.bounds()
    assert abs((xmax - xmin) - 6.0) < 0.5 and abs((ymax - ymin) - 5.0) < 0.5 and abs(yaw) < 0.1


def test_fit_floor_in_unaligned_frame() -> None:
    """A floor (small fraction of the cloud), a table top, a wall and floaters below the floor, all
    rotated into a tilted frame: the floor must win over the (larger) table plane."""
    rng = np.random.default_rng(1)
    floor = np.column_stack([rng.uniform(-3, 3, 1500), rng.uniform(-2, 2, 1500), rng.normal(0, 0.01, 1500)])
    table = np.column_stack([rng.uniform(-1, 1, 4000), rng.uniform(-0.6, 0.6, 4000), 0.75 + rng.normal(0, 0.01, 4000)])
    wall = np.column_stack([rng.uniform(-3, 3, 3000), 2.0 + rng.normal(0, 0.01, 3000), rng.uniform(0, 2.5, 3000)])
    floaters = np.column_stack([rng.uniform(-3, 3, 300), rng.uniform(-2, 2, 300), rng.uniform(-3, -0.5, 300)])
    pts = np.concatenate([floor, table, wall, floaters])
    ang = np.radians(25.0)
    rot = np.array([[1, 0, 0], [0, np.cos(ang), -np.sin(ang)], [0, np.sin(ang), np.cos(ang)]])
    pts_r = pts @ rot.T + np.array([1.0, -2.0, 5.0])
    up_hint = rot @ np.array([0.0, 0.0, 1.0]) + np.array([0.1, 0.05, 0.0])  # noisy camera-up average
    plane = fit_floor(pts_r, up_hint, n_iter=400)
    assert plane.normal @ (rot @ np.array([0.0, 0.0, 1.0])) > 0.999
    h = (floor @ rot.T + np.array([1.0, -2.0, 5.0])) @ plane.normal + plane.offset
    assert np.abs(h).mean() < 0.02
    T = floor_alignment(plane)
    aligned = pts_r @ T[:3, :3].T + T[:3, 3]
    assert (
        abs(float(np.median(aligned[: len(floor), 2]))) < 0.02
        and float(np.median(aligned[len(floor) : len(floor) + len(table), 2])) > 0.7
    )


def _box(i: int, size, pos, mobility="dynamic"):  # type: ignore[no-untyped-def]
    from world2.proxy.program import BoxShape, Pose, SceneObject

    return SceneObject(
        id=i,
        name=f"object_{i}",
        cls="object",
        shape=BoxShape(size=list(size)),
        pose=Pose.from_yaw(list(pos), 0.0),
        mobility=mobility,
    )


def test_prune_and_settle_real_scene_cases() -> None:
    from world2.proxy.objects import prune_objects, settle_mobility
    from world2.proxy.program import Room

    room = Room.rectangle(-3, 3, -2.5, 2.5, 2.6, 0.1)
    objs = [
        _box(0, (1.4, 1.1, 0.75), (0.0, 0.0, 0.375), "static"),  # table on the floor
        _box(1, (0.3, 0.3, 0.2), (0.2, 0.1, 0.9)),  # bowl 5 cm above the table top → supported, snapped
        _box(2, (0.5, 0.4, 0.3), (0.1, -0.1, 0.5)),  # SAM part inside the table → absorbed
        _box(3, (0.2, 0.2, 0.3), (2.0, 1.0, 2.2)),  # ceiling lamp, nothing below → fixed
        _box(4, (0.5, 0.5, 0.5), (-7.0, 0.0, 0.25)),  # seen through the doorway → outside
        _box(5, (0.08, 0.08, 0.1), (1.0, 1.0, 0.05)),  # tiny
        _box(6, (1.6, 0.35, 1.5), (0.0, 2.4, 0.75), "static"),  # radiator hugging the far wall
        _box(7, (0.4, 0.6, 0.5), (0.8, 0.3, 0.25)),  # chair overlapping the table edge → fixed
    ]
    remap = np.array([0, 1, 2, 3, 4, 5, 6, 7, 2, 2, -1])
    kept, remap2, dropped = prune_objects(objs, remap, room)
    assert [o.name for o in kept] == ["object_0", "object_1", "object_2", "object_3"]
    assert dropped == {"outside": 1, "tiny": 1, "architecture": 0, "wall_fixture": 1, "absorbed": 1}
    # absorbed part (old 2) now carries the table's id (0); old 7 (chair) → new 3
    assert remap2.tolist() == [0, 1, 0, 2, -1, -1, -1, 3, 0, 0, -1]
    settled, counts = settle_mobility(kept)
    assert counts == {"on_floor": 2, "supported": 1, "fixed_unsupported": 1, "fixed_overlap": 1, "fixed_thin": 0}
    by_name = {o.name: o for o in settled}
    assert abs(by_name["object_1"].pose.pos[2] - 0.85) < 1e-6 and by_name["object_1"].mobility == "dynamic"
    assert by_name["object_2"].mobility == "static" and by_name["object_3"].mobility == "static"


def test_room_layout_from_floor_walls_and_ceiling() -> None:
    """Visible floor hidden by a sofa on the +y side, a hallway floor patch beyond a doorway at -x,
    wall planes at x = ±3 and y = ±2.5, no ceiling: the layout must stop at the walls (not the
    hallway), push the +y side to the wall behind the sofa and fall back to the default height."""
    from world2.proxy.planes import estimate_room_from_floor, estimate_room_layout

    rng = np.random.default_rng(0)
    floor = np.column_stack([rng.uniform(-2.8, 2.8, 6000), rng.uniform(-2.3, 1.6, 6000), rng.normal(0, 0.01, 6000)])
    hall = np.column_stack([rng.uniform(-7, -4.2, 1500), rng.uniform(-0.6, 0.6, 1500), rng.normal(0, 0.01, 1500)])
    sofa = np.column_stack([rng.uniform(-1, 1, 1500), rng.uniform(1.6, 2.45, 1500), rng.uniform(0.0, 0.9, 1500)])
    wx = np.column_stack(
        [
            rng.choice([-3.0, 3.0], 3000) + rng.normal(0, 0.01, 3000),
            rng.uniform(-2.5, 2.5, 3000),
            rng.uniform(0, 2.6, 3000),
        ]
    )
    wy = np.column_stack(
        [rng.uniform(-3, 3, 3000), rng.choice([-2.5, 2.5], 3000) + rng.normal(0, 0.01, 3000), rng.uniform(0, 2.6, 3000)]
    )
    pts = np.concatenate([floor, hall, sofa, wx, wy])
    room, yaw = estimate_room_layout(pts)
    xmin, xmax, ymin, ymax = room.bounds()
    assert abs(yaw) < 0.05
    assert abs(xmin + 3) < 0.1 and abs(xmax - 3) < 0.1 and abs(ymin + 2.5) < 0.1 and abs(ymax - 2.5) < 0.1
    assert room.ceiling_height == 2.6
    # with a ceiling plane it is measured; the old floor-only estimate still works for the simple case
    ceiling = np.column_stack(
        [rng.uniform(-3, 3, 3000), rng.uniform(-2.5, 2.5, 3000), 2.45 + rng.normal(0, 0.01, 3000)]
    )
    room2, _ = estimate_room_layout(np.concatenate([pts, ceiling]))
    assert abs((room2.ceiling_height or 0) - 2.45) < 0.1
    room3, _ = estimate_room_from_floor(np.concatenate([floor, wy]))
    assert abs(room3.bounds()[1] - 2.8) < 0.15


def test_similarity_transform_of_gaussians_and_cameras(simroom) -> None:  # type: ignore[no-untyped-def]
    from world2.common.se3 import quat_from_yaw, quat_to_rotmat

    gs = simroom.gaussians
    cam = simroom.cameras[0]
    s = 0.445
    T = np.eye(4)
    T[:3, :3] = s * quat_to_rotmat(quat_from_yaw(0.7))
    T[:3, 3] = [1.0, -2.0, 0.5]
    gs2 = gs.transformed(T)
    cam2 = cam.transformed(T)
    pts = gs.means.numpy()[:50].astype(np.float64)
    pts2 = pts @ T[:3, :3].T + T[:3, 3]
    assert np.allclose(gs2.means.numpy()[:50], pts2, atol=1e-4)
    assert np.allclose(gs2.scales_log.numpy(), gs.scales_log.numpy() + np.log(s), atol=1e-5)
    uv, z = cam.project(pts)
    uv2, z2 = cam2.project(pts2)
    assert np.allclose(uv, uv2, atol=1e-6) and np.allclose(z2, s * z, atol=1e-6)
    assert np.allclose(cam2.R @ cam2.R.T, np.eye(3), atol=1e-9)


@pytest.mark.slow
def test_refiner_view_cap(rendered) -> None:  # type: ignore[no-untyped-def]
    ref = GeometricRefiner(max_views=2)
    vmap = {v.name: v for v in rendered.views}
    members = [(v.name, sid) for v in rendered.views for sid in v.segment_ids()[:1]]
    full = ref._targets(members, vmap)
    capped = ref._targets(members, vmap, 2)
    assert len(full) == len(rendered.views) and len(capped) == 2
    assert min(int(m.sum()) for m in capped.values()) >= sorted(int(m.sum()) for m in full.values())[-2]


@pytest.mark.slow
def test_box_iou_and_masks_io(tmp_path, rendered) -> None:  # type: ignore[no-untyped-def]
    a = rendered.room.program.objects[0]
    assert abs(box_iou_3d(a, a) - 1.0) < 1e-6
    shifted = a.model_copy(
        update={"pose": a.pose.model_copy(update={"pos": [a.pose.pos[0] + 1.0, a.pose.pos[1], a.pose.pos[2]]})}
    )
    assert 0.2 < box_iou_3d(a, shifted) < 0.5
    save_masks(tmp_path / "m.npz", rendered.views[:2])
    back = load_masks(tmp_path / "m.npz")
    assert len(back) == 2 and set(back[0].names.values()) <= {
        "bed",
        "desk",
        "chair",
        "cabinet",
        "table",
        "sofa",
        "trash_bin",
        "box",
    }
    assert isinstance(SceneProgram.model_validate(rendered.room.program.model_dump()), SceneProgram)


def test_support_is_checked_before_export_against_the_actual_masks() -> None:
    from world2.common.camera import Camera
    from world2.proxy.refine import box_silhouette, settle_with_masks
    from world2.proxy.segment import ViewMasks

    table = _box(4, (1.4, 1.1, 0.75), (0.0, 0.0, 0.375), "static")
    book = _box(9, (0.3, 0.3, 0.2), (0.2, 0.1, 0.95))
    program = SceneProgram(objects=[table, book])
    cam = Camera.look_at("side", (0, -2, 1.0), (0, 0, 0.9), 240, 180)
    for z, accepted in ((0.95, False), (0.85, True)):
        mask = box_silhouette(cam, np.asarray(book.bbox_size()), np.array([0.2, 0.1, z]), 0.0)
        assert mask is not None
        views = [ViewMasks(cam.name, np.where(mask, 1, -1))]
        result, counts, checks = settle_with_masks(program, views, [cam], {book.id: [(cam.name, 1)]})
        assert len(checks) == 1 and checks[0]["accepted"] is accepted
        assert counts["supported"] == int(accepted)
        assert counts["fixed_unsupported"] == int(not accepted)
        assert result[1].pose.pos[2] == pytest.approx(z)
        assert result[1].mobility == ("dynamic" if accepted else "static")
        assert result[1].id == book.id and book.pose.pos[2] == 0.95
    # No observations means no evidence against an otherwise valid physical contact.
    result, counts, checks = settle_with_masks(program, [], [], {})
    assert not checks and counts["supported"] == 1
    assert result[1].pose.pos[2] == pytest.approx(0.85)


def test_rejected_support_does_not_move_the_support_for_another_box() -> None:
    from world2.proxy.objects import settle_mobility

    floor_box = _box(1, (1, 1, 0.5), (0, 0, 0.25), "static")
    middle = _box(2, (0.6, 0.6, 0.3), (0, 0, 0.75))
    upper = _box(3, (0.2, 0.2, 0.2), (0, 0, 1.08))
    result, counts = settle_mobility([upper, middle, floor_box], accept_support=lambda o, proposed: o.id != 2)
    assert counts["supported"] == counts["fixed_unsupported"] == 1
    assert result[1].pose.pos[2] == 0.75
    assert result[2].pose.pos[2] == pytest.approx(1.0)


def test_bounded_refinement_recovers_height_and_keeps_floor_contacts() -> None:
    from world2.common.camera import Camera
    from world2.proxy.refine import box_silhouette
    from world2.proxy.segment import ViewMasks

    cams = [
        Camera.look_at(str(i), eye, (0, 0, 0.6), 240, 180)
        for i, eye in enumerate(((0, -2, 0.6), (2, 0, 0.6), (0, 2, 1.4)))
    ]
    for bottom in (0.0, 0.5):
        box = _box(5, (0.5, 0.45, 0.4), (0, 0, bottom + 0.2))
        views = []
        for cam in cams:
            mask = box_silhouette(cam, np.asarray(box.bbox_size()), np.array([0, 0, bottom + 0.3]), 0.0)
            assert mask is not None
            views.append(ViewMasks(cam.name, np.where(mask, 1, -1)))
        refined, reports = GeometricRefiner(fit_bottom=True, max_shift=0.12).refine(
            SceneProgram(objects=[box]), views, cams, {box.id: [(c.name, 1) for c in cams]}
        )
        obj = refined.objects[0]
        assert reports[0].iou_after > reports[0].iou_before
        z = obj.pose.pos[2] - obj.bbox_size()[2] / 2
        if bottom:
            assert bottom < z <= bottom + 0.12
        else:
            assert z == pytest.approx(0)
        assert np.all(np.abs(np.asarray(obj.pose.pos[:2])) <= 0.12)


def test_fit_cannot_improve_by_losing_a_camera() -> None:
    from world2.common.camera import Camera
    from world2.proxy.refine import box_silhouette

    box = _box(1, (0.4, 0.5, 0.6), (0, 0, 0.3))
    good = Camera.look_at("good", (0, -2, 0.3), (0, 0, 0.3), 64, 48)
    bad = Camera.look_at("bad", (0, -2, 0.3), (0, -3, 0.3), 64, 48)
    mask = box_silhouette(good, np.asarray(box.bbox_size()), np.asarray(box.pose.pos), 0.0)
    assert mask is not None
    params = np.array([0, 0, 0, *box.bbox_size()])
    targets, cams = {"good": mask, "bad": mask}, {"good": good, "bad": bad}
    assert GeometricRefiner()._score(params, box, targets, cams) == 1.0
    assert GeometricRefiner(fit_bottom=True)._score(np.append(params, 0), box, targets, cams) == 0.5
