import numpy as np

from world2.eval.proxy_metrics import box_iou_3d, match_objects
from world2.proxy.lift import lift_masks
from world2.proxy.objects import objects_from_lift
from world2.proxy.planes import architecture_mask, estimate_room, fit_floor, floor_alignment
from world2.proxy.program import SceneProgram
from world2.proxy.refine import GeometricRefiner, proxy_mask_agreement
from world2.proxy.segment import load_masks, save_masks


def _lift(rendered):  # type: ignore[no-untyped-def]
    room = rendered.room
    excl = architecture_mask(room.gaussians.means.numpy(), room.program.room, 0.2)
    res = lift_masks(room.gaussians, rendered.views, room.cameras, None, depth_tol=0.2, exclude=excl)
    return res, excl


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


def test_objects_match_ground_truth(rendered) -> None:  # type: ignore[no-untyped-def]
    room = rendered.room
    res, _ = _lift(rendered)
    objs, remap = objects_from_lift(
        room.gaussians, res.object_ids, res.groups, room.program.bounds(), room.spec.height, spacing=0.2
    )
    prog = room.program.copy_with(objects=objs)
    m = match_objects(prog, room.program)
    assert m["recovered_frac"] >= 0.5 and m["class_acc"] >= 0.5
    assert remap.max() == len(objs) - 1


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
    assert counts == {"on_floor": 2, "supported": 1, "fixed_unsupported": 1, "fixed_overlap": 1}
    by_name = {o.name: o for o in settled}
    assert abs(by_name["object_1"].pose.pos[2] - 0.85) < 1e-6 and by_name["object_1"].mobility == "dynamic"
    assert by_name["object_2"].mobility == "static" and by_name["object_3"].mobility == "static"


def test_room_from_floor_ignores_doorway_points() -> None:
    from world2.proxy.planes import estimate_room_from_floor

    rng = np.random.default_rng(0)
    floor = np.column_stack([rng.uniform(-3, 3, 4000), rng.uniform(-2, 2, 4000), rng.normal(0, 0.01, 4000)])
    walls = np.column_stack([rng.uniform(-3, 3, 2000), rng.choice([-2.0, 2.0], 2000), rng.uniform(0, 2.7, 2000)])
    hallway = np.column_stack([rng.uniform(-12, -3.5, 1500), rng.uniform(-1, 1, 1500), rng.uniform(0.3, 2.5, 1500)])
    pts = np.concatenate([floor, walls, hallway])
    room, yaw = estimate_room_from_floor(pts)
    xmin, xmax, ymin, ymax = room.bounds()
    assert abs(yaw) < 0.05 and abs(xmin + 3) < 0.15 and abs(xmax - 3) < 0.15 and abs(ymax - 2) < 0.15
    assert 2.6 <= (room.ceiling_height or 0) <= 2.75


def test_refiner_view_cap(rendered) -> None:  # type: ignore[no-untyped-def]
    ref = GeometricRefiner(max_views=2)
    vmap = {v.name: v for v in rendered.views}
    members = [(v.name, sid) for v in rendered.views for sid in v.segment_ids()[:1]]
    full = ref._targets(members, vmap)
    capped = ref._targets(members, vmap, 2)
    assert len(full) == len(rendered.views) and len(capped) == 2
    assert min(int(m.sum()) for m in capped.values()) >= sorted(int(m.sum()) for m in full.values())[-2]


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
