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
