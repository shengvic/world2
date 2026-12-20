"""SimRoom should recover the physical faces, including the ones hidden by architecture masking."""

from pathlib import Path

import numpy as np
import pytest
import torch

from world2 import stages
from world2.capture.synthetic import SimRoom
from world2.common.budget import TimeBudget
from world2.common.paths import Workspace
from world2.eval.proxy_metrics import box_iou_3d
from world2.kaggle.artifacts import write_manifest
from world2.proxy.program import BoxShape, Pose, SceneObject, SceneProgram
from world2.recon.gaussians import GaussianSet
from world2.render.mesh2splat import box_to_gaussians, program_to_gaussians, surface_gaussians


def _tilted_box() -> tuple[SceneObject, GaussianSet, np.ndarray]:
    # Off the room axes, crossing the 45 degree ambiguity, with one edge just over four grid cells.
    obj = SceneObject(
        id=38,
        name="test",
        cls="unknown",
        shape=BoxShape(size=[0.806, 0.55, 0.75]),
        pose=Pose.from_yaw([1.2, -0.4, 0.375], np.pi / 4),
    )
    g = box_to_gaussians(np.array(obj.bbox_size()), np.array(obj.pose.pos), np.array(obj.pose.quat), np.ones(3), 0.2)
    g.quats += torch.randn(g.quats.shape, generator=torch.Generator().manual_seed(7)) * 0.002
    local = (g.means.numpy() - obj.pose.pos) @ obj.pose.matrix()[:3, :3]
    # The initial lift discarded the floor band and the whole +x face.
    ids = np.where((g.means.numpy()[:, 2] > 0.12) & (local[:, 0] < 0.4), obj.id, -1)
    return obj, g, ids


def test_fit_recovers_unlabelled_face_and_preserves_sampling_density() -> None:
    from world2.proxy.surfaces import fit_surface_boxes

    target, g, ids = _tilted_box()
    seed = target.model_copy(
        update={"shape": BoxShape(size=[0.6, 0.6, 0.7]), "pose": Pose.from_yaw([1, -0.5, 0.35], 0)}
    )
    fit = fit_surface_boxes(g, [seed], ids, {seed.id: [("a", 2), ("b", 6)]}, 0.2)[seed.id]
    assert fit.obj.id == seed.id
    assert box_iou_3d(fit.obj, target) > 0.99
    # Rounding 0.806 down to 0.8 would lose a whole column of samples.
    assert max(fit.obj.bbox_size()) > 0.8


def test_fit_can_follow_several_rows_of_occluded_top_samples() -> None:
    from world2.proxy.surfaces import fit_surface_boxes

    obj, g, ids = _tilted_box()
    local = (g.means.numpy() - obj.pose.pos) @ obj.pose.matrix()[:3, :3]
    ids[local[:, 0] >= -0.05] = -1  # hide more than one sample pitch on the right
    fits = fit_surface_boxes(g, [obj], ids, {obj.id: [("a", 1), ("b", 3)]}, 0.2)
    assert obj.id in fits
    assert box_iou_3d(fits[obj.id].obj, obj) > 0.99
    assert len(fits[obj.id].indices) == len(g)


def test_same_height_neighbours_cannot_form_one_wide_box() -> None:
    from world2.proxy.surfaces import fit_surface_boxes

    objs = [
        SceneObject(id=i, name=str(i), cls="thing", shape=BoxShape(size=[0.8] * 3), pose=Pose.from_yaw([x, 0, 0.4], 0))
        for i, x in enumerate((-0.41, 0.41))
    ]
    g = GaussianSet.concat(
        [
            box_to_gaussians(
                np.array(o.bbox_size()), np.array(o.pose.pos), np.array(o.pose.quat), np.ones(3), 0.2, o.id
            )
            for o in objs
        ]
    )
    views = {o.id: [("a", o.id), ("b", 1 - o.id)] for o in objs}
    fits = fit_surface_boxes(g, objs, g.object_ids.numpy(), views, 0.2)
    for oid, fit in fits.items():  # a conservative fallback is OK
        assert np.all(g.object_ids.numpy()[fit.indices] == oid)
        assert box_iou_3d(fit.obj, objs[oid]) > 0.99


def test_fit_requires_multiple_views_and_six_supported_faces() -> None:
    from world2.proxy.surfaces import fit_surface_boxes

    obj, g, ids = _tilted_box()
    views = {obj.id: [("a", 1), ("b", 1)]}
    assert fit_surface_boxes(g, [obj], ids, {obj.id: [("a", 1), ("a", 2)]}, 0.2) == {}
    above_floor = g.means[:, 2] > 0.01
    assert fit_surface_boxes(g.subset(above_floor), [obj], ids[above_floor.numpy()], views, 0.2) == {}
    g.scales_log.zero_()  # isotropic, no reliable surface orientation
    assert fit_surface_boxes(g, [obj], ids, views, 0.2) == {}


def test_surface_ownership_distinguishes_opposite_normals_and_rejects_interior_points() -> None:
    from world2.proxy.surfaces import fit_surface_boxes, surface_ownership

    obj, g, seeds = _tilted_box()
    # The floor is coincident with the bottom. A wall, an interior point
    # and a point coplanar but outside the footprint are also background.
    x, y, z = obj.pose.pos
    other = surface_gaussians(
        np.array([[x, y, 0], [x, y, z], [x + 0.8, y, z * 2], [x, y, z * 2]]),
        np.array([[0, 0, 1], [0, 0, 1], [0, 0, 1], [0, 0, -1]]),
        np.ones(3),
        0.2,
    )
    combined = GaussianSet.concat([g, other])
    ids = np.r_[seeds, [-1, obj.id, -1, -1]]
    fits = fit_surface_boxes(combined, [obj], ids, {obj.id: [("a", 1), ("b", 1)]}, 0.2)
    actual = surface_ownership(ids, fits)
    np.testing.assert_array_equal(actual[: len(g)], obj.id)
    np.testing.assert_array_equal(actual[len(g) :], -1)
    assert ids[-3] == obj.id  # do not mutate the original lift


def test_only_merge_split_views_when_a_single_box_explains_every_sample() -> None:
    from world2.proxy.surfaces import SurfaceFit, surface_fragments

    obj, _, _ = _tilted_box()
    # Three groups land on the same box. Group 2 co-occurs with the box in one
    # camera, group 3 has an unexplained point, only group 1 is fully redundant.
    ids = np.array([obj.id, obj.id, 1, 1, 1, 2, 2, 2, 3, 3, 3])
    fits = {obj.id: SurfaceFit(obj, np.arange(len(ids) - 1))}
    members = {
        obj.id: [("a", 0), ("b", 0)],
        1: [("c", 0), ("d", 1)],
        2: [("a", 1), ("e", 1)],
        3: [("f", 2), ("g", 1)],
    }
    assert surface_fragments(ids, fits, members) == {1: obj.id}


def test_surface_ownership_respects_fallbacks_and_handles_conflicts_without_order_bias() -> None:
    from world2.proxy.surfaces import SurfaceFit, surface_ownership

    a, _, _ = _tilted_box()
    b = a.model_copy(update={"id": 19})
    fits = {a.id: SurfaceFit(a, np.array([0, 1, 2, 4, 5])), b.id: SurfaceFit(b, np.array([1, 3, 4, 5]))}
    ids = np.array([-1, -1, b.id, a.id, a.id, 92, 92, a.id])
    want = [a.id, -1, a.id, b.id, a.id, 92, 92, -1]
    np.testing.assert_array_equal(surface_ownership(ids, fits), want)
    np.testing.assert_array_equal(surface_ownership(ids, dict(reversed(fits.items()))), want)
    np.testing.assert_array_equal(surface_ownership(ids, {}), ids)


def test_simroom_added_box_uses_its_cell_pitch_in_rgb_and_proxy(simroom: SimRoom) -> None:
    from world2.eval.edit_e2e import build_e2e_edits
    from world2.proxy.edit import EditFile, apply_edits
    from world2.render.edit import edit_splats

    before = simroom.program.copy_with(meta={"cell_pitch_ids": []})
    after = apply_edits(before, build_e2e_edits(before, before.name))
    edited, _ = edit_splats(simroom.gaussians, before, after)
    added = after.object_by_name("crate_e2e")
    rgb = edited.by_object(added.id)
    proxy = program_to_gaussians(after, 0.2, include_room=False).by_object(added.id)
    assert len(rgb) == 6 * 2 * 2
    torch.testing.assert_close(rgb.scales, torch.tensor([0.105, 0.105, 0.0225]).expand(24, -1))
    torch.testing.assert_close(rgb.scales, proxy.scales)
    torch.testing.assert_close(rgb.means, proxy.means)
    assert before.meta["cell_pitch_ids"] == []
    # Carry the sample pitch through later edits. A copy of an existing reconstructed
    # object, unlike a copy of an added primitive, must keep its original footprint.
    ops = [
        {"op": "duplicate", "id": added.id, "to": {"pos": [0, 1]}},
        {"op": "duplicate", "id": after.object_by_name("chair").id, "to": {"pos": [1, 1]}},
    ]
    follow = EditFile.model_validate(
        {"schema": "world2.edits/1", "scene": before.name, "name": "again", "base_program_sha": after.sha(), "ops": ops}
    )
    again = apply_edits(after, follow)
    assert again.meta["cell_pitch_ids"] == [added.id, added.id + 1]


def test_surface_comparison_enforces_paired_inputs_and_new_viewpoints(
    simroom: SimRoom, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from experiments.simroom_surfaces import check_pair, held_out_views

    program, g = simroom.program, simroom.gaussians
    other = g.clone()
    other.object_ids.fill_(-1)
    check_pair(program, g, program, other)
    other.means[0, 0] += 0.001
    with pytest.raises(ValueError, match="means"):
        check_pair(program, g, program, other)
    with pytest.raises(ValueError, match="object"):
        check_pair(program, g, program.copy_with(objects=program.objects[1:]), g)
    views = held_out_views()
    assert len({v.name for v in views}) == len(views) == 24
    assert all(not np.allclose(o.viewmat, v.viewmat) for o in simroom.cameras for v in views)


@pytest.mark.slow
def test_simroom_rebuilds_old_rollouts_when_only_ownership_changes(tmp_path: Path, simroom: SimRoom) -> None:
    from world2.common.io import load_npz

    ws = Workspace(tmp_path)
    scene = "simroom"
    proxy = ws.stage_dir("proxy", scene)
    simroom.program.save(proxy / "scene_program.json")
    g = simroom.gaussians.clone()
    g.object_ids.fill_(-1)
    g.save_pt(proxy / "splats.pt")
    write_manifest(proxy, "proxy", scene, "done", {}, [])
    cfg = stages.load_stage_config("rollouts", scene, ["n_rollouts=1", "duration_s=0.5"])
    path = ws.stage_dir("rollouts", scene) / "rollouts/r00000/seg.npz"
    stages.run("rollouts", scene, cfg, ws, TimeBudget.unlimited())
    assert not (load_npz(path)["seg"] >= 0).any()
    simroom.gaussians.save_pt(proxy / "splats.pt")
    stages.run("rollouts", scene, cfg, ws, TimeBudget.unlimited())
    assert (load_npz(path)["seg"] >= 0).any()
    assert len(list(ws.cache_dir().rglob("seg.npz"))) == 1
    # Identical tensors serialized again still describe the same render.
    stamp = path.stat().st_mtime_ns
    simroom.gaussians.save_pt(proxy / "splats.pt")
    stages.run("rollouts", scene, cfg, ws, TimeBudget.unlimited())
    assert path.stat().st_mtime_ns == stamp


@pytest.mark.slow
def test_simroom_proxy_recovers_physical_boxes_without_reference_geometry(tmp_path: Path) -> None:
    ws = Workspace(tmp_path)
    scene = "simroom"
    stages.run("capture", scene, stages.load_stage_config("capture", scene), ws, TimeBudget.unlimited())
    gt = ws.stage_dir("capture", scene) / "gt"
    reference = SceneProgram.load(gt / "scene_program.json")
    # Keep the class names and masks. Neither the stored box coordinates nor the input
    # Gaussian labels, row order or texture can tell the solver where to put a box.
    decoys = [
        o.model_copy(update={"shape": BoxShape(size=[0.25] * 3), "pose": Pose.from_yaw([0, 0, 0.125], 0)})
        for o in reference.objects
    ]
    reference.copy_with(objects=decoys).save(gt / "scene_program.json")
    g = GaussianSet.load_pt(gt / "splats.pt")
    gen = torch.Generator().manual_seed(13)
    g = g.subset(torch.randperm(len(g), generator=gen))
    truth = g.object_ids.numpy().copy()
    g.object_ids.fill_(-1)
    g.sh0.zero_()
    g.means += torch.randn(g.means.shape, generator=gen) * 0.003
    rec = ws.stage_dir("recon", scene)
    g.save_pt(rec / "splats.pt")
    write_manifest(rec, "recon", scene, "done", {}, [])

    metrics = stages.run("proxy", scene, stages.load_stage_config("proxy", scene), ws, TimeBudget.unlimited())
    proxy = ws.stage_dir("proxy", scene)
    actual = SceneProgram.load(proxy / "scene_program.json")
    by_class = {o.cls: o for o in actual.objects}
    assert len(actual.objects) == len(by_class) == len(reference.objects)
    for name in ("cabinet", "desk"):
        expected = reference.object_by_name(name)
        assert box_iou_3d(by_class[expected.cls], expected) > 0.97
    assert min(box_iou_3d(by_class[o.cls], o) for o in reference.objects) > 0.94
    assert metrics["per_object_iou"] == metrics["per_object_iou_exported"]
    assert by_class["chair"].mobility == "dynamic"
    expected_ids = np.full_like(truth, -1)
    for o in reference.objects:
        expected_ids[truth == o.id] = by_class[o.cls].id
    exported = GaussianSet.load_pt(proxy / "splats.pt")
    np.testing.assert_array_equal(np.load(proxy / "object_ids.npy"), expected_ids)
    np.testing.assert_array_equal(exported.object_ids.numpy(), expected_ids)
    torch.testing.assert_close(exported.means, g.means)
    # Plane jitter can leave 3D IoU almost unchanged yet make the proxy renderer
    # introduce an entire extra row of samples (e.g. 160 instead of 144 on the desk).
    proxy_samples = program_to_gaussians(actual, g.meta["spacing"], include_room=False)
    for obj in actual.objects:
        assert len(proxy_samples.by_object(obj.id)) == len(exported.by_object(obj.id)), obj.cls
    assert metrics["surface_boxes"]["fitted_ids"] == sorted(o.id for o in actual.objects)
    assert metrics["surface_boxes"]["restored_from_architecture"] > 0

    # Thin the input masks while retaining all samples. The lift now splits
    # the bed across disjoint view groups and misses several desk rows.
    from world2.common.camera import load_cameras, save_cameras

    path = gt.parent / "cameras.json"
    cameras = load_cameras(path)
    for subset in (cameras[::2], cameras[1::2]):
        save_cameras(path, subset)
        stages.run("proxy", scene, stages.load_stage_config("proxy", scene), ws, TimeBudget.unlimited())
        sparse = SceneProgram.load(proxy / "scene_program.json")
        assert len(sparse.objects) == len(reference.objects)
        predicted = {o.cls: o for o in sparse.objects}
        for obj in reference.objects:
            assert box_iou_3d(predicted[obj.cls], obj) > 0.94
            expected_ids[truth == obj.id] = predicted[obj.cls].id
        np.testing.assert_array_equal(np.load(proxy / "object_ids.npy"), expected_ids)
