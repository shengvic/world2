"""Direct review uses the recorded segmentation and independently rendered proxy geometry."""

from pathlib import Path

import numpy as np
import pytest

from world2.capture.synthetic import SimRoom
from world2.common.io import load_npz, save_npz
from world2.eval.silhouette_alignment import compare_saved, object_counts
from world2.render.backend import CpuSplatRenderer
from world2.render.compositor import SceneAssets, render_rollout
from world2.sim.rollout import Rollout


def test_union_includes_misses_and_wrong_ids_even_for_one_pixel() -> None:
    saved = np.array([[-1, 0, 1, -2, 3]])
    proxy = np.array([[-2, 0, 2, 1, -1]])
    assert object_counts(saved, proxy, [0, 1, 2, 3, 4]) == [
        {"id": 0, "saved": 1, "proxy": 1, "intersection": 1, "union": 1},
        {"id": 1, "saved": 1, "proxy": 1, "intersection": 0, "union": 2},
        {"id": 2, "saved": 0, "proxy": 1, "intersection": 0, "union": 1},
        {"id": 3, "saved": 1, "proxy": 0, "intersection": 0, "union": 1},
    ]
    with pytest.raises(ValueError, match="unknown"):
        object_counts(saved, proxy, [0, 1, 3])
    with pytest.raises(ValueError, match="shape"):
        object_counts(saved, proxy.T, [0, 1, 2, 3])


def test_compare_uses_saved_seg_and_proxy_geometry(
    tmp_path: Path, simroom: SimRoom, renderer: CpuSplatRenderer
) -> None:
    p = simroom.program
    directory = tmp_path / "r00000"
    ids = [o.id for o in p.objects]
    poses = np.array([[*o.pose.pos, *o.pose.quat] for o in p.objects])
    r = Rollout(
        np.arange(2),
        np.stack([poses, poses]),
        np.tile([0, 0, 0, 1, 0, 0, 0], (2, 1)),
        np.zeros((2, 2)),
        simroom.cameras[:2],
        ids,
    )
    r.save(directory)
    # Erase the recon ids. The proxy still has objects. Comparing with a second recon render would miss this.
    gs = simroom.gaussians.clone()
    gs.object_ids.fill_(-1)
    assets = SceneAssets.from_program(p, gs, spacing=0.2)
    render_rollout(r, assets, renderer, directory, modes=("proxy", "seg"))
    report = compare_saved(directory, assets, renderer)
    assert report["frames"] == 2
    assert report["object_frames"] > 0
    assert report["pooled_iou"] == 0.0
    assert report["missed"] == report["object_frames"]
    assert report["max_proxy_mae"] < 0.1
    seg = load_npz(directory / "seg.npz")["seg"]
    save_npz(directory / "seg.npz", seg=seg[:1])
    with pytest.raises(ValueError, match="shape"):
        compare_saved(directory, assets, renderer)


def test_replay_control_detects_a_saved_frame_from_a_different_pass(
    tmp_path: Path, simroom: SimRoom, renderer: CpuSplatRenderer, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from experiments.simroom_controls import replay_saved

    p = simroom.program
    ids = [o.id for o in p.objects]
    poses = np.array([[*o.pose.pos, *o.pose.quat] for o in p.objects])
    ro = Rollout(
        np.array([0.0]), poses[None], np.array([[0, 0, 0, 1, 0, 0, 0]]), np.zeros((1, 2)), simroom.cameras[:1], ids
    )
    ro.save(tmp_path)
    assets = SceneAssets.from_program(p, simroom.gaussians, spacing=0.2)
    render_rollout(ro, assets, renderer, tmp_path, modes=("seg",))
    assert replay_saved(tmp_path, assets, renderer) == 1
    seg = load_npz(tmp_path / "seg.npz")["seg"]
    seg[0, 0, 0] = 1 if seg[0, 0, 0] != 1 else -1
    save_npz(tmp_path / "seg.npz", seg=seg)
    with pytest.raises(ValueError, match="replay"):
        replay_saved(tmp_path, assets, renderer)


def test_simroom_control_remaps_original_ids_and_restores_only_the_requested_band(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from experiments.simroom_ownership import control_ids

    matches = [{"class_match": True, "gt_id": 0, "pred_id": 1}, {"class_match": True, "gt_id": 1, "pred_id": 0}]
    original = np.array([-1, 0, 0, 1, 1, -1])
    saved = np.array([-1, 1, -1, -1, -1, 0])
    excluded = np.array([True, False, True, True, False, False])
    controls = control_ids(original, saved, matches, excluded, {0})
    assert controls["band_static"].tolist() == [-1, 1, 1, -1, -1, 0]
    assert controls["band_all"].tolist() == [-1, 1, 1, 0, -1, 0]
    assert controls["reference"].tolist() == [-1, 1, 1, 0, 0, -1]
    assert saved.tolist() == [-1, 1, -1, -1, -1, 0]
    with pytest.raises(ValueError, match="mapping"):
        control_ids(original, saved, matches + matches[:1], excluded, {0})
    with pytest.raises(ValueError, match="mapping"):
        control_ids(original, saved, matches[1:], excluded, {0})
    with pytest.raises(ValueError, match="mapping"):
        control_ids(original, saved, [matches[0], {**matches[1], "pred_id": 1}], excluded, {0})
    with pytest.raises(ValueError, match="excluded"):
        control_ids(original, saved, matches, ~excluded, {0})


def test_static_shape_control_preserves_proxy_ids_and_dynamic_geometry(
    simroom: SimRoom,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from experiments.simroom_ownership import static_control

    original = simroom.program
    recovered = original.model_copy(deep=True)
    matches = [{"pred_id": o.id, "gt_id": o.id} for o in original.objects]
    # Change all proxy centres and permute the first two predicted IDs.
    for obj in recovered.objects:
        obj.pose.pos = [9, 8, 7]
    first, second = recovered.objects[:2]
    first.id, second.id = second.id, first.id
    matches[0]["pred_id"], matches[1]["pred_id"] = first.id, second.id
    control = static_control(recovered, original, matches)
    assert control.dynamic_objects() == recovered.dynamic_objects()
    assert control.object_by_id(first.id).pose == original.objects[0].pose
    assert control.object_by_id(first.id).pose != first.pose
    assert [o.id for o in control.objects] == [o.id for o in recovered.objects]


def test_fixed_mask_error_counts_swaps_in_both_object_masks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from experiments.simroom_ownership import mask_errors

    saved = np.array([[0, 0, 1, -1]])
    proxy = np.array([[0, 1, -1, 1]])
    assert mask_errors(object_counts(saved, proxy, [0, 1, 2])) == 4
    assert mask_errors(object_counts(proxy, proxy, [0, 1, 2])) == 0
    assert mask_errors([]) == 0
