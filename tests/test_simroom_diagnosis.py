"""Synthetic controls for the capture and old-camera diagnostics. No acceptance thresholds."""

from pathlib import Path

import numpy as np
import pytest

from world2.common.camera import Camera
from world2.common.io import load_json, sha256_file, sha256_json
from world2.proxy.program import BoxShape, Pose, SceneObject
from world2.recon.gaussians import GaussianSet

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _experiment_path(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(ROOT))


def test_hull_error_separates_off_box_rays_from_hidden_and_visible_surfaces() -> None:
    from experiments.simroom_diagnosis import hull_errors

    # Pixels 0 and 1 lose a match. Only ray 1 hits the physical box.
    # Pixel 2 gains a match. 3–5 are three different false positives.
    target = np.array([1, 1, 1, 0, 0, 0, 0], bool)
    old = np.array([1, 1, 0, 0, 0, 0, 0], bool)
    new = np.array([0, 0, 1, 1, 1, 1, 0], bool)
    hit = np.array([0, 1, 1, 1, 1, 0, 0], bool)
    visible = np.array([0, 1, 1, 1, 0, 0, 0], bool)
    result = hull_errors(target, old, new, hit, visible)
    assert result["lost"] == 2 and result["lost_outside"] == 1 and result["gained"] == 1
    assert result["old_fp"] == 0 and result["old_fn"] == 1
    assert result["new_fp"] == 3 and result["new_fn"] == 2
    assert result["new_fp_hidden"] == result["new_fp_visible"] == result["new_fp_outside"] == 1


def test_visible_box_ids_respect_occlusion_and_empty_rays() -> None:
    from experiments.simroom_diagnosis import visible_box_ids

    depths = {7: np.array([[3, np.inf, 4, 2]]), 2: np.array([[1, np.inf, np.inf, 5]])}
    np.testing.assert_array_equal(visible_box_ids(depths), [[2, -1, 7, 7]])


def test_pixel_contributions_include_transmittance_in_depth_order_and_alpha_cut() -> None:
    from experiments.simroom_diagnosis import pixel_trace

    cam = Camera("centre", 1, 1, 1, 1, 0.5, 0.5, np.eye(3), np.zeros(3))
    # Far box stored before nearer background. Through 60% remaining light its 80% gives 48%.
    gs = GaussianSet.concat(
        [
            GaussianSet.from_points(np.array([[0, 0, depth]]), np.zeros((1, 3)), opacity=op, object_ids=np.array([oid]))
            for depth, op, oid in [(2, 0.8, 7), (1, 0.4, -1)]
        ]
    )
    scores, weights = pixel_trace(gs, cam, [7], 7, 0, 0)
    assert weights is not None
    np.testing.assert_allclose(weights, np.array([0.48, 0.4]), atol=1e-6)
    assert scores["winner"] == 7
    assert scores["alpha"] == pytest.approx(0.88)
    assert scores["margin"] == pytest.approx(0.08, abs=1e-6)
    gs.opacities_logit.fill_(-3)
    scores, _ = pixel_trace(gs.subset(np.array([0])), cam, [7], 7, 0, 0)
    assert scores["margin"] > 0 and scores["winner"] == -1


def test_scale_attribution_checks_each_contributor_and_keeps_other_tensors_fixed() -> None:
    from experiments.simroom_diagnosis import scale_effects

    cam = Camera("test", 1, 1, 2, 2, 0.5, 0.5, np.eye(3), np.zeros(3))
    gs = GaussianSet.from_points(
        np.array([[0.5, 0, 1], [0.8, 0, 2]]), np.zeros((2, 3)), scale=0.3, opacity=0.8, object_ids=np.array([-1, 7])
    )
    old = gs.scales_log.clone()
    new = old.clone()
    new[0] -= 0.5
    new[1] += 0.5
    effects = scale_effects(gs, new, cam, [7], 7, 0, 0)
    assert effects["contributors"] == 2
    assert effects["max_individual"] == max(effects["room_only"], effects["object_only"])
    assert effects["before"] < min(effects["room_only"], effects["object_only"])
    assert effects["max_individual"] < effects["after"]
    np.testing.assert_array_equal(gs.scales_log.numpy(), old.numpy())


def test_viewport_probe_measures_the_same_pixel_after_padding_or_resizing() -> None:
    from experiments.simroom_diagnosis import pixel_trace, viewport_probe

    cam = Camera("test", 5, 3, 5, 5, 2.5, 1.5, np.eye(3), np.zeros(3))
    # Object centred on pixel (1, 2), against an empty background.
    gs = GaussianSet.from_points(
        np.array([[-0.2, 0.2, 1]]), np.ones((1, 3)), scale=0.1, opacity=0.9, object_ids=np.array([7])
    )
    native, _ = pixel_trace(gs, cam, [7], 7, 1, 2)
    padded = viewport_probe(gs, cam, [7], 7, 1, 2, pad=2)
    assert padded["mean_margin"] == pytest.approx(native["margin"])
    assert padded["frame_pixels"] == native["object_pixels"]
    scaled = viewport_probe(gs, cam, [7], 7, 1, 2, scale=4)
    assert scaled["pixel_samples"] == scaled["object_samples"] == 16
    assert 0 < scaled["mean_margin"] < padded["mean_margin"]

    # An off-screen centre has a different covariance clamp on the wider canvas.
    gs.means[0] = gs.means.new_tensor([-0.8, 0.6, 1.0])
    gs.scales_log.fill_(np.log(0.32))
    corner, _ = pixel_trace(gs, cam, [7], 7, 0, 2)
    wide = viewport_probe(gs, cam, [7], 7, 0, 2, pad=2)
    assert wide["mean_margin"] != pytest.approx(corner["margin"])
    locked = viewport_probe(gs, cam, [7], 7, 0, 2, pad=2, lock_limits=True)
    assert locked["mean_margin"] == pytest.approx(corner["margin"])
    assert viewport_probe(gs, cam, [7], 7, 0, 2, pad=2) == wide


def test_physical_ray_checks_use_pixel_centres_and_rotated_box_extents() -> None:
    from experiments.simroom_diagnosis import ray_depth

    cam = Camera("test", 3, 1, 2, 2, 1.5, 0.5, np.eye(3), np.zeros(3))
    obj = SceneObject(
        id=3, name="thing", cls="box", shape=BoxShape(size=[3, 1, 1]), pose=Pose.from_yaw([0, 0, 2.5], np.pi / 2)
    )
    depth = ray_depth(obj, cam)
    np.testing.assert_allclose(depth, [[np.inf, 2.0, np.inf]])
    obj.pose = Pose.from_yaw([0, 0, 2.5], 0)
    np.testing.assert_allclose(ray_depth(obj, cam), [[np.sqrt(5), 2.0, np.sqrt(5)]])


def test_exact_l1_target_is_stationary_and_input_probe_keeps_the_source() -> None:
    from experiments.simroom_diagnosis import first_step
    from world2.recon.dataset import PosedImage
    from world2.recon.train import ReconConfig
    from world2.render.backend import CpuSplatRenderer

    gs = GaussianSet.from_points(np.array([[0.04, -0.02, 1.3]]), np.ones((1, 3)), scale=0.25)
    original = gs.means.clone()
    cam = Camera("test", 5, 3, 4, 4, 2.5, 1.5, np.eye(3), np.zeros(3))
    target = CpuSplatRenderer().render_torch(gs, cam)[0].detach()
    scene = PosedImage(cam, target)
    cfg = ReconConfig(ssim_weight=0)
    exact = first_step(cfg, scene, gs, 1.0)
    assert exact["loss"] == exact["max_gradient"] == exact["max_coordinate_step_mm"] == 0
    changed = first_step(cfg, PosedImage(cam, target * 0.75), gs, 1.0)
    assert changed["loss"] > 0 and changed["max_gradient"] > 0 and changed["max_coordinate_step_mm"] > 0
    np.testing.assert_array_equal(gs.means.numpy(), original.numpy())


def test_diagnosis_binds_both_inputs_and_reconstructs_the_two_medians() -> None:
    d = ROOT / "docs/results"
    old = load_json(d / "simroom.silhouette.json")
    current = d / "simroom.silhouette-surfaces.json"
    record = d / "simroom.diagnosis.json"
    assert record.exists(), "the paired diagnosis has not been generated"
    result = load_json(record)
    assert result["inputs"]["before_runs"] == sha256_json(old["runs"])
    assert result["inputs"]["before_program"] == old["sha256"]["scene_program.json"]
    assert result["inputs"]["after_review"] == sha256_file(current)
    assert result["inputs"]["after_runs"] == sha256_json(load_json(current)["runs"])
    comparison = load_json(d / "simroom.surfaces-comparison.json")
    c = result["capture"]
    assert len(c["scored_pairs"]) + len(c["skipped"]) == c["member_pairs"]
    for name, obj in c["objects"].items():
        rows = [r for r in c["scored_pairs"] if r["obj"] == name]
        assert len({r["view"] for r in rows}) == len(rows) == obj["n_views"]
        for key in ["old", "new"]:
            assert obj[key] == pytest.approx(np.mean([r[key] for r in rows]), abs=1e-10)
    for key, value in c["medians"].items():
        assert np.median([row[key] for row in c["objects"].values()]) == pytest.approx(value, abs=1e-10)
    for when, key in (("before", "old"), ("after", "new")):
        metrics = comparison["proxy"][when]
        assert metrics["mask_agreement_median"] == metrics["mask_agreement_median_exported"]
        assert c["medians"][key] == pytest.approx(metrics["mask_agreement_median"], abs=1e-10)
    counts = c["errors"]
    assert counts["old_fn"] + counts["lost"] - counts["gained"] == counts["new_fn"]
    assert counts["new_fp"] == sum(counts["new_fp_" + side] for side in ("visible", "hidden", "outside"))
    for key in ("lost", "lost_outside"):
        assert counts[key] == sum(r[key] for r in c["scored_pairs"])


def test_corner_weights_and_projection_controls_are_paired() -> None:
    d = ROOT / "docs/results"
    pixel = load_json(d / "simroom.diagnosis.json")["corner"]
    comparison = load_json(d / "simroom.surfaces-comparison.json")
    assert pixel["original_poses"] == comparison["original_poses"]["results"]["both"]
    assert pixel["trained"]["object_pixels"] == 1 and pixel["proxy"]["object_pixels"] == 0
    rows = pixel["contributors"]["rows"]
    assert sum(r["after"] for r in rows) == pytest.approx(pixel["trained"]["object_weight"])
    assert sum(r["before"] for r in rows) == pytest.approx(pixel["initial"]["object_weight"])
    for name in ("trained", "initial", "proxy"):
        controls = pixel["viewport"][name]
        assert controls["pad_2_fixed_limits"]["mean_margin"] == pytest.approx(pixel[name]["margin"], abs=1e-6)
        assert controls["scale_4"]["pixel_samples"] == 16


def test_training_trace_preserves_optimizer_order_and_matches_the_saved_replay() -> None:
    result = load_json(ROOT / "docs/results/simroom.diagnosis.json")
    pixel = result["corner"]
    trace = result["training"]
    assert trace["margins"][-1] == pytest.approx(pixel["trained"]["margin"], abs=1e-6)
    assert trace["first_positive"] == next(i for i, x in enumerate(trace["margins"]) if x > 0)
    assert len(trace["margins"]) == 121
    switches = np.flatnonzero(np.diff(np.array(trace["margins"]) > 0)) + 1
    assert [change["step"] for change in trace["crossings"]] == switches.tolist() == [112]
    for change in trace["crossings"]:
        step = change["step"]
        assert (trace["margins"][step - 1] > 0) != (trace["margins"][step] > 0)
        assert change["order"] == ["means", "quats", "scales_log", "opacities_logit", "sh0", "shN"]
        partial = change["cumulative"]
        assert partial["quats"] < 0 < partial["scales_log"]
        assert partial["opacities_logit"] == partial["sh0"] == partial["shN"] == trace["margins"][step]
        scales = change["scales"]
        assert scales["before"] == partial["quats"] and scales["after"] == partial["scales_log"]
        assert scales["max_individual"] < 0 < min(scales["room_only"], scales["object_only"])
    assert "controls" in trace, "the precision and background controls have not been reproduced"
    controls = trace["controls"]
    assert controls["png_black"]["replay"] == pixel["original_poses"]
    assert controls["png_black"]["margin"] == trace["margins"][-1]
    assert controls["float_matched"]["first"]["max_image_error"] == 0
    assert controls["matched_l1"]["max_coordinate_step_mm"] == 0
    for background in ("black", "matched"):
        recorded = controls["png_" + background]
        continuous = controls["float_" + background]
        assert recorded["margin"] > 0 > continuous["margin"]
        assert continuous["replay"]["spurious"] == continuous["replay"]["missed"] == 0
