"""Planar localization from an image and a depth render of the map."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import cv2
import numpy as np
import pytest

from world2.common.camera import Camera
from world2.eval import relocalize_real as rr
from world2.eval import report
from world2.render.backend import RenderOutput
from world2.stages import load_stage_config


@pytest.fixture
def wall() -> tuple[Camera, Callable[[Camera], RenderOutput]]:
    # Off-centre intrinsics, pitch, roll and a heading near the wrap at pi.
    cam = Camera.look_at("wall", [0, 0, 1.5], [-3.4, 0.03, 1.0], 352, 224)
    c, s = np.cos(0.18), np.sin(0.18)
    roll = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    K = np.array([[258, 0, 180.5], [0, 251, 101.5], [0, 0, 1]])
    ref = Camera.from_c2w(cam.name, cam.with_pose(roll @ cam.R, roll @ cam.t).c2w, K, cam.w, cam.h)
    texture = np.random.default_rng(12).random((768, 768), dtype=np.float32)
    texture = cv2.GaussianBlur(texture, (5, 5), 1.1)

    def render(view: Camera) -> RenderOutput:
        rays = view.ray_dirs()
        xyz = view.position + rays * ((-3.4 - view.position[0]) / rays[:, :, :1])
        z = (xyz - view.position) @ view.forward
        uv = (xyz[:, :, 1:] * 79 + 320).astype(np.float32)
        gray = cv2.remap(texture, uv, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        return RenderOutput(np.repeat(gray[:, :, None], 3, axis=2), z, np.ones_like(z))

    return ref, render


def test_three_arms_follow_the_observed_image(wall: tuple[Camera, Callable[[Camera], RenderOutput]]) -> None:
    ref, render = wall
    # Deliberately disagree with the evaluation reference. Only the rendered arm should recover it.
    p = rr.planar_pose(ref)
    photo_at = p + [0.042, 0.036, np.radians(1.1)]
    photo = render(rr.pose_from_planar(photo_at, ref)).rgb
    cfg = rr.RealRelocConfig(search="sift_depth", min_frames=1)
    result = rr.run_real_reloc([(ref.name, photo * 0.9 + 0.05, ref)], render, cfg)
    arms = result["arms"]
    expected_m, expected_deg = rr.planar_error(photo_at, p)
    for arm in ("real", "control_no_offset"):
        assert arms[arm]["median_position_m"] == pytest.approx(expected_m, abs=0.015)
        assert arms[arm]["median_rotation_deg"] == pytest.approx(expected_deg, abs=0.25)
    assert arms["control_rendered"]["median_position_m"] < 0.015
    assert arms["control_rendered"]["median_rotation_deg"] < 0.25
    assert arms["control_no_offset"]["within_one_step_share"] == 1.0
    for arm in arms.values():
        row = arm["per_frame"][0]
        assert row["alignment"]["accepted"] >= 1
        assert row["alignment"]["final_score"] < row["alignment"]["initial_score"]
        assert 2 <= row["n_renders"] <= 1 + result["config"]["sift_depth"]["iterations"]


@pytest.mark.parametrize("bad", ["flat", "nan_depth", "transparent"])
def test_no_correction_without_reliable_depth_matches(
    wall: tuple[Camera, Callable[[Camera], RenderOutput]], bad: str
) -> None:
    cam, draw = wall
    start = rr.pose_from_planar(rr.planar_pose(cam) + [0.12, -0.08, 0.12], cam)

    def render(view: Camera) -> RenderOutput:
        out = draw(view)
        if bad == "nan_depth":
            out.depth[:] = np.nan
        if bad == "transparent":
            out.alpha[:] = 0.0
        return out

    obs = draw(cam).rgb
    if bad == "flat":
        obs[:] = 0.5
    pose, info = rr.localize_depth(obs, start, render)
    np.testing.assert_array_equal(pose, rr.planar_pose(start))
    assert info["accepted"] == 0 and info["n_renders"] == 1


def test_reject_photometrically_worse_proposal(wall: tuple[Camera, Callable[[Camera], RenderOutput]]) -> None:
    cam, draw = wall
    start = rr.pose_from_planar(rr.planar_pose(cam) + [0.16, 0.06, -0.14], cam)
    calls = 0

    def render(view: Camera) -> RenderOutput:
        nonlocal calls
        calls += 1
        out = draw(view)
        if calls > 1:
            out.rgb[:] = 0
        return out

    pose, info = rr.localize_depth(draw(cam).rgb, start, render)
    np.testing.assert_array_equal(pose, rr.planar_pose(start))
    assert info["accepted"] == 0 and info["n_renders"] == calls == 2
    assert info["initial_score"] == info["final_score"]


@pytest.mark.parametrize(
    ("first_dx", "support", "retry"),
    [(0.005, 27, True), (0.30, 27, True), (0.10, 7, True), (0.10, 27, False)],
)
def test_ambiguous_first_depth_update_competes_with_neighbour_fits(
    wall: tuple[Camera, Callable[[Camera], RenderOutput]],
    monkeypatch: pytest.MonkeyPatch,
    first_dx: float,
    support: int,
    retry: bool,
) -> None:
    # Every direct fit lowers the image error. A tiny translation, a solution on
    # the search limit or support from a minority of matches still needs a check.
    start, _ = wall
    origin = rr.planar_pose(start)
    reference = origin + [0.2, 0.0, 0.0]

    def render(camera: Camera) -> RenderOutput:
        distance = np.linalg.norm(rr.planar_pose(camera)[:2] - reference[:2])
        z = np.ones((8, 8), dtype=np.float32)
        return RenderOutput(np.full((8, 8, 3), distance, dtype=np.float32), z, z)

    def propose(cam: Camera, _image: Any, _target: Any, shift: np.ndarray, cfg: Any) -> Any:
        np.testing.assert_allclose(rr.planar_pose(cam)[:2], origin[:2] + shift[:2], atol=1e-10)
        if not shift.any():
            return np.array([first_dx, 0.0, 0.0]), 30, support
        if shift[0] == cfg.retry_xy_m:
            return np.array([0.2, 0.0, 0.0]), 30, 26
        return None, 8, 1

    monkeypatch.setattr(rr, "features", lambda *_: object())
    monkeypatch.setattr(rr, "propose", propose)
    result, info = rr.localize_depth(np.zeros((8, 8, 3), dtype=np.float32), start, render)
    assert info["retries"] == (4 if retry else 0)
    assert info["accepted"] == 1 and info["final_score"] < info["initial_score"]
    assert result[0] == pytest.approx(reference[0] if retry else origin[0] + first_dx)


def test_weak_first_fit_uses_neighbouring_depth_without_changing_the_origin(
    wall: tuple[Camera, Callable[[Camera], RenderOutput]], monkeypatch: pytest.MonkeyPatch
) -> None:
    cam, render = wall
    pose = rr.planar_pose(cam)
    start = rr.pose_from_planar(pose + [0.19, 0.06, 0.15], cam)
    propose = rr.propose

    def weak_at_start(view: Camera, output: RenderOutput, obs: Any, shift: np.ndarray, cfg: Any) -> Any:
        if not shift.any():
            return None, 15, 2
        return propose(view, output, obs, shift, cfg)

    monkeypatch.setattr(rr, "propose", weak_at_start)
    result, info = rr.localize_depth(render(cam).rgb, start, render)
    assert rr.planar_error(result, pose)[0] < 0.02
    assert info["retries"] == 4 and info["accepted"] > 0
    assert info["n_renders"] <= 1 + rr.DEPTH_SEARCH.iterations + 2 * info["retries"]


def test_weak_matches_cannot_move_pose_to_an_unverified_probe(
    wall: tuple[Camera, Callable[[Camera], RenderOutput]], monkeypatch: pytest.MonkeyPatch
) -> None:
    cam, render = wall
    start = rr.pose_from_planar(rr.planar_pose(cam) + [0.15, 0.0, 0.0], cam)
    monkeypatch.setattr(rr, "propose", lambda *_: (None, 12, 2))
    result, info = rr.localize_depth(render(cam).rgb, start, render)
    np.testing.assert_array_equal(result, rr.planar_pose(start))
    assert info["accepted"] == 0 and info["n_renders"] == 5


def test_search_selection_and_resume_key() -> None:
    assert load_stage_config("reloc_real", "living_room")["search"] == "sift_depth"
    assert load_stage_config("reloc_real", "simroom")["search"] == "grid"
    grid = rr.record_config(rr.RealRelocConfig())
    settings = rr.record_config(rr.RealRelocConfig(search="sift_depth"))
    assert settings["search"] == "sift_depth" and settings["sift_depth"]["iterations"] > 0
    assert settings.get("reloc") is None and settings.get("reloc_fine") is None
    assert grid["reloc"]["xy_m"] == 0.3 and grid["reloc_fine"]["xy_m"] == 0.1
    key = rr.progress_key("test", {}, settings, {}, {"frames": []})
    before = {**settings["sift_depth"], "version": 1}
    del before["retry_near_fraction"]
    former = rr.progress_key("test", {}, {**settings, "sift_depth": before}, {}, {"frames": []})
    assert rr.checkpoint_problem({"key": former, "frames": {}}, key)
    old = rr.progress_key("test", {}, grid, {}, {"frames": []})
    assert rr.checkpoint_problem({"key": old, "frames": {}}, key)
    text = " ".join(report.real_reloc_settings(settings))
    assert "SIFT" in text and "depth" in text and "steps of" not in text
    with pytest.raises(ValueError, match="gain_offset"):
        rr.record_config(rr.RealRelocConfig(search="sift_depth", gain_offset=True))
    with pytest.raises(ValueError, match="search"):
        rr.record_config(rr.RealRelocConfig(search="typo"))


def test_second_panel_excludes_exact_evenly_spaced_indices_before_sampling() -> None:
    original = rr.validation_indices(71, 40)
    assert original == np.linspace(0, 70, 40).round().astype(int).tolist()
    remaining = rr.validation_indices(71, 40, exclude_evenly_spaced=40)
    assert len(remaining) == 31 and sorted(original + remaining) == list(range(71))
    assert rr.validation_indices(11, 3, exclude_evenly_spaced=3) == [1, 6, 9]
    assert rr.validation_indices(2, 40, exclude_evenly_spaced=40) == []
    with pytest.raises(ValueError):
        rr.validation_indices(71, 40, exclude_evenly_spaced=-1)
