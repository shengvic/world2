"""Acceptance metrics that run without the GPU/simulation stack."""

import numpy as np
import pytest

from world2.common.camera import Camera
from world2.proxy.program import BoxShape, Pose, SceneObject, SceneProgram


def test_recovery_requires_the_correct_class() -> None:
    from world2.eval.proxy_metrics import match_objects

    gt = SceneObject(id=1, name="chair", cls="chair", shape=BoxShape(size=[1, 1, 1]), pose=Pose())
    pred = gt.model_copy(update={"id": 2, "cls": "table"})
    actual = SceneProgram(name="truth", objects=[gt])
    result = match_objects(actual.copy_with(objects=[pred]), actual)
    assert result["recovered_frac"] == 0.0
    assert result["geometry_recovered_frac"] == 1.0


def _cameras() -> list[Camera]:
    return [
        Camera.look_at(str(i), p, [0, 0, 0], 64, 48, 55)
        for i, p in enumerate([[3, 0, 1], [0, 3, 2], [-3, 0, 1], [0, -3, 2]])
    ]


def test_pose_error_removes_a_similarity_transform_and_matches_names() -> None:
    from world2.eval.pose_metrics import pose_error

    truth = _cameras()
    a = 0.4
    rotation = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    scale, translation = 2.5, np.array([1.0, -2.0, 0.5])
    predicted = []
    for c in truth:
        centre = -c.R.T @ c.t
        centre_p = rotation.T @ (centre - translation) / scale
        rp = c.R @ rotation
        predicted.append(Camera(c.name, c.w, c.h, c.fx, c.fy, c.cx, c.cy, rp, -rp @ centre_p))
    result = pose_error(list(reversed(predicted)), truth)
    assert result["translation_m"] < 1e-10
    assert result["rotation_deg"] < 1e-5
    assert result["gate_ok"]
    assert result["scale"] == pytest.approx(scale)
    assert result["n_matched"] == 4


def test_pose_error_detects_orientation_error() -> None:
    from world2.eval.pose_metrics import pose_error

    truth = _cameras()
    a = np.radians(5)
    rot = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    predicted = []
    for c in truth:
        centre = -c.R.T @ c.t
        r = rot @ c.R
        predicted.append(Camera(c.name, c.w, c.h, c.fx, c.fy, c.cx, c.cy, r, -r @ centre))
    result = pose_error(predicted, truth)
    assert result["translation_m"] < 1e-10
    assert result["rotation_deg"] == pytest.approx(5)
    assert not result["gate_ok"]


def test_pose_error_rejects_insufficient_and_duplicate_correspondences() -> None:
    from world2.eval.pose_metrics import pose_error

    cams = _cameras()
    with pytest.raises(ValueError, match="three"):
        pose_error(cams[:2], cams[:2])
    with pytest.raises(ValueError, match="duplicate"):
        pose_error([*cams, cams[0]], cams)


def test_synthetic_acceptance_does_not_pass_missing_camera_evidence() -> None:
    from world2.eval.acceptance import evaluate_synthetic

    obj = SceneObject(id=1, name="chair", cls="chair", shape=BoxShape(size=[1, 1, 1]), pose=Pose())
    program = SceneProgram(name="truth", objects=[obj])
    report = evaluate_synthetic(program, program)
    assert report["status"] == "pending"
    assert report["gates"]["object_recovery"]["status"] == "pass"
    assert report["gates"]["camera_pose"]["status"] == "pending"


def test_synthetic_acceptance_enforces_eighty_percent_recovery() -> None:
    from world2.eval.acceptance import evaluate_synthetic

    objs = [
        SceneObject(id=i, name=f"chair_{i}", cls="chair", shape=BoxShape(size=[1, 1, 1]), pose=Pose(pos=[i * 2, 0, 0]))
        for i in range(5)
    ]
    truth = SceneProgram(name="truth", objects=objs)
    below = evaluate_synthetic(truth.copy_with(objects=objs[:3]), truth, _cameras(), _cameras())
    assert below["status"] == "fail"
    assert below["gates"]["object_recovery"]["value"] == pytest.approx(0.6)
    at_gate = evaluate_synthetic(truth.copy_with(objects=objs[:4]), truth, _cameras(), _cameras())
    assert at_gate["status"] == "pass"
    assert at_gate["gates"]["object_recovery"]["value"] == pytest.approx(0.8)


def test_pose_error_rejects_degenerate_and_nonfinite_cameras() -> None:
    from world2.eval.pose_metrics import pose_error

    cams = _cameras()
    coincident = [Camera(str(i), 64, 48, 50, 50, 32, 24, np.eye(3), np.zeros(3)) for i in range(3)]
    with pytest.raises(ValueError, match="non-collinear"):
        pose_error(coincident, coincident)
    bad = Camera(cams[0].name, 64, 48, 50, 50, 32, 24, np.eye(3), [float("nan"), 0, 0])
    with pytest.raises(ValueError, match="finite"):
        pose_error([bad, *cams[1:]], cams)
