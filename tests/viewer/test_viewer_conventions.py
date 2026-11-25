"""The golden conventions fixture: Python writes it, the browser viewer's tests read it (S5-R5, S5-A4)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from world2.common.camera import Camera
from world2.common.se3 import pose_to_matrix, transform_points
from world2.proxy.program import box_corners
from world2.viewer.conventions import make_conventions_fixture

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "viewer_conventions.json"


def _committed() -> dict[str, Any]:
    doc: dict[str, Any] = json.loads(FIXTURE.read_text(encoding="utf-8"))
    return doc


def _mismatch(a: object, b: object, tol: float = 1e-9, path: str = "$") -> str | None:
    """The path of the first place ``a`` and ``b`` differ (floats within ``tol``), or None when they agree."""
    if isinstance(a, dict) and isinstance(b, dict):
        if a.keys() != b.keys():
            return f"{path}: keys {sorted(a)} != {sorted(b)}"
        return next((m for k in a if (m := _mismatch(a[k], b[k], tol, f"{path}.{k}")) is not None), None)
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return f"{path}: length {len(a)} != {len(b)}"
        return next(
            (m for i, (x, y) in enumerate(zip(a, b, strict=True)) if (m := _mismatch(x, y, tol, f"{path}[{i}]"))),
            None,
        )
    if isinstance(a, float) or isinstance(b, float):
        ok = abs(float(a) - float(b)) <= tol  # type: ignore[arg-type]
    else:
        ok = a == b
    return None if ok else f"{path}: {a!r} != {b!r}"


def test_fixture_matches_generator() -> None:
    m = _mismatch(_committed(), json.loads(json.dumps(make_conventions_fixture())))
    assert m is None, m


def test_fixture_is_asymmetric() -> None:
    fx = _committed()
    assert len(fx["cameras"]) == 2
    for c in fx["cameras"]:
        assert c["w"] != c["h"] and c["fx"] != c["fy"]
        assert c["cx"] != c["w"] / 2 and c["cy"] != c["h"] / 2
    # a look-at camera has a horizontal right axis (R[0, 2] == 0); one camera is rolled about its optical axis
    assert any(abs(c["R"][0][2]) > 1e-3 for c in fx["cameras"])
    pts = np.asarray(fx["points_world"])
    assert pts.shape[0] >= 8 and np.all(pts != 0.0)
    assert len({tuple(p) for p in pts.tolist()}) == len(pts)
    assert len(set(np.round(pts[:, 0], 6))) == len(pts)  # a mirrored x cannot hide behind a symmetric set
    # one object is tilted (not a pure yaw): its quaternion has a nonzero x or y part
    assert any(abs(o["quat"][1]) > 1e-3 or abs(o["quat"][2]) > 1e-3 for o in fx["objects"])


def test_fixture_pixels_follow_camera_project() -> None:
    fx = _committed()
    pts = np.asarray(fx["points_world"])
    flipped = pts * np.array([-1.0, 1.0, 1.0])
    max_shift = 0.0
    for c in fx["cameras"]:
        cam = Camera.from_dict(c)
        rec = fx["pixels"][c["name"]]
        uv, z = cam.project(pts)
        assert np.allclose(rec["uv"], uv, atol=1e-9) and np.allclose(rec["depth"], z, atol=1e-9)
        uv_m, _ = cam.project(flipped)
        max_shift = max(max_shift, float(np.abs(uv_m - uv).max()))
    assert max_shift > 5.0  # the scene is asymmetric: a mirrored x moves a pixel by more than 5 px


def test_fixture_corner_order_is_box_corners() -> None:
    fx = _committed()
    assert fx["frame"]["quaternion"] == "wxyz"
    for o in fx["objects"]:
        want = box_corners(np.asarray(o["size"]), np.asarray(o["pos"]), np.asarray(o["quat"]))
        assert np.allclose(o["corners_world"], want, atol=1e-9)
    for p in fx["points_local"]:
        o = next(o for o in fx["objects"] if o["id"] == p["object_id"])
        assert len(p["local"]) == len(p["world"]) >= 2
        assert o["corners_world"] and p["local"][0] != p["world"][0]
        # world = the object's pose applied to the local point (recomputed here, S5 final review A-M7)
        pose = pose_to_matrix(np.asarray(o["pos"]), np.asarray(o["quat"]))
        assert np.allclose(transform_points(pose, np.asarray(p["local"])), p["world"], atol=1e-9)
