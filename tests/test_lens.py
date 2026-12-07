"""S4 lens handling (S4 §6.3; S4-A2, S4-A3, S4-A5, S4-A6): measure the distortion, then undistort or reject.

The lens maths uses ``pycolmap.Camera``, which cannot share a process with torch on macOS. Tests of the real
maths therefore run in one torch-free child process per group (``child_process.run_in_child``); the straight
SimRoom renders are made here and handed over as files under ``tmp_path``. Stage-level tests replace the
pycolmap seam ``world2.capture.lens._model_maps`` with an OpenCV stand-in for the ``OPENCV`` model (checked
against pycolmap in the child), so this process never imports pycolmap. COLMAP itself is a fake.
"""

from __future__ import annotations

import json
import math
import re
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from child_process import run_in_child

from world2.capture import lens
from world2.capture.settings import CaptureRejected, CaptureSettings, capture_settings

# Fixture values (chosen by the plan, not the spec).
W, H = 192, 144  # straight-render size
FOV_X_DEG = 70.0
BEND = (-0.08, 0.01, 0.0005, -0.0005)  # OPENCV k1, k2, p1, p2: the S4-A2 test lens
PINCUSHION = (0.5, 0.0, 0.0, 0.0)  # a strong pincushion: loses more than a third of the frame (see the report)
# A strong barrel: the crop keeps the whole output frame but samples only ~62 % of the source frame. Monotone over
# the frame (d r_d / d r = 1 + 3 k1 r^2 + 5 k2 r^4 >= 0.25), so the lens maths never folds over.
STRONG_BARREL = (-0.5, 0.15, 0.0, 0.0)
SUBSAMPLES = 4  # brute-force source-share check: 4 x 4 samples per source pixel
VIEW_IDS = (0, 3, 6, 9)  # four ring views of the SimRoom
PSNR_MIN_DB = 35.0
MARGIN_PX = 2
PHOTO_W, PHOTO_H = 96, 72  # stage-test frames
PINHOLE_KEYS = {"name", "w", "h", "fx", "fy", "cx", "cy", "R", "t"}


def _opencv_params(w: int, h: int, terms: tuple[float, float, float, float]) -> list[float]:
    f = (w / 2) / math.tan(math.radians(FOV_X_DEG / 2))
    return [f, f, w / 2, h / 2, *terms]


# ------------------------------------------------------------------------------------- OpenCV stand-in
def _opencv_maps(
    camera_model: str, params: list[float], width: int, height: int
) -> tuple[Callable[[np.ndarray], np.ndarray], Callable[[np.ndarray], np.ndarray], tuple[float, float, float, float]]:
    """``lens._model_maps`` for the ``OPENCV`` and ``PINHOLE`` models, with OpenCV instead of pycolmap."""
    assert camera_model in ("OPENCV", "PINHOLE"), camera_model
    fx, fy, cx, cy = (float(v) for v in params[:4])
    k1, k2, p1, p2 = (float(v) for v in params[4:8]) if camera_model == "OPENCV" else (0.0, 0.0, 0.0, 0.0)
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], np.float64)
    dist = np.array([k1, k2, p1, p2], np.float64)
    crit = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 100, 1e-12)

    def to_norm(p: np.ndarray) -> np.ndarray:
        pts = np.asarray(p, np.float64).reshape(-1, 1, 2)
        return np.asarray(cv2.undistortPoints(pts, K, dist, criteria=crit), np.float64).reshape(-1, 2)

    def to_pix(n: np.ndarray) -> np.ndarray:
        x, y = np.asarray(n, np.float64).T
        r2 = x * x + y * y
        radial = 1 + k1 * r2 + k2 * r2 * r2
        xd = x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
        yd = y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
        return np.column_stack([fx * xd + cx, fy * yd + cy])

    return to_norm, to_pix, (fx, fy, cx, cy)


@pytest.fixture
def stand_in(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(lens, "_model_maps", _opencv_maps)


# ------------------------------------------------------------------------------------- the real maths (child)
_MATHS_CHILD = """
def main(p):
    from pathlib import Path

    import cv2
    import numpy as np
    import pycolmap

    from world2.capture import lens

    d = Path(p["dir"])
    w, h = p["w"], p["h"]
    params = p["params"]
    cam = pycolmap.Camera(model="OPENCV", width=w, height=h, params=params)
    fx, fy, cx, cy = cam.focal_length_x, cam.focal_length_y, cam.principal_point_x, cam.principal_point_y

    # Bend: each distorted pixel p looks up the straight render at q = K_pinhole . cam_from_img(p).
    # COLMAP puts a pixel centre at index + 0.5; cv2.remap at the index.
    uu, vv = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    pts = np.column_stack([uu.ravel() + 0.5, vv.ravel() + 0.5])
    n = np.asarray(cam.cam_from_img(pts), np.float64)
    qx = fx * n[:, 0] + cx - 0.5
    qy = fy * n[:, 1] + cy - 0.5
    brute = float(np.max(np.hypot(uu.ravel() - qx, vv.ravel() - qy)))
    map_x = qx.reshape(h, w).astype(np.float32)
    map_y = qy.reshape(h, w).astype(np.float32)

    plan = lens.undistort_plan("OPENCV", params, w, h)
    for i, f in enumerate(p["straight"]):
        bent = cv2.remap(np.load(f), map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        np.save(d / f"bent_{i}.npy", bent)
        np.save(d / f"undistorted_{i}.npy", lens.undistort_image(bent, plan))

    # The stand-in check: pycolmap's two maps on a spread of points, through the seam.
    to_norm, to_pix, k = lens._model_maps("OPENCV", params, w, h)
    probe = np.array(p["probe"], np.float64)
    norm = to_norm(probe)

    def rect(pl):
        return {"x0": pl.x0, "y0": pl.y0, "width": pl.width, "height": pl.height, "fx": pl.fx, "fy": pl.fy,
                "cx": pl.cx, "cy": pl.cy, "valid_area_frac": pl.valid_area_frac,
                "source_used_frac": pl.source_used_frac}

    # Independent source share: sample every source pixel on an s x s sub-grid (COLMAP coordinates), send each
    # sample through pycolmap to the pinhole camera, and count those landing inside the output rectangle.
    s = p["subsamples"]
    off = (np.arange(s) + 0.5) / s
    su, sv = np.meshgrid(np.arange(w * s) // s + np.tile(off, w), np.arange(h * s) // s + np.tile(off, h))
    sub = np.column_stack([su.ravel(), sv.ravel()])

    def used_brute(prm, pl):
        c = pycolmap.Camera(model="OPENCV", width=w, height=h, params=prm)
        m = np.asarray(c.cam_from_img(sub), np.float64)
        bx = c.focal_length_x * m[:, 0] + c.principal_point_x
        by = c.focal_length_y * m[:, 1] + c.principal_point_y
        x0, y0 = pl.x0, pl.y0  # the rectangle in COLMAP coordinates: pixel edges x0 .. x0 + width
        inside = (bx >= x0) & (bx <= x0 + pl.width) & (by >= y0) & (by <= y0 + pl.height)
        return float(np.mean(inside & np.isfinite(bx) & np.isfinite(by)))

    pin = lens.undistort_plan("OPENCV", p["pincushion"], w, h)
    strong = lens.undistort_plan("OPENCV", p["strong"], w, h)
    record = lens.measure_lens("OPENCV", p["pincushion"], w, h, "auto")
    applied = lens.apply_undistortion(
        Path(p["apply_frames"]), [Path(c) for c in p["apply_cameras"]], pin, record
    )
    try:
        lens.max_distortion_px("FISHY", [1.0], w, h)
        unknown = None
    except ValueError as e:
        unknown = str(e)
    return {
        "max_test": lens.max_distortion_px("OPENCV", params, w, h),
        "brute": brute,
        "max_pinhole": lens.max_distortion_px("PINHOLE", params[:4], w, h),
        "max_zero": lens.max_distortion_px("OPENCV", params[:4] + [0.0, 0.0, 0.0, 0.0], w, h),
        "plan": rect(plan),
        "pincushion_plan": rect(pin),
        "strong_plan": rect(strong),
        "brute_used": {
            "plan": used_brute(params, plan),
            "pincushion_plan": used_brute(p["pincushion"], pin),
            "strong_plan": used_brute(p["strong"], strong),
        },
        "applied": applied,
        "probe_norm": norm.tolist(),
        "probe_back": to_pix(norm).tolist(),
        "k": list(k),
        "unknown_model": unknown,
    }
"""


@pytest.fixture(scope="module")
def maths(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """One child process: bends four straight SimRoom renders, undistorts them, measures, applies a crop."""
    from world2.capture.synthetic import SimRoomSpec, make_simroom, render_views
    from world2.common.camera import save_cameras
    from world2.render.backend import CpuSplatRenderer

    d = tmp_path_factory.mktemp("lens_maths")
    room = make_simroom(SimRoomSpec(image_w=W, image_h=H, fov_x_deg=FOV_X_DEG))
    cams = [room.cameras[i] for i in VIEW_IDS]
    rgbs, _, _ = render_views(room.gaussians, cams, CpuSplatRenderer(), background=np.array([0.9, 0.9, 0.9]))
    straight = []
    for i, rgb in enumerate(rgbs):
        np.save(d / f"straight_{i}.npy", np.ascontiguousarray(rgb, np.float32))
        straight.append(str(d / f"straight_{i}.npy"))
    c0 = cams[0]
    params = [c0.fx, c0.fy, c0.cx, c0.cy, *BEND]
    pincushion = [c0.fx, c0.fy, c0.cx, c0.cy, *PINCUSHION]
    strong = [c0.fx, c0.fy, c0.cx, c0.cy, *STRONG_BARREL]
    # A captured frames folder (JPEG, the stage's format) and two cameras.json files for apply_undistortion.
    frames = d / "capture" / "frames"
    (frames / "images").mkdir(parents=True)
    for i, rgb in enumerate(rgbs):
        cv2.imwrite(str(frames / "images" / f"{i:05d}.jpg"), (np.clip(rgb, 0, 1) * 255).astype(np.uint8))
    shared = [type(c)(f"{i:05d}", W, H, c0.fx, c0.fy, c0.cx, c0.cy, c.R, c.t) for i, c in enumerate(cams)]
    cam_files = [d / "capture" / "cameras.json", d / "capture" / "colmap" / "cameras.json"]
    for f in cam_files:
        f.parent.mkdir(parents=True, exist_ok=True)
        save_cameras(f, shared)
    rng = np.random.default_rng(0)
    probe = np.column_stack([rng.uniform(0, W, 50), rng.uniform(0, H, 50)])
    probe = np.vstack([probe, [[0.5, 0.5], [W - 0.5, H - 0.5], [0.5, H - 0.5], [W - 0.5, 0.5]]])
    payload = {
        "dir": str(d),
        "w": W,
        "h": H,
        "params": params,
        "pincushion": pincushion,
        "strong": strong,
        "subsamples": SUBSAMPLES,
        "straight": straight,
        "probe": probe.tolist(),
        "apply_frames": str(frames),
        "apply_cameras": [str(f) for f in cam_files],
    }
    out = run_in_child(_MATHS_CHILD, payload)
    out.update({"dir": d, "params": params, "pincushion": pincushion, "strong": strong, "cams": shared})
    out["probe"] = probe
    out["straight"] = [np.load(f) for f in straight]
    out["undistorted"] = [np.load(d / f"undistorted_{i}.npy") for i in range(len(straight))]
    return out


def _psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return 10 * math.log10(1.0 / mse) if mse > 0 else math.inf


@pytest.mark.slow
def test_undistort_restores_straight_render(maths: dict[str, Any]) -> None:
    """S4-A2: inside the valid rectangle (minus a 2 px margin) the undistorted frame matches the straight render."""
    r = maths["plan"]
    x0, y0, w, h = r["x0"], r["y0"], r["width"], r["height"]
    assert w >= 1 and h >= 1
    m = MARGIN_PX
    values = []
    for straight, undist in zip(maths["straight"], maths["undistorted"], strict=True):
        assert undist.shape[:2] == (h, w)
        ref = straight[y0 : y0 + h, x0 : x0 + w]  # ruling 20: the straight render cropped to the rectangle
        values.append(_psnr(undist[m : h - m, m : w - m], ref[m : h - m, m : w - m]))
    print(f"S4-A2 PSNR per view (dB): {[round(v, 2) for v in values]}; rectangle {r}")
    assert min(values) >= PSNR_MIN_DB, values


@pytest.mark.slow
def test_written_cameras_are_pinhole_only(maths: dict[str, Any]) -> None:
    """S4-A2: after apply_undistortion every camera has only pinhole fields, sized like the frames on disk."""
    d: Path = maths["dir"]
    frames = d / "capture" / "frames"
    rec = maths["applied"]
    pin = maths["pincushion_plan"]
    assert rec["undistorted"] is True and rec["size_after"] == [pin["width"], pin["height"]]
    assert rec["size_before"] == [W, H] and pin["width"] < W and pin["height"] < H  # a real crop
    assert rec["valid_area_frac"] == pytest.approx(pin["width"] * pin["height"] / (W * H))
    names = sorted(p.name for p in (frames / "images").iterdir())
    assert names == sorted(p.name for p in (frames / "distorted").iterdir()) == [f"{i:05d}.jpg" for i in range(4)]
    for name in names:
        assert cv2.imread(str(frames / "distorted" / name)).shape[:2] == (H, W)
        assert cv2.imread(str(frames / "images" / name)).shape[:2] == (pin["height"], pin["width"])
    for f in (d / "capture" / "cameras.json", d / "capture" / "colmap" / "cameras.json"):
        written = json.loads(f.read_text())
        assert len(written) == 4
        for cam, before in zip(written, maths["cams"], strict=True):
            assert set(cam) == PINHOLE_KEYS
            assert (cam["w"], cam["h"]) == (pin["width"], pin["height"])
            assert (cam["fx"], cam["fy"]) == (before.fx, before.fy)  # the focal length is kept
            assert cam["cx"] == pytest.approx(before.cx - pin["x0"]) and cam["cy"] == pytest.approx(
                before.cy - pin["y0"]
            )
            assert np.array_equal(cam["R"], before.R) and np.array_equal(cam["t"], before.t)


@pytest.mark.slow
def test_max_distortion_px(maths: dict[str, Any]) -> None:
    assert maths["max_pinhole"] == 0.0 and maths["max_zero"] == 0.0
    assert maths["max_test"] > 0.5
    assert abs(maths["max_test"] - maths["brute"]) <= 0.5, (maths["max_test"], maths["brute"])
    assert "FISHY" in maths["unknown_model"]
    print(f"max_distortion_px {maths['max_test']:.3f}, brute-force full-image maximum {maths['brute']:.3f}")


@pytest.mark.slow
def test_opencv_stand_in_matches_pycolmap(maths: dict[str, Any]) -> None:
    """The stage tests' stand-in for the pycolmap seam agrees with pycolmap on the test lens."""
    to_norm, to_pix, k = _opencv_maps("OPENCV", maths["params"], W, H)
    assert np.allclose(k, maths["k"])
    assert np.allclose(to_norm(maths["probe"]), maths["probe_norm"], atol=1e-6)
    assert np.allclose(to_pix(np.array(maths["probe_norm"])), maths["probe_back"], atol=1e-6)
    lens_plan = lens.undistort_plan  # same rectangle through the stand-in
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(lens, "_model_maps", _opencv_maps)
        for params, key in (
            (maths["params"], "plan"),
            (maths["pincushion"], "pincushion_plan"),
            (maths["strong"], "strong_plan"),
        ):
            plan = lens_plan("OPENCV", params, W, H)
            got = {k: getattr(plan, k) for k in maths[key]}
            assert got == pytest.approx(maths[key]), key


@pytest.mark.slow
def test_source_used_frac_matches_brute_force(maths: dict[str, Any]) -> None:
    """I1: the source share agrees with an independent count over sub-sampled source pixels, through pycolmap."""
    for key in ("plan", "pincushion_plan", "strong_plan"):
        got, want = maths[key]["source_used_frac"], maths["brute_used"][key]
        print(
            f"{key}: source_used_frac {got:.4f}, brute-force {want:.4f}, valid_area_frac "
            f"{maths[key]['valid_area_frac']:.4f}"
        )
        assert got == pytest.approx(want, abs=0.005), key
    strong, mild = maths["strong_plan"], maths["plan"]
    assert strong["valid_area_frac"] == 1.0 and strong["source_used_frac"] < 2 / 3  # flagged by the source share
    assert mild["valid_area_frac"] == 1.0 and mild["source_used_frac"] > 2 / 3  # the S4-A2 lens is not


def test_pinhole_plan_uses_whole_source(stand_in: None) -> None:
    """A pinhole or near-pinhole lens samples the whole source frame."""
    pin = lens.undistort_plan("PINHOLE", _opencv_params(W, H, (0.0, 0.0, 0.0, 0.0))[:4], W, H)
    assert pin.valid_area_frac == 1.0 and pin.source_used_frac == pytest.approx(1.0, abs=1e-9)
    # A near-pinhole barrel (a near-zero pincushion would lose a border pixel to ruling 14's ceil instead).
    near = lens.undistort_plan("OPENCV", _opencv_params(W, H, (-1e-6, 0.0, 0.0, 0.0)), W, H)
    assert near.valid_area_frac == 1.0 and near.source_used_frac == pytest.approx(1.0, abs=1e-4)


def test_has_distortion() -> None:
    assert not lens.has_distortion("PINHOLE", [1.0, 1.0, 0.5, 0.5])
    assert not lens.has_distortion("SIMPLE_PINHOLE", [1.0, 0.5, 0.5])
    assert not lens.has_distortion("SIMPLE_RADIAL", [1.0, 0.5, 0.5, 0.0])
    assert lens.has_distortion("SIMPLE_RADIAL", [1.0, 0.5, 0.5, 0.01])
    assert not lens.has_distortion("OPENCV", [1.0, 1.0, 0.5, 0.5, 0, 0, 0, 0])
    assert lens.has_distortion("OPENCV", [1.0, 1.0, 0.5, 0.5, 0, 0, 0, 1e-4])
    assert lens.has_distortion("OPENCV_FISHEYE", [1.0, 1.0, 0.5, 0.5, 0, 0, 0, 0])  # not a pinhole projection
    with pytest.raises(ValueError, match="NOPE"):
        lens.has_distortion("NOPE", [1.0])


# ------------------------------------------------------------------------------------- the decision rule
def _record(figure: float, undistort: str, distorted: bool = True, focal_aspect: float | None = 1.0) -> dict[str, Any]:
    params = [100.0, 100.0, 48.0, 36.0, 0.01 if distorted else 0.0, 0.0, 0.0, 0.0]
    return {
        "camera_model": "OPENCV",
        "params": params,
        "focal_aspect": focal_aspect,
        "undistort": undistort,
        "max_distortion_px": figure,
        "size_before": [96, 72],
        "undistorted": False,
        "size_after": None,
        "valid_area_frac": None,
        "source_used_frac": None,
        "crop_unsuitable": None,
    }


def test_decide_rule(stand_in: None) -> None:
    assert lens.decide(_record(0.4, "auto")) == "pass_through"
    assert lens.decide(_record(0.5, "auto")) == "pass_through"
    assert lens.decide(_record(0.51, "auto")) == "undistort"
    assert lens.decide(_record(0.2, "true")) == "undistort"
    assert lens.decide(_record(1.0, "false")) == "pass_through"
    assert lens.decide(_record(1.01, "false")) == "reject"
    # `true` with a zero-distortion model is a no-op: frames untouched, the figure recorded.
    rec = lens.measure_lens("OPENCV", [100.0, 100.0, 48.0, 36.0, 0.0, 0.0, 0.0, 0.0], 96, 72, "true")
    assert lens.decide(rec) == "pass_through"
    assert rec["undistorted"] is False and rec["max_distortion_px"] == 0.0
    assert rec == _record(0.0, "true", distorted=False)
    msg = lens.rejection_message(_record(3.04, "false"))
    assert "lens distortion of 3.0 px would be ignored" in msg and "undistort: auto" in msg


def test_focal_aspect() -> None:
    """Ruling 40: fy ÷ fx for the models with two focal lengths, null for the single-focal ones."""
    rehearsal = [431.8995, 1902.9411, 640.0, 362.5, -0.098025, 0.0098042, -1.4276e-05, -0.00075907]
    phone = [1173.7113, 1165.5075, 360.0, 640.0, 0.0822, -0.1553, 0.0, 0.0]
    assert lens.focal_aspect("OPENCV", rehearsal) == pytest.approx(4.4060, abs=1e-3)
    assert lens.focal_aspect("OPENCV", phone) == pytest.approx(0.9930, abs=1e-3)
    assert lens.focal_aspect("PINHOLE", [100.0, 100.0, 48.0, 36.0]) == 1.0
    assert lens.focal_aspect("SIMPLE_RADIAL", [100.0, 48.0, 36.0, 0.01]) is None
    assert lens.focal_aspect("RADIAL", [100.0, 48.0, 36.0, 0.01, 0.001]) is None
    with pytest.raises(ValueError, match="NOPE"):
        lens.focal_aspect("NOPE", [1.0])
    with pytest.raises(ValueError, match=r"fx 0\.0 and fy 100\.0"):
        lens.focal_aspect("OPENCV", [0.0, 100.0, 48.0, 36.0, 0.0, 0.0, 0.0, 0.0])
    with pytest.raises(ValueError, match=r"fx 100\.0 and fy nan"):
        lens.focal_aspect("OPENCV", [100.0, float("nan"), 48.0, 36.0, 0.0, 0.0, 0.0, 0.0])
    # The record carries it right after the parameters; null for a single-focal model.
    rec = lens.measure_lens("SIMPLE_RADIAL", [100.0, 48.0, 36.0, 0.0], 96, 72, "auto")
    assert list(rec)[:3] == ["camera_model", "params", "focal_aspect"] and rec["focal_aspect"] is None


def test_decide_rejects_unequal_focal() -> None:
    """Ruling 40: a fit far from square pixels is refused first, in every `undistort` mode; near it, nothing changes."""
    unchanged = {
        ("auto", 0.0): "pass_through",
        ("auto", 5.0): "undistort",
        ("true", 0.0): "undistort",
        ("true", 5.0): "undistort",
        ("false", 0.0): "pass_through",
        ("false", 5.0): "reject",
    }
    for (mode, figure), before in unchanged.items():
        for aspect in (4.406, 1.11, 0.89):
            assert lens.decide(_record(figure, mode, focal_aspect=aspect)) == "reject", (mode, figure, aspect)
        for aspect in (1.09, 0.91, 0.993, None):
            assert lens.decide(_record(figure, mode, focal_aspect=aspect)) == before, (mode, figure, aspect)


def test_unequal_focal_message() -> None:
    """Ruling 40: one line naming fy/fx, the model, the accepted band and the way out; it wins over the figure."""
    msg = lens.rejection_message(_record(5.0, "false", focal_aspect=4.406))  # both faults hold
    parts = ("unequal focal lengths", "fy/fx = 4.41", "OPENCV", "0.90 to 1.10", "capture.source.camera_model: RADIAL")
    for part in parts:
        assert part in msg, part
    assert "would be ignored" not in msg
    assert msg == (
        "the fitted lens has unequal focal lengths (fy/fx = 4.41; OPENCV fits the two separately, and a fit within "
        "0.90 to 1.10 is accepted): on square pixels this fit is not physical. The usual cause is a level walk that "
        "only turns, which leaves one focal length free; set capture.source.camera_model: RADIAL (one focal length), "
        "or record loops at more than one camera height"
    )
    figure_only = lens.rejection_message(_record(5.0, "false", focal_aspect=1.0))
    assert "lens distortion of 5.0 px would be ignored" in figure_only


# ------------------------------------------------------------------------------------- stage runs
@pytest.fixture(scope="module")
def photos(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Eight smooth, textured photos at the stage-test size."""
    folder = tmp_path_factory.mktemp("lens_photos") / "photos"
    folder.mkdir()
    rng = np.random.default_rng(5)
    for i in range(8):
        small = rng.integers(0, 255, (PHOTO_H // 8, PHOTO_W // 8, 3), dtype=np.uint8)
        cv2.imwrite(str(folder / f"p{i:03d}.jpg"), cv2.resize(small, (PHOTO_W, PHOTO_H), cv2.INTER_CUBIC))
    return folder


def _fake_colmap(
    monkeypatch: pytest.MonkeyPatch,
    camera_model: str,
    terms: tuple[float, float, float, float] | None,
    calls: list[dict[str, Any]] | None = None,
    fy_scale: float = 1.0,
) -> None:
    """Replace ``run_colmap`` with a fake that registers every frame with one camera of the named model.

    ``fy_scale`` multiplies fy (fy = fy_scale × fx). ``SIMPLE_RADIAL`` gets one focal length and a zero term (the
    stand-in maps cover ``OPENCV`` and ``PINHOLE`` only), so ``terms`` must be None for it.
    """
    from world2.capture import colmap
    from world2.capture.sparse_model import SparseModel
    from world2.common.camera import Camera

    def fake(
        images_dir: Path,
        out_dir: Path,
        matcher: str = "exhaustive",
        single_camera: bool = True,
        max_num_features: int = 8192,
        camera_model_arg: str = "SIMPLE_RADIAL",
        **kw: Any,
    ) -> SparseModel:
        if calls is not None:
            calls.append({"matcher": matcher, "camera_model": kw.get("camera_model", camera_model_arg)})
        files = sorted(Path(images_dir).glob("*.jpg"))
        h, w = cv2.imread(str(files[0])).shape[:2]
        k = _opencv_params(w, h, terms or (0.0, 0.0, 0.0, 0.0))
        k[1] *= fy_scale
        params = k
        if camera_model == "PINHOLE":
            params = k[:4]
        elif camera_model == "SIMPLE_RADIAL":
            assert terms is None and fy_scale == 1.0, "the fake's SIMPLE_RADIAL camera has no terms and one focal"
            params = [k[0], k[2], k[3], 0.0]
        cams = [Camera(p.stem, w, h, *k[:4], np.eye(3), np.zeros(3)) for p in files]
        sm = SparseModel(
            cams,
            np.zeros((0, 3)),
            np.zeros((0, 3), np.float32),
            len(cams),
            len(cams),
            camera_model=camera_model,
            camera_params=params,
            model_sizes=[len(cams)],
            mean_reproj_error=0.3,
        )
        sm.save(out_dir)
        return sm

    monkeypatch.setattr(colmap, "run_colmap", fake)


def _run_stage(ws_root: Path, scene: str, cfg: dict[str, Any]) -> dict[str, Any]:
    from world2.common.budget import TimeBudget
    from world2.common.paths import Workspace
    from world2.stages import run

    return run("capture", scene, cfg, Workspace(ws_root), TimeBudget())


def _manifest(ws_root: Path, scene: str) -> dict[str, Any]:
    return json.loads((ws_root / "artifacts" / "capture" / scene / "manifest.json").read_text())


def _photos_cfg(photos: Path, **source: Any) -> dict[str, Any]:
    return {"source": {"kind": "photos", "path": str(photos), **source}, "preflight": "report"}


FAILURE_FIELDS = {
    "camera_model",
    "params",
    "focal_aspect",
    "undistort",
    "max_distortion_px",
    "size_before",
    "undistorted",
    "size_after",
    "valid_area_frac",
    "source_used_frac",
    "crop_unsuitable",
}


def test_undistort_false_above_limit_fails_with_figure(
    photos: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stand_in: None
) -> None:
    """S4-A3: `undistort: false` with a lens above 1.0 px stops the stage and names the figure."""
    _fake_colmap(monkeypatch, "OPENCV", BEND)
    with pytest.raises(CaptureRejected) as err:
        _run_stage(tmp_path, "s", _photos_cfg(photos, camera_model="OPENCV", undistort=False))
    match = re.search(r"lens distortion of (\d+\.\d) px would be ignored", str(err.value))
    assert match is not None, str(err.value)
    m = _manifest(tmp_path, "s")
    assert m["status"] == "failed"
    rec = m["diagnostics"]["lens"]
    assert set(rec) == FAILURE_FIELDS
    assert float(match.group(1)) == round(rec["max_distortion_px"], 1) and rec["max_distortion_px"] > 1.0
    assert rec["undistorted"] is False and rec["size_after"] is None
    assert rec["valid_area_frac"] is None and rec["source_used_frac"] is None and rec["crop_unsuitable"] is None
    assert rec["camera_model"] == "OPENCV" and rec["undistort"] == "false" and rec["size_before"] == [PHOTO_W, PHOTO_H]
    assert "registration" in m["diagnostics"] and m["diagnostics"]["registration"]["passed"] is True
    assert not (tmp_path / "artifacts" / "capture" / "s" / "frames" / "distorted").exists()


def test_lens_rejection_registry_record(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stand_in: None) -> None:
    """Ruling 7: a lens rejection with a capture ID writes a failed record with counts and the lens fields."""
    from world2.capture import sli_sources as sli

    root = tmp_path / "6.SLI"
    clip = root / "sources/sli-data/DCIM/Camera01/clip.mp4"
    clip.parent.mkdir(parents=True)
    vw = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (PHOTO_W, PHOTO_H))
    rng = np.random.default_rng(1)
    for _ in range(10):
        vw.write(rng.integers(0, 255, (PHOTO_H, PHOTO_W, 3), dtype=np.uint8))
    vw.release()
    sli.scan(root)
    monkeypatch.setenv("SLI_DATA_ROOT", str(root))
    _fake_colmap(monkeypatch, "OPENCV", BEND)
    src = {"kind": "video", "capture": "clip", "min_sharpness": 0, "camera_model": "OPENCV", "undistort": False}
    with pytest.raises(CaptureRejected, match="lens distortion"):
        _run_stage(tmp_path / "ws", "s", {"source": src, "preflight": "report"})
    (rec,) = sli.read_ingests(root, "world2")
    p = rec["params"]
    assert rec["status"] == "failed" and p["undistorted"] is False and p["max_distortion_px"] > 1.0
    assert p["registered_frac"] == 1.0 and p["n_models"] == 1


def test_unequal_focal_fit_stops_the_stage(
    photos: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stand_in: None
) -> None:
    """Ruling 40: the rehearsal's fit (fy 4.41 × fx) stops the stage under `undistort: auto`, nothing resampled."""
    _fake_colmap(monkeypatch, "OPENCV", BEND, fy_scale=4.406)
    with pytest.raises(CaptureRejected, match="unequal focal lengths"):
        _run_stage(tmp_path, "s", _photos_cfg(photos, camera_model="OPENCV", undistort="auto"))
    m = _manifest(tmp_path, "s")
    rec = m["diagnostics"]["lens"]
    assert m["status"] == "failed" and set(rec) == FAILURE_FIELDS
    assert rec["focal_aspect"] == pytest.approx(4.406, abs=1e-3)
    assert rec["undistorted"] is False
    assert not (tmp_path / "artifacts" / "capture" / "s" / "frames" / "distorted").exists()


def test_sound_fit_records_focal_aspect(
    photos: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stand_in: None
) -> None:
    """Ruling 40: a fit near square pixels (the owner's phone clips, 0.993) passes and records fy/fx; a model with one
    focal length records null and puts no `focal_aspect` in the metrics."""
    _fake_colmap(monkeypatch, "OPENCV", BEND, fy_scale=0.993)
    metrics = _run_stage(tmp_path / "opencv", "s", _photos_cfg(photos, camera_model="OPENCV", undistort="auto"))
    m = _manifest(tmp_path / "opencv", "s")
    assert m["status"] == "done"
    assert metrics["focal_aspect"] == pytest.approx(0.993, abs=1e-3)
    assert m["diagnostics"]["lens"]["focal_aspect"] == metrics["focal_aspect"]
    _fake_colmap(monkeypatch, "SIMPLE_RADIAL", None)
    metrics = _run_stage(tmp_path / "radial", "s", _photos_cfg(photos, camera_model="SIMPLE_RADIAL"))
    rec = _manifest(tmp_path / "radial", "s")["diagnostics"]["lens"]
    assert rec["camera_model"] == "SIMPLE_RADIAL" and metrics["camera_model"] == "SIMPLE_RADIAL"
    assert "focal_aspect" not in metrics and rec["focal_aspect"] is None


def test_unequal_focal_registry_record(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stand_in: None) -> None:
    """Ruling 40: a refused fit with a capture ID writes a failed record whose params carry `focal_aspect`."""
    from world2.capture import sli_sources as sli

    root = tmp_path / "6.SLI"
    clip = root / "sources/sli-data/DCIM/Camera01/clip.mp4"
    clip.parent.mkdir(parents=True)
    vw = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (PHOTO_W, PHOTO_H))
    rng = np.random.default_rng(1)
    for _ in range(10):
        vw.write(rng.integers(0, 255, (PHOTO_H, PHOTO_W, 3), dtype=np.uint8))
    vw.release()
    sli.scan(root)
    monkeypatch.setenv("SLI_DATA_ROOT", str(root))
    _fake_colmap(monkeypatch, "OPENCV", BEND, fy_scale=4.406)
    src = {"kind": "video", "capture": "clip", "min_sharpness": 0, "camera_model": "OPENCV", "undistort": "auto"}
    with pytest.raises(CaptureRejected, match="unequal focal lengths"):
        _run_stage(tmp_path / "ws", "s", {"source": src, "preflight": "report"})
    (rec,) = sli.read_ingests(root, "world2")
    p = rec["params"]
    assert rec["status"] == "failed" and p["undistorted"] is False
    assert p["focal_aspect"] == pytest.approx(4.406, abs=1e-3)


def test_auto_undistorts_and_records(
    photos: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stand_in: None
) -> None:
    _fake_colmap(monkeypatch, "OPENCV", BEND)
    metrics = _run_stage(tmp_path, "s", _photos_cfg(photos, camera_model="OPENCV"))
    out = tmp_path / "artifacts" / "capture" / "s"
    m = _manifest(tmp_path, "s")
    rec = m["diagnostics"]["lens"]
    assert m["status"] == "done" and rec["undistorted"] is True and rec["undistort"] == "auto"
    assert metrics["undistorted"] is True and metrics["camera_model"] == "OPENCV"
    assert metrics["max_distortion_px"] == rec["max_distortion_px"] > 0.5
    assert metrics["valid_area_frac"] == rec["valid_area_frac"] and "crop_unsuitable" in metrics
    # The mild S4-A2 lens keeps most of the source frame: recorded, not flagged.
    assert metrics["source_used_frac"] == rec["source_used_frac"] > 2 / 3
    assert rec["crop_unsuitable"] is False and metrics["crop_unsuitable"] is False
    w, h = rec["size_after"]
    for f in (out / "cameras.json", out / "colmap" / "cameras.json"):
        assert {(c["w"], c["h"]) for c in json.loads(f.read_text())} == {(w, h)}
    assert len(list((out / "frames" / "distorted").glob("*.jpg"))) == 8


def test_crop_unsuitable_is_flagged_not_failed(
    photos: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stand_in: None, caplog: pytest.LogCaptureFixture
) -> None:
    _fake_colmap(monkeypatch, "OPENCV", PINCUSHION)
    metrics = _run_stage(tmp_path, "s", _photos_cfg(photos, camera_model="OPENCV"))
    m = _manifest(tmp_path, "s")
    rec = m["diagnostics"]["lens"]
    assert m["status"] == "done" and rec["undistorted"] is True
    assert rec["valid_area_frac"] < 2 / 3 and rec["crop_unsuitable"] is True
    assert metrics["crop_unsuitable"] is True and m["metrics"]["crop_unsuitable"] is True
    assert any("crop" in r.getMessage() and "%" in r.getMessage() for r in caplog.records)


def test_strong_barrel_flagged_by_source_share(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stand_in: None, caplog: pytest.LogCaptureFixture
) -> None:
    """I1: a strong barrel keeps the whole output frame but loses the source's outer field; that is flagged
    (advisory) and the share reaches the record, the metrics and the registry's success record."""
    from world2.capture import sli_sources as sli

    root = tmp_path / "6.SLI"
    clip = root / "sources/sli-data/DCIM/Camera01/clip.mp4"
    clip.parent.mkdir(parents=True)
    vw = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (PHOTO_W, PHOTO_H))
    rng = np.random.default_rng(2)
    for _ in range(10):
        vw.write(rng.integers(0, 255, (PHOTO_H, PHOTO_W, 3), dtype=np.uint8))
    vw.release()
    sli.scan(root)
    monkeypatch.setenv("SLI_DATA_ROOT", str(root))
    _fake_colmap(monkeypatch, "OPENCV", STRONG_BARREL)
    src = {"kind": "video", "capture": "clip", "min_sharpness": 0, "camera_model": "OPENCV"}
    metrics = _run_stage(tmp_path / "ws", "s", {"source": src, "preflight": "report"})
    m = _manifest(tmp_path / "ws", "s")
    rec = m["diagnostics"]["lens"]
    assert m["status"] == "done" and rec["undistorted"] is True
    assert rec["valid_area_frac"] == 1.0 and rec["size_after"] == [PHOTO_W, PHOTO_H]
    assert rec["source_used_frac"] < 2 / 3 and rec["crop_unsuitable"] is True
    assert metrics["source_used_frac"] == rec["source_used_frac"] and metrics["crop_unsuitable"] is True
    assert m["metrics"]["source_used_frac"] == rec["source_used_frac"]
    (ok,) = sli.read_ingests(root, "world2")
    assert ok["status"] == "ok"
    assert ok["params"]["source_used_frac"] == rec["source_used_frac"] and ok["params"]["valid_area_frac"] == 1.0
    assert any("source frame" in r.getMessage() for r in caplog.records)


def test_rerun_clears_distorted_and_ingested_frames(
    photos: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stand_in: None
) -> None:
    """I2: a re-run with fewer photos leaves only its own frames in frames/images and frames/distorted."""
    _fake_colmap(monkeypatch, "OPENCV", BEND)
    _run_stage(tmp_path, "s", _photos_cfg(photos, camera_model="OPENCV"))
    frames = tmp_path / "artifacts" / "capture" / "s" / "frames"
    assert len(list((frames / "images").iterdir())) == 8
    fewer = tmp_path / "fewer"
    fewer.mkdir()
    for f in sorted(photos.glob("*.jpg"))[:5]:
        shutil.copy(f, fewer / f.name)
    _run_stage(tmp_path, "s", _photos_cfg(fewer, camera_model="OPENCV"))
    want = [f"{i:05d}.jpg" for i in range(5)]
    assert sorted(p.name for p in (frames / "distorted").iterdir()) == want
    assert sorted(p.name for p in (frames / "images").iterdir()) == want
    for p in (frames / "distorted").iterdir():
        assert cv2.imread(str(p)).shape[:2] == (PHOTO_H, PHOTO_W)  # originals, not twice-undistorted frames


# ------------------------------------------------------------------------------------- colmap_dir and dataset
def _fake_read_colmap_dir(monkeypatch: pytest.MonkeyPatch, camera_model: str, terms: tuple[float, ...]) -> None:
    from world2.capture import sparse_model
    from world2.common.camera import Camera

    def fake(path: Path) -> sparse_model.SparseModel:
        params = _opencv_params(PHOTO_W, PHOTO_H, (0.0, 0.0, 0.0, 0.0))[:4]
        if camera_model == "OPENCV":
            params = [*params, *terms]
        # The supplied model keeps the original file stems; ingest renames frames to 00000…
        cams = [Camera(f"p{i:03d}", PHOTO_W, PHOTO_H, *params[:4], np.eye(3), np.zeros(3)) for i in range(8)]
        return sparse_model.SparseModel(
            cams, np.zeros((0, 3)), np.zeros((0, 3), np.float32), 8, 8, camera_model=camera_model, camera_params=params
        )

    monkeypatch.setattr(sparse_model, "read_colmap_dir", fake)


def test_colmap_dir_pinhole_behaves_as_today(photos: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_read_colmap_dir(monkeypatch, "PINHOLE", ())
    src = {"kind": "photos", "path": str(photos), "pose_source": "colmap_dir", "colmap_dir": str(tmp_path / "m")}
    metrics = _run_stage(tmp_path, "s", {"source": src})
    m = _manifest(tmp_path, "s")
    assert m["status"] == "done" and metrics["registered"] == 8
    assert "lens" not in m["diagnostics"] and "max_distortion_px" not in metrics and "undistorted" not in metrics
    assert not (tmp_path / "artifacts" / "capture" / "s" / "frames" / "distorted").exists()


def test_colmap_dir_distorted_name_mismatch_fails(
    photos: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake_read_colmap_dir(monkeypatch, "OPENCV", BEND)
    src = {"kind": "photos", "path": str(photos), "pose_source": "colmap_dir", "colmap_dir": str(tmp_path / "m")}
    with pytest.raises(ValueError, match="camera names") as err:
        _run_stage(tmp_path, "s", {"source": src})
    assert "p000" in str(err.value) and "00000" in str(err.value)
    assert _manifest(tmp_path, "s")["status"] == "failed"


def test_dataset_kind_runs_no_lens_step(photos: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_colmap(monkeypatch, "OPENCV", BEND)
    called: list[str] = []
    monkeypatch.setattr(lens, "_model_maps", lambda *a: called.append("maps"))  # must never be reached
    metrics = _run_stage(tmp_path, "s", {"source": {"kind": "dataset", "images": str(photos)}})
    m = _manifest(tmp_path, "s")
    assert m["status"] == "done" and called == []
    assert "lens" not in m.get("diagnostics", {}) and "registration" not in m.get("diagnostics", {})
    assert "max_distortion_px" not in metrics and "max_distortion_px" not in m["metrics"]
    assert not (tmp_path / "artifacts" / "capture" / "s" / "frames" / "distorted").exists()


# ------------------------------------------------------------------------------------- scene-file keys
def test_scene_file_keys_reach_their_code(
    photos: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stand_in: None
) -> None:
    """S4-A5: every new scene-file key, set to a non-default value, arrives where it is used."""
    import world2.capture.ingest as ingest_mod
    import world2.capture.preflight as preflight_mod
    import world2.capture.registration as registration_mod
    from world2.stages import load_stage_config

    root = tmp_path / "configs"
    (root / "scene").mkdir(parents=True)
    shutil.copy(Path(__file__).parents[1] / "configs" / "capture.yaml", root / "capture.yaml")
    scene = {
        "capture": {
            "source": {
                "kind": "photos",
                "path": str(photos),
                "min_sharpness": 7.5,
                "camera_model": "OPENCV",
                "undistort": True,
            },
            "min_registered_frac": 0.75,
            "preflight": "report",
        }
    }
    import yaml

    (root / "scene" / "keys.yaml").write_text(yaml.safe_dump(scene))
    cfg = load_stage_config("capture", "keys", configs_root=root)

    seen: dict[str, Any] = {}
    real_ingest, real_report = ingest_mod.ingest, registration_mod.registration_report
    real_measure, real_decide = lens.measure_lens, lens.decide

    def spy_ingest(*a: Any, **kw: Any) -> Any:
        seen["ingest_min_sharpness"] = kw.get("min_sharpness")
        return real_ingest(*a, **kw)

    def spy_preflight(source: Path, kind: str, settings: CaptureSettings) -> dict[str, Any]:
        seen["preflight_settings"] = settings
        check = {"name": "frame_count", "status": "fail", "value": 8, "threshold": 80, "sentence": "too few"}
        return {"schema": "world2.preflight/1", "status": "fail", "checks": [check], "not_checked": []}

    def spy_report(*a: Any) -> Any:
        seen["min_registered_frac"] = a[4]
        return real_report(*a)

    def spy_measure(*a: Any) -> Any:
        seen["measure"] = a
        return real_measure(*a)

    def spy_decide(record: dict[str, Any]) -> Any:
        seen["decide"] = real_decide(record)
        return seen["decide"]

    calls: list[dict[str, Any]] = []
    _fake_colmap(monkeypatch, "OPENCV", BEND, calls=calls)
    monkeypatch.setattr(ingest_mod, "ingest", spy_ingest)
    monkeypatch.setattr(preflight_mod, "run_preflight", spy_preflight)
    monkeypatch.setattr(registration_mod, "registration_report", spy_report)
    monkeypatch.setattr(lens, "measure_lens", spy_measure)
    monkeypatch.setattr(lens, "decide", spy_decide)
    metrics = _run_stage(tmp_path / "ws", "keys", cfg)

    assert seen["ingest_min_sharpness"] == 7.5
    assert calls == [{"matcher": "exhaustive", "camera_model": "OPENCV"}]
    assert seen["preflight_settings"].preflight == "report"  # a failed pre-flight did not stop the run
    assert metrics["preflight_status"] == "fail"
    assert seen["min_registered_frac"] == 0.75
    assert seen["measure"][0] == "OPENCV" and seen["measure"][4] == "true"
    assert seen["decide"] == "undistort" and metrics["undistorted"] is True


def test_existing_scenes_unchanged() -> None:
    """S4-A6: the four scenes that exist today load and get the default for every new key."""
    from world2.stages import load_stage_config

    for scene in ("mipnerf360_garden", "mipnerf360_room", "playroom", "simroom"):
        s = capture_settings(load_stage_config("capture", scene))
        assert (s.min_sharpness, s.camera_model, s.undistort) == (20.0, "SIMPLE_RADIAL", "auto"), scene
        assert (s.min_registered_frac, s.preflight) == (0.9, "enforce"), scene
