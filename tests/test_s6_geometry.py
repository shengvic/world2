"""S6-A7, A8 and synthetic A11. Calibrated parallax, metric evidence and conservative opening checks."""

from __future__ import annotations

import json
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from child_process import run_in_child
from s6_walk import HEIGHT, walk_config
from typer.testing import CliRunner

from world2.capture import preflight
from world2.capture.views import read_views
from world2.cli import app
from world2.common.camera import Camera, load_cameras
from world2.common.io import load_json
from world2.stages import run


def _check(report: dict[str, Any], name: str) -> dict[str, Any]:
    return next(c for c in report["checks"] if c["name"] == name)


def test_preflight_boundaries() -> None:
    for width, pixels, expected in ((2556, 639, "fail"), (2560, 640, "warn"), (3840, 960, "pass")):
        resolution, _ = preflight.spherical_limits(width, 90, 0, preflight.DEFAULT_THRESHOLDS)
        assert resolution["name"] == "view_resolution" and resolution["value"] == pixels
        assert resolution["status"] == expected
    for frac, expected in ((0.30, "pass"), (0.300001, "warn"), (0.50, "warn"), (0.500001, "fail")):
        resolution, mask = preflight.spherical_limits(3840, 60, frac, preflight.DEFAULT_THRESHOLDS)
        assert resolution["value"] == 640 and resolution["status"] == "warn"
        assert mask["name"] == "masked_fraction" and mask["status"] == expected
    th = preflight.merge_thresholds({"view_resolution": {"warn_below": 1000}})
    assert preflight.spherical_limits(3840, 90, 0, th)[0]["status"] == "warn"


def _cli(out: Path, cfg: dict[str, Any], code: int) -> dict[str, Any]:
    configs = out / "configs"
    (configs / "scene").mkdir(parents=True)
    (configs / "scene/s.yaml").write_text(json.dumps({"capture": cfg}))
    cmd = ["capture-check", "--scene", "s", "--out", str(out), "--configs", str(configs)]
    result = CliRunner().invoke(app, cmd)
    assert result.exit_code == code, (result.output, result.exception)
    assert "equirectangular" in result.output
    assert not list(out.rglob("*.jpg"))
    return load_json(out / "s/preflight.json")


@pytest.fixture(scope="module")
def translated(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    return walk_config(tmp_path_factory.mktemp("walk") / "walk.mp4", width=3840)


@pytest.mark.slow
def test_walk_quality(tmp_path: Path, translated: dict[str, Any]) -> None:
    report = _cli(tmp_path / "high", translated, 0)
    assert report["projection"] == "equirectangular" and report["status"] == "pass"
    assert _check(report, "view_resolution")["value"] == 960
    assert all(_check(report, c)["status"] == "pass" for c in ("overlap", "parallax", "loop", "sharpness", "exposure"))
    assert _check(report, "parallax")["value"]["translated_pairs"] > 0
    assert 0 < _check(report, "masked_fraction")["value"] < 0.3
    src = translated["source"]
    hidden = dict(src, mask={"operator_yaw_deg": [0, 360], "yaw_stable": True})
    masked = _cli(tmp_path / "masked", {"source": hidden}, 1)
    assert _check(masked, "masked_fraction")["value"] == 1 and masked["status"] == "fail"


@pytest.mark.slow
def test_resolution_and_pan_retake(tmp_path: Path) -> None:
    cfg = walk_config(tmp_path / "low.mp4", width=2556, count=2)
    low = _cli(tmp_path / "low", cfg, 1)
    assert _check(low, "view_resolution")["value"] == 639
    assert "resolution" in _check(low, "view_resolution")["sentence"].lower()
    cfg = walk_config(tmp_path / "turn.mp4", width=2560, spin=True)
    pan = _cli(tmp_path / "turn", cfg, 1)
    assert _check(pan, "view_resolution")["status"] == "warn"
    assert _check(pan, "overlap")["status"] in {"pass", "warn"}
    assert _check(pan, "parallax")["status"] == "fail"
    assert "walk" in _check(pan, "parallax")["sentence"].lower()
    from world2.capture.settings import CaptureRejected
    from world2.common.budget import TimeBudget
    from world2.common.paths import Workspace

    with pytest.raises(CaptureRejected, match="walk"):
        run("capture", "pan", dict(cfg, preflight="report"), Workspace(tmp_path), TimeBudget())
    assert not (tmp_path / "artifacts/capture/pan/frames").exists()


def _known_geometry() -> tuple[dict[str, Camera], np.ndarray, Any]:
    from world2.eval.scale_check import HeightScale, LengthObservation, Mark

    # Two reconstruction units per metre, translated and rotated world coordinates.
    cameras = {}
    for i, x in enumerate((-1.0, 1.0)):
        name = f"p{i:06d}_v00.jpg"
        cameras[name] = Camera(Path(name).stem, 320, 320, 160, 160, 160, 160, np.eye(3), [-x, 0, 0])
    transform = np.array([[0, 0, 0.5, 4], [-0.5, 0, 0, 3], [0, -0.5, 0, 1.4], [0, 0, 0, 1]])

    def marks(x: float) -> tuple[Mark, ...]:
        xyz = np.array([[x, 0, 4]])
        return tuple(
            Mark(name, tuple(cam.project(xyz)[0][0]), ("a" * 64, 4 * i))
            for i, (name, cam) in enumerate(cameras.items())
        )

    observed = LengthObservation("edge", 1.0, marks(-1), marks(1), HeightScale(1.4, 2.8))
    return cameras, transform, observed


def test_independent_scale() -> None:
    from world2.eval.scale_check import check_length

    cams, transform, obs = _known_geometry()
    original = transform.copy()
    for reference, expected, error in ((1.0, "pass", 0), (2.0, "miss", 0.5)):
        result = check_length(replace(obs, metres=reference), cams, transform)
        assert result.estimated_m == pytest.approx(1.0)
        assert result.observation.metres == reference and result.observation.unit == "m"
        assert result.scale_error == pytest.approx(error, abs=1e-12) and result.status == expected
        assert result.observation.a[1].group == ("a" * 64, 4)
        assert result.observation.b[1].xy == (160, 160)
        json.dumps(asdict(result), allow_nan=False)
    np.testing.assert_array_equal(transform, original)
    for invalid in (
        replace(obs, unit=None),
        replace(obs, unit="ft"),
        replace(obs, metres=None),
        replace(obs, metres=-1),
        replace(obs, metres=np.nan),
        replace(obs, scale=None),
        replace(obs, a=obs.a[:1]),
        replace(obs, b=(obs.b[0], replace(obs.b[1], group=obs.b[0].group))),
        replace(obs, a=(obs.a[0], replace(obs.a[1], xy=(80, 0)))),
        replace(obs, b=(obs.b[0], replace(obs.b[1], xy=(321, 90)))),
    ):
        result = check_length(invalid, cams, transform)
        assert result.status == "pending" and result.scale_error is None and result.reason
    for bad in (np.eye(4), np.diag([1, 0.5, 0.5, 1]), np.full((4, 4), np.nan), np.diag([-0.5, 0.5, 0.5, 1])):
        assert check_length(obs, cams, bad).status == "pending"
    for dx in (0, 1e-7, 0.04):
        name = obs.a[1].frame
        coincident = {**cams, name: replace(cams[name], t=[1.0 - dx, 0, 0])}
        assert check_length(obs, coincident, transform).status == "pending"
    narrow = replace(obs, a=(obs.a[0], replace(obs.a[1], xy=(159.5, 160))))
    assert check_length(narrow, cams, transform).status == "pending"
    behind = {key: replace(cam, t=-cam.t) for key, cam in cams.items()}
    assert check_length(obs, behind, transform).status == "pending"


def test_opening_evidence() -> None:
    from world2.eval.scale_check import Opening, check_length, check_opening

    cams, matrix, obs = _known_geometry()
    result = check_length(obs, cams, matrix)
    assert result.status == "pass"
    opening = Opening(
        "gap",
        estimated_m=1.02,
        taped_m=1.0,
        uncertainty_m=0.02,
        required_m=0.95,
        edges_visible=True,
        pose_verified=True,
        grid_verified=True,
        route_found=True,
    )
    checked = check_opening(opening, result)
    assert checked.absolute_error_m == pytest.approx(0.02) and checked.lower_bound_m == pytest.approx(0.98)
    assert checked.status == "supported" and not checked.physical_clearance
    for change in (
        {"estimated_m": 1.021},
        {"edges_visible": False},
        {"required_m": 0.98},
        {"route_found": False},
        {"grid_verified": False},
        {"pose_verified": False},
        {"uncertainty_m": None},
        {"uncertainty_m": -1.0},
        {"taped_m": np.nan},
        {"taped_m": None},
        {"required_m": 0.40, "route_found": None},
    ):
        unresolved = check_opening(replace(opening, **change), result)
        assert unresolved.status == "unresolved" and unresolved.reason and not unresolved.physical_clearance
    wrong = check_length(replace(obs, metres=2.0), cams, matrix)
    assert check_opening(opening, wrong).status == "unresolved"


@pytest.mark.slow
def test_capture_stage_and_independent_length(tmp_path: Path, translated: dict[str, Any]) -> None:
    run_in_child(
        """
        def main(payload):
            from pathlib import Path
            from world2.common.budget import TimeBudget
            from world2.common.paths import Workspace
            from world2.stages import run
            cfg, root = payload
            run("capture", "s", cfg, Workspace(Path(root)), TimeBudget())
        """,
        [translated, str(tmp_path)],
        timeout=360,
    )
    from world2.eval.scale_check import check_capture_length, height_alignment

    root = tmp_path / "artifacts/capture/s"
    index = read_views(root / "views.json")
    cameras = load_cameras(root / "cameras.json")
    manifest = load_json(root / "manifest.json")
    metrics = manifest["metrics"]
    report = manifest["diagnostics"]["registration"]
    assert metrics["projection"] == "equirectangular" and metrics["rig"] == "rig"
    assert metrics["registered_frac"] == 1 and metrics["colmap_seconds"] > 0
    assert report["n_registered"] == 8 and report["n_ingested"] == 8 and report["median_spread_m"] is None
    assert metrics["n_frames"] == len(index.frames) == len(cameras) == 72 and metrics["camera_model"] == "PINHOLE"
    assert (root / "points.npz").is_file() and (root / "colmap/sparse/0/rigs.bin").is_file()
    xyz = np.load(root / "points.npz")["xyz"]
    transform, scale = height_alignment(cameras, xyz, HEIGHT)
    assert scale.camera_height_m == HEIGHT

    # Known mark projections in the synthetic panorama. Eye x = ±0.85, wall at y = 2.0.
    def marks(x: float) -> list[dict[str, Any]]:
        return [
            {"frame": f"p{i:06d}_v00.jpg", "xy": [128 + 64 * (x - eye), 140.8]} for i, eye in ((0, -0.85), (4, 0.85))
        ]

    tape = {"name": "bar", "metres": 1.0, "a": marks(-0.5), "b": marks(0.5)}
    good = check_capture_length(root, tape, transform, scale)
    assert good.status == "pass" and good.estimated_m == pytest.approx(1.0, abs=0.03)
    assert check_capture_length(root, {**tape, "metres": 2.0}, transform, scale).status == "miss"
    assert check_capture_length(root, tape, transform, None).status == "pending"
    assert check_capture_length(root, {**tape, "metres": None, "length": 1}, transform, scale).status == "pending"
    # Nadir pixels and directions of the same source cannot supply a baseline.
    for mark in ({"frame": "p000004_v06.jpg", "xy": [128, 252]}, {"frame": "p000000_v01.jpg", "xy": [128, 128]}):
        bad = {**tape, "a": [tape["a"][0], mark]}
        assert check_capture_length(root, bad, transform, scale).status == "pending"


@pytest.mark.slow
def test_spherical_stage_rejects_failed_solver_and_supplied_poses(
    tmp_path: Path, translated: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    from world2.capture import colmap
    from world2.capture.settings import CaptureRejected
    from world2.common.budget import TimeBudget
    from world2.common.paths import Workspace

    def unsupported(*args: Any, **kwargs: Any) -> None:
        raise colmap.ColmapNoModel("no tracked positions")

    monkeypatch.setattr(colmap, "run_colmap", unsupported)
    ws = Workspace(tmp_path)
    for source in ("colmap_dir", "cameras_json"):
        with pytest.raises(CaptureRejected, match="poses"):
            run(
                "capture",
                "s",
                {**translated, "source": dict(translated["source"], pose_source=source)},
                ws,
                TimeBudget(),
            )
    with pytest.raises(CaptureRejected, match="translation"):
        run("capture", "s", translated, ws, TimeBudget())
    folder = ws.stage_dir("capture", "s")
    manifest = load_json(folder / "manifest.json")
    report = manifest["diagnostics"]["registration"]
    assert manifest["status"] == "failed" and not report["passed"]
    assert report["n_ingested"] == 8 and report["n_registered"] == 0
    assert not (folder / "cameras.json").exists() and not (folder / "frames").exists()


def test_spherical_scene_needs_explicit_height(tmp_path: Path) -> None:
    from world2.stages import load_stage_config

    (tmp_path / "scene").mkdir()
    (tmp_path / "proxy.yaml").write_text("metric_scale: camera_height\ncamera_height_m: 1.5\n")
    cfg = {"capture": {"source": {"kind": "video", "projection": "equirectangular"}}}
    scene = tmp_path / "scene/s.yaml"
    scene.write_text(json.dumps(cfg))
    assert load_stage_config("proxy", "s", configs_root=tmp_path).get("camera_height_m") is None
    assert load_stage_config("proxy", "s", ["camera_height_m=1.31"], tmp_path)["camera_height_m"] == 1.31
    scene.write_text(json.dumps({**cfg, "proxy": {"camera_height_m": 1.5}}))
    assert load_stage_config("proxy", "s", configs_root=tmp_path)["camera_height_m"] == 1.5
    scene.write_text(
        json.dumps({"capture": {"source": {"projection": "auto", "provenance": {"projection": "equirectangular"}}}})
    )
    assert load_stage_config("proxy", "s", configs_root=tmp_path).get("camera_height_m") is None
    assert load_stage_config("proxy", "flat", configs_root=tmp_path)["camera_height_m"] == 1.5


def test_flat_rerun_cannot_inherit_spherical_files(tmp_path: Path) -> None:
    from s6_inputs import posed_export

    from world2.capture.synthetic_clip import write_clip
    from world2.capture.views import capture_views
    from world2.common.budget import TimeBudget
    from world2.common.camera import save_cameras
    from world2.common.paths import Workspace

    ws = Workspace(tmp_path)
    root = ws.stage_dir("capture", "s")
    posed_export(root)
    rng = np.random.default_rng(605)
    frames = [rng.integers(0, 256, (64, 96, 3), dtype=np.uint8) for _ in range(4)]
    flat = write_clip(tmp_path / "phone.mp4", frames, 4)
    cameras = [
        Camera(f"{i:05d}", 96, 64, 54.0, 55.0, 48.0, 32.0, np.eye(3), np.array([0.0, 0.0, -i])) for i in range(4)
    ]
    poses = tmp_path / "supplied.json"
    save_cameras(poses, cameras)
    cfg = {"source": {"kind": "video", "pose_source": "cameras_json", "path": str(flat), "cameras_json": str(poses)}}
    run("capture", "s", cfg, ws, TimeBudget())
    assert capture_views(root) is None
    assert (root / "cameras.json").read_bytes() == poses.read_bytes()
    assert sorted(f.stem for f in (root / "frames/images").glob("*.jpg")) == [cam.name for cam in cameras]


def test_spherical_missing_pose_and_invalid_intrinsics_stay_pending() -> None:
    from world2.eval.scale_check import check_length

    cams, transform, observation = _known_geometry()
    name = observation.a[1].frame
    for bad in ({"fx": -160}, {"t": np.full(3, np.nan)}, {"R": 2 * np.eye(3)}):
        changed = {**cams, name: replace(cams[name], **bad)}
        assert check_length(observation, changed, transform).status == "pending"
    assert check_length(observation, {}, transform).status == "pending"
    scaled = {name: replace(cam, R=2 * cam.R, t=2 * cam.t) for name, cam in cams.items()}
    assert check_length(observation, scaled, np.diag([0.25, 0.25, 0.25, 1])).status == "pending"
    rotated = {name: replace(cam, R=-cam.R, t=-cam.t) for name, cam in cams.items()}
    assert check_length(observation, rotated, transform).status == "pending"
    nonrigid = {name: replace(cam, R=np.diag([1.0, 2.0, 1.0])) for name, cam in cams.items()}
    assert check_length(observation, nonrigid, transform).status == "pending"
    incorrect = replace(observation, b=(observation.b[0], replace(observation.b[1], group=("b" * 64, 4))))
    assert check_length(incorrect, cams, transform).status == "pending"


def test_masked_level_features_ignore_excluded_pixels() -> None:
    from world2.capture.panorama import CutView
    from world2.capture.spherical_motion import Walk, _features

    rng = np.random.default_rng(19)
    image = rng.integers(0, 256, (224, 224, 3), dtype=np.uint8)
    valid = np.indices((224, 224))[1] > 52
    a, b = Walk(), Walk()
    view = CutView(image, valid, 45, 0, 112, 112, 112, 112)
    before = _features(view, a)
    image[~valid] = 255
    after = _features(view, b)
    assert before is not None and after is not None
    assert a.sharpness == b.sharpness and a.clipped == b.clipped
    assert np.all(before.xy[:, 0] >= 53)
    np.testing.assert_array_equal(before.xy, after.xy)
    np.testing.assert_array_equal(before.descriptors, after.descriptors)


@pytest.mark.slow
@pytest.mark.parametrize("count", [6, 8])
def test_repeated_walls_do_not_turn_a_stationary_pan_into_translation(
    tmp_path: Path, count: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    from world2.capture.settings import CaptureRejected
    from world2.common.budget import TimeBudget
    from world2.common.paths import Workspace

    # Like directions see similar but different walls. A 90° turn crosses two 45° sensors
    # or lands between two 60° sensors. The latter needs a consistent rotation across the ring.
    cfg = walk_config(tmp_path / "turn.mp4", width=2560, count=2, spin=True, repeated=True, turn_deg=90)
    views = {"size": 224, "rings": [{"pitch_deg": 0, "count": count}, {"pitch_deg": -45, "count": 4}]}
    cfg["source"].update(views=views, min_sharpness=20)
    ws = Workspace(tmp_path)
    monkeypatch.setattr(
        "world2.capture.colmap.run_colmap", lambda *a, **kw: pytest.fail("stationary turn reached COLMAP")
    )
    with pytest.raises(CaptureRejected, match="walk"):
        run("capture", "stationary", dict(cfg, preflight="report"), ws, TimeBudget.unlimited())
    cap = ws.stage_dir("capture", "stationary")
    assert not (cap / "frames").exists()
    motion = _check(load_json(cap / "preflight.json"), "parallax")
    assert motion["status"] == "fail" and motion["value"]["translated_pairs"] == 0
    assert motion["value"]["residuals_deg"][0] < 0.5
    walk = walk_config(tmp_path / "move.mp4", width=2560, count=5, repeated=True)
    walk["source"].update(views=views, min_sharpness=20)
    assert _check(_cli(tmp_path / "move", walk, 0), "parallax")["value"]["translated_pairs"] == 4


@pytest.mark.slow
def test_motion_cannot_use_panoramas_dropped_by_extraction(tmp_path: Path) -> None:
    from world2.capture.settings import capture_settings
    from world2.capture.views import export_views

    path = tmp_path / "soft.mp4"
    cfg = walk_config(path, width=2560, count=5, blurred=(0, 1, 2, 3, 4))
    cfg["source"]["min_sharpness"] = 20
    index = export_views(cfg, tmp_path / "exports")
    assert not index.frames and all(p.status == "blurred" for p in index.panoramas)
    report = preflight.run_preflight(path, "video", capture_settings(cfg))
    assert _check(report, "parallax")["value"]["translated_pairs"] == 0
    assert report["status"] == _check(report, "parallax")["status"] == "fail"
    assert _check(report, "sharpness")["status"] == "fail"
    assert not _check(report, "loop")["value"]
    assert _check(report, "retained_panoramas")["value"] == {"sampled": 5, "retained": 0, "blurred": 5}


@pytest.mark.slow
def test_dropped_panorama_stays_in_denominator_and_breaks_neighbour_links(tmp_path: Path) -> None:
    from world2.capture.settings import capture_settings

    path = tmp_path / "gap.mp4"
    cfg = walk_config(path, width=2560, count=5, blurred=(2,))
    cfg["source"]["min_sharpness"] = 20
    report = preflight.run_preflight(path, "video", capture_settings(cfg))
    pairs = _check(report, "parallax")["value"]
    assert pairs["translated_pairs"] == 2
    assert pairs["residuals_deg"][1:3] == [None, None]
    retention = _check(report, "retained_panoramas")
    assert retention["value"] == {"sampled": 5, "retained": 4, "blurred": 1}
    assert report["status"] == retention["status"] == "fail"
    cfg["min_registered_frac"] = 0.8
    boundary = preflight.run_preflight(path, "video", capture_settings(cfg))
    assert _check(boundary, "retained_panoramas")["status"] == "pass"


@pytest.mark.parametrize("changed", ["views.json", "cameras.json", "points.npz"])
def test_registration_binds_solved_geometry(tmp_path: Path, changed: str) -> None:
    from s6_inputs import posed_export

    from world2.capture.views import capture_views
    from world2.common.io import save_json, save_npz, sha256_file
    from world2.eval.scale_check import check_capture_length

    cap = tmp_path / "capture"
    index = posed_export(cap)
    manifest = load_json(cap / "manifest.json")
    assert capture_views(cap) == index  # supplied poses have no solver record
    files = {name: sha256_file(cap / name) for name in ("views.json", "cameras.json", "points.npz")}
    manifest.update(
        metrics={"projection": "equirectangular", "pose_source": "colmap"},
        diagnostics={"registration": {"export_sha256": index.source.export_sha256}, "spherical_files": files},
    )
    save_json(cap / "manifest.json", manifest)
    assert capture_views(cap) == index
    target = cap / changed
    before = target.read_bytes()
    if changed == "points.npz":
        save_npz(target, xyz=np.ones((156, 3)), rgb=np.zeros((156, 3)))
    else:
        target.write_bytes(before + b" ")
    with pytest.raises(ValueError, match="registration"):
        check_capture_length(cap, {}, np.eye(4), None)
    with pytest.raises(ValueError, match="registration"):
        capture_views(cap)
    target.unlink()
    with pytest.raises(ValueError):
        capture_views(cap)
    copy = tmp_path / changed
    copy.write_bytes(before)
    target.symlink_to(copy)
    with pytest.raises(ValueError):
        capture_views(cap)
    target.unlink()
    target.write_bytes(before)
    files.pop(changed)
    save_json(cap / "manifest.json", manifest)
    with pytest.raises(ValueError, match="registration"):
        capture_views(cap)
    manifest.pop("diagnostics")
    save_json(cap / "manifest.json", manifest)
    with pytest.raises(ValueError, match="registration"):
        capture_views(cap)
