"""S4 registration gate and capture settings (S4-A4): COLMAP is replaced by a fake, so no test needs a GPU."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from child_process import run_in_child

from world2.capture import sli_sources as sli
from world2.capture.settings import CaptureRejected, CaptureSettings, capture_settings

CAM01 = "sources/sli-data/DCIM/Camera01"  # one of the folders `sli_sources.scan` reads


# ------------------------------------------------------------------------------------- fixtures
def _noise_photos(folder: Path, n: int, seed: int) -> Path:
    folder.mkdir(parents=True)
    rng = np.random.default_rng(seed)
    for i in range(n):
        cv2.imwrite(str(folder / f"p{i:03d}.jpg"), rng.integers(0, 255, (24, 32, 3), dtype=np.uint8))
    return folder


def _noise_clip(path: Path, n: int, seed: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (32, 24))
    rng = np.random.default_rng(seed)
    for _ in range(n):
        vw.write(rng.integers(0, 255, (24, 32, 3), dtype=np.uint8))
    vw.release()
    return path


@pytest.fixture(scope="module")
def photos10(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _noise_photos(tmp_path_factory.mktemp("p10") / "photos", 10, 0)


@pytest.fixture(scope="module")
def photos20(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _noise_photos(tmp_path_factory.mktemp("p20") / "photos", 20, 1)


@pytest.fixture(scope="module")
def clip10(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _noise_clip(tmp_path_factory.mktemp("clip") / "clip.mp4", 10, 2)


def _fake_colmap(
    monkeypatch: pytest.MonkeyPatch,
    lost: set[int] | None = None,
    model_sizes: list[int] | None = None,
    reproj: float = 0.42,
    no_model: bool = False,
    calls: list[dict[str, Any]] | None = None,
) -> None:
    """Replace ``run_colmap`` with a fake that registers every frame except the indices in ``lost``."""
    from world2.capture import colmap
    from world2.capture.sparse_model import SparseModel
    from world2.common.camera import Camera

    def fake(
        images_dir: Path,
        out_dir: Path,
        matcher: str = "exhaustive",
        single_camera: bool = True,
        max_num_features: int = 8192,
        camera_model: str = "SIMPLE_RADIAL",
    ) -> SparseModel:
        if calls is not None:
            calls.append({"matcher": matcher, "camera_model": camera_model})
        if no_model:
            raise colmap.ColmapNoModel("COLMAP registered no images")
        names = sorted(p.stem for p in Path(images_dir).glob("*.jpg"))
        kept = [n for i, n in enumerate(names) if i not in (lost or set())]
        params = [30.0, 30.0, 16.0, 12.0]
        cams = [Camera(n, 32, 24, *params, np.eye(3), np.zeros(3)) for n in kept]
        sizes = model_sizes if model_sizes is not None else [len(kept)]
        sm = SparseModel(
            cams,
            np.zeros((0, 3)),
            np.zeros((0, 3), np.float32),
            len(kept),
            len(kept),
            camera_model="PINHOLE",
            camera_params=params,
            model_sizes=sizes,
            mean_reproj_error=reproj,
        )
        sm.save(out_dir)
        info = {"registered": len(kept), "images": len(names), "model_sizes": sizes, "mean_reproj_error": reproj}
        (out_dir / "colmap_info.json").write_text(json.dumps(info))
        return sm

    monkeypatch.setattr(colmap, "run_colmap", fake)


def _run(ws_root: Path, scene: str, cfg: dict[str, Any]) -> dict[str, Any]:
    from world2.common.budget import TimeBudget
    from world2.common.paths import Workspace
    from world2.stages import run

    return run("capture", scene, cfg, Workspace(ws_root), TimeBudget())


def _manifest(ws_root: Path, scene: str) -> dict[str, Any]:
    return json.loads((ws_root / "artifacts" / "capture" / scene / "manifest.json").read_text())


@pytest.fixture
def registry_source(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, dict[str, Any]]:
    """A fake shared data root with a 10-frame clip registered as ``clip``, and a source that names it."""
    root = tmp_path / "6.SLI"
    _noise_clip(root / CAM01 / "clip.mp4", 10, 3)
    sli.scan(root)
    monkeypatch.setenv("SLI_DATA_ROOT", str(root))
    source = {"kind": "video", "capture": "clip", "target_frames": 10, "min_sharpness": 0, "pose_source": "colmap"}
    return root, source


# ------------------------------------------------------------------------------------- the gate
def test_registration_below_threshold_fails_with_diagnostics(
    photos10: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake_colmap(monkeypatch, lost={3, 4}, model_sizes=[8, 2], reproj=0.61)
    cfg = {"source": {"kind": "photos", "path": str(photos10)}, "preflight": "report"}
    with pytest.raises(CaptureRejected) as err:
        _run(tmp_path, "s", cfg)
    m = _manifest(tmp_path, "s")
    assert m["status"] == "failed"
    reg = m["diagnostics"]["registration"]
    assert reg["registered_frac"] == 0.8 and reg["model_sizes"] == [8, 2] and reg["n_models"] == 2
    assert reg["unregistered"] == ["00003", "00004"] and reg["mean_reproj_error"] == 0.61
    assert reg["passed"] is False and reg["min_registered_frac"] == 0.9
    msg = str(err.value)
    assert "0.80" in msg and "00003–00004" in msg
    order = [msg.index("matcher: exhaustive"), msg.index("target_frames"), msg.index("spare take")]
    assert order == sorted(order)


def test_registration_at_95_percent_passes(photos20: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_colmap(monkeypatch, lost={7})
    metrics = _run(tmp_path, "s", {"source": {"kind": "photos", "path": str(photos20)}, "preflight": "report"})
    m = _manifest(tmp_path, "s")
    assert m["status"] == "done" and m["metrics"]["registered_frac"] == 0.95
    assert m["metrics"]["n_models"] == 1 and m["metrics"]["mean_reproj_error"] == 0.42
    assert m["diagnostics"]["registration"]["unregistered"] == ["00007"]
    assert metrics["registered"] == 19


def test_registry_record_carries_registration_counts(
    registry_source: tuple[Path, dict[str, Any]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, source = registry_source
    cfg = {"source": source, "preflight": "report"}
    _fake_colmap(monkeypatch, lost={8, 9}, model_sizes=[8, 1, 1])
    with pytest.raises(CaptureRejected, match="00008–00009"):
        _run(tmp_path / "ws", "demo", cfg)
    (failed,) = sli.read_ingests(root, "world2")
    assert failed["status"] == "failed"
    p = failed["params"]
    assert p["registered_frac"] == 0.8 and p["model_sizes"] == [8, 1, 1] and p["n_models"] == 3
    assert p["unregistered"] == ["00008", "00009"] and p["mean_reproj_error"] == 0.42
    assert p["min_sharpness"] == 0 and p["camera_model"] == "SIMPLE_RADIAL"
    assert "max_distortion_px" not in p and "undistorted" not in p

    _fake_colmap(monkeypatch)
    _run(tmp_path / "ws", "demo", cfg)
    first, second = sli.read_ingests(root, "world2")
    assert second["status"] == "ok" and second["params"]["registered_frac"] == 1.0
    assert second["params"]["unregistered"] == [] and second["supersedes"] == first["ingest_id"]


def test_no_model_counts_as_zero(photos10: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_colmap(monkeypatch, no_model=True)
    with pytest.raises(CaptureRejected):
        _run(tmp_path, "s", {"source": {"kind": "photos", "path": str(photos10)}, "preflight": "report"})
    m = _manifest(tmp_path, "s")
    reg = m["diagnostics"]["registration"]
    assert m["status"] == "failed"
    assert reg["registered_frac"] == 0.0 and reg["n_models"] == 0 and reg["model_sizes"] == []
    assert reg["unregistered"] == [f"{i:05d}" for i in range(10)] and reg["mean_reproj_error"] is None


def test_gate_skips_supplied_poses_and_other_kinds(photos10: Path, tmp_path: Path) -> None:
    from world2.common.camera import Camera, save_cameras

    cams = tmp_path / "cameras.json"
    save_cameras(cams, [Camera(n, 32, 24, 30.0, 30.0, 16.0, 12.0, np.eye(3), np.zeros(3)) for n in ("00000", "00001")])
    src = {"kind": "photos", "path": str(photos10), "pose_source": "cameras_json", "cameras_json": str(cams)}
    metrics = _run(tmp_path / "a", "s", {"source": src})
    m = _manifest(tmp_path / "a", "s")
    assert m["status"] == "done" and metrics["registered"] == 2 and "registered_frac" not in metrics
    assert "registration" not in m.get("diagnostics", {})  # pre-flight records not_checked here (S4 Task 2)

    room = {"kind": "simroom", "spacing": 0.25, "image_w": 32, "image_h": 24, "n_ring": 4, "n_corner": 0}
    _run(tmp_path / "b", "simroom", {"source": room, "renderer": "cpu"})
    m = _manifest(tmp_path / "b", "simroom")
    assert m["status"] == "done" and "diagnostics" not in m and "registered_frac" not in m["metrics"]


def test_min_sharpness_and_camera_model_reach_their_callees(
    clip10: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from world2.capture import ingest as ingest_mod

    seen: list[float] = []
    real_ingest = ingest_mod.ingest

    def spy(*args: Any, **kwargs: Any) -> dict[str, Any]:
        seen.append(kwargs.get("min_sharpness", -1.0))
        return real_ingest(*args, **kwargs)

    monkeypatch.setattr(ingest_mod, "ingest", spy)
    calls: list[dict[str, Any]] = []
    _fake_colmap(monkeypatch, calls=calls)
    src = {"kind": "video", "path": str(clip10), "target_frames": 10, "min_sharpness": 55.0, "camera_model": "OPENCV"}
    _run(tmp_path, "s", {"source": src, "preflight": "report"})
    assert seen == [55.0] and calls == [{"matcher": "exhaustive", "camera_model": "OPENCV"}]


# ------------------------------------------------------------------------------------- units
def test_capture_settings_defaults_and_validation() -> None:
    s = capture_settings({})
    assert s == CaptureSettings()
    assert (s.min_sharpness, s.camera_model, s.undistort, s.min_registered_frac) == (20.0, "SIMPLE_RADIAL", "auto", 0.9)
    assert (s.preflight, s.preflight_thresholds, s.matcher, s.target_frames, s.max_side) == (
        "enforce",
        {},
        "exhaustive",
        120,
        1024,
    )
    assert CaptureSettings().preflight_thresholds is not CaptureSettings().preflight_thresholds

    full = capture_settings(
        {
            "source": {"min_sharpness": 5, "camera_model": "OPENCV", "matcher": "sequential", "max_side": 1280},
            "min_registered_frac": 0.5,
            "preflight": "report",
            "preflight_thresholds": {"min_frames": 10},
        }
    )
    assert full.min_sharpness == 5.0 and full.camera_model == "OPENCV" and full.matcher == "sequential"
    assert full.max_side == 1280 and full.min_registered_frac == 0.5 and full.preflight == "report"
    assert full.preflight_thresholds == {"min_frames": 10}

    for value, expected in [("auto", "auto"), (True, True), (False, False), ("true", True), ("false", False)]:
        assert capture_settings({"source": {"undistort": value}}).undistort == expected

    bad: list[tuple[dict[str, Any], str]] = [
        ({"preflight": "warn"}, "preflight"),
        ({"source": {"undistort": "maybe"}}, "undistort"),
        ({"source": {"camera_model": "THIN_PRISM_FISHEYE"}}, "camera_model"),
        ({"min_registered_frac": 1.5}, "min_registered_frac"),
        ({"min_registered_frac": -0.1}, "min_registered_frac"),
        ({"source": {"matcher": "vocab_tree"}}, "matcher"),
    ]
    for cfg, key in bad:
        with pytest.raises(ValueError, match=key):
            capture_settings(cfg)


def test_registration_report_and_stretches() -> None:
    from world2.capture.registration import lost_stretches, registration_report, rejection_message

    ingested = [f"{i:05d}" for i in range(10)]
    rep = registration_report(ingested, ingested[:9], [9], 0.3, 0.9)
    assert rep["registered_frac"] == 0.9 and rep["passed"] is True  # exactly the threshold passes
    rep = registration_report([], [], [], None, 0.9)
    assert rep["registered_frac"] == 0.0 and rep["passed"] is False
    rep = registration_report(ingested, ingested[2:5], [1, 3, 2], None, 0.9)
    assert rep["model_sizes"] == [3, 2, 1] and rep["n_models"] == 3
    assert lost_stretches(rep["unregistered"]) == ["00000–00001", "00005–00009"]
    assert lost_stretches(["00002", "00004", "00005"]) == ["00002", "00004–00005"]
    msg = rejection_message(rep)
    assert "0.30" in msg and "0.9" in msg and "3 models" in msg and "00005–00009" in msg


_INTRINSICS_SCRIPT = """
def main(cases):
    import pycolmap
    from world2.capture.sparse_model import intrinsics_from_camera, read_pycolmap_reconstruction

    out = {}
    for model, params in cases.items():
        out[model] = intrinsics_from_camera(pycolmap.Camera(model=model, width=640, height=480, params=params))
    rec = pycolmap.Reconstruction()
    rec.add_camera(pycolmap.Camera(model="OPENCV", width=64, height=48, params=[50, 51, 32, 24, 0.1, 0, 0, 0]))
    sm = read_pycolmap_reconstruction(rec)
    out["carried"] = [sm.camera_model, sm.camera_params]
    return out
"""


def test_read_reconstruction_intrinsics_per_model() -> None:
    # pycolmap and torch cannot share one process on macOS; the pycolmap side runs in a torch-free child.
    cases = {
        "SIMPLE_RADIAL": ([500.0, 320.0, 240.0, 0.01], [500.0, 500.0, 320.0, 240.0]),
        "RADIAL": ([500.0, 321.0, 241.0, 0.01, 0.02], [500.0, 500.0, 321.0, 241.0]),
        "RADIAL_FISHEYE": ([480.0, 322.0, 242.0, 0.01, 0.02], [480.0, 480.0, 322.0, 242.0]),
        "OPENCV": ([500.0, 510.0, 323.0, 243.0, 0.01, 0.02, 0.001, 0.002], [500.0, 510.0, 323.0, 243.0]),
    }
    got = run_in_child(_INTRINSICS_SCRIPT, {model: params for model, (params, _) in cases.items()})
    for model, (_, expected) in cases.items():
        assert got[model] == expected, model
    assert got["carried"] == ["OPENCV", [50.0, 51.0, 32.0, 24.0, 0.1, 0.0, 0.0, 0.0]]


def test_registration_report_per_clip() -> None:
    from world2.capture.registration import registration_report, rejection_message

    ingested = [f"{i:05d}" for i in range(10)]
    clips = [{"name": "a.mp4", "names": ingested[:6]}, {"name": "b.mp4", "names": ingested[6:]}]
    registered = ingested[:8]  # the six of a and two of b
    errors = {n: 1.0 for n in ingested[:6]} | {n: 3.0 for n in ingested[6:8]}
    rep = registration_report(ingested, registered, [8], 1.5, 0.9, clips=clips, image_reproj_error=errors)
    assert rep["per_clip"] == [
        {"name": "a.mp4", "n_ingested": 6, "n_registered": 6, "registered_frac": 1.0, "mean_reproj_error": 1.0},
        {"name": "b.mp4", "n_ingested": 4, "n_registered": 2, "registered_frac": 0.5, "mean_reproj_error": 3.0},
    ]
    assert rep["registered_frac"] == 0.8 and rep["passed"] is False  # the overall figures of §6.4
    today = registration_report(ingested, registered, [8], 1.5, 0.9)
    assert "per_clip" not in today and {k: v for k, v in rep.items() if k != "per_clip"} == today
    no_errors = registration_report(ingested, registered, [8], 1.5, 0.9, clips=clips)
    assert [c["mean_reproj_error"] for c in no_errors["per_clip"]] == [None, None]
    msg = rejection_message(rep)
    assert "a.mp4: 6 of 6 frames registered" in msg and "b.mp4: 2 of 4 frames registered" in msg
    assert "frames registered" not in rejection_message(today)


_REPROJ_SCRIPT = """
def main(_):
    import numpy as np
    import pycolmap
    from world2.capture.sparse_model import image_reproj_errors, read_pycolmap_reconstruction

    rec = pycolmap.Reconstruction()
    rec.add_camera_with_trivial_rig(
        pycolmap.Camera(model="PINHOLE", width=64, height=48, params=[50, 50, 32, 24], camera_id=1)
    )
    X = np.array([[0.0, 0.0, 2.0], [0.2, -0.1, 3.0], [-0.3, 0.2, 2.5]])

    def project(pose):
        Xc = X @ np.asarray(pose.rotation.matrix()).T + np.asarray(pose.translation)
        return np.array([[50 * x / z + 32, 50 * y / z + 24] for x, y, z in Xc])

    pose_a = pycolmap.Rigid3d()
    pose_b = pycolmap.Rigid3d(pycolmap.Rotation3d(), np.array([0.1, 0.0, 0.0]))
    image_a = pycolmap.Image(name="A.jpg", keypoints=project(pose_a), camera_id=1, image_id=1)
    image_b = pycolmap.Image(name="B.jpg", keypoints=project(pose_b) + [3.0, 4.0], camera_id=1, image_id=2)
    rec.add_image_with_trivial_frame(image_a, pose_a)
    rec.add_image_with_trivial_frame(image_b, pose_b)
    for k in range(len(X)):
        rec.add_point3D(X[k], pycolmap.Track([pycolmap.TrackElement(1, k), pycolmap.TrackElement(2, k)]))
    return {"errors": image_reproj_errors(rec), "model": read_pycolmap_reconstruction(rec).image_reproj_error}
"""


def test_image_reproj_errors() -> None:
    # pycolmap runs in a torch-free child, as in test_read_reconstruction_intrinsics_per_model.
    got = run_in_child(_REPROJ_SCRIPT, {})
    for key in ("errors", "model"):
        assert set(got[key]) == {"A", "B"}, got
        assert got[key]["A"] == pytest.approx(0.0, abs=1e-6) and got[key]["B"] == pytest.approx(5.0, abs=1e-6)


def test_stage_capture_multi_clip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    a = _noise_clip(tmp_path / "clips" / "a.mp4", 10, 4)
    b = _noise_clip(tmp_path / "clips" / "b.mp4", 10, 5)
    source = {"kind": "video", "paths": [str(a), str(b)], "target_frames": 20, "min_sharpness": 0}
    cfg = {"source": source, "preflight": "report"}
    _fake_colmap(monkeypatch)
    metrics = _run(tmp_path / "ok", "s", cfg)
    m = _manifest(tmp_path / "ok", "s")
    assert m["status"] == "done" and metrics["n_clips"] == 2 and m["metrics"]["n_clips"] == 2
    per_clip = m["diagnostics"]["registration"]["per_clip"]
    assert [c["name"] for c in per_clip] == ["a.mp4", "b.mp4"]
    assert sum(c["n_ingested"] for c in per_clip) == metrics["n_frames"] == 20
    assert "join" in {c["name"] for c in m["diagnostics"]["preflight"]["checks"]}
    meta = json.loads((tmp_path / "ok" / "artifacts" / "capture" / "s" / "frames" / "meta.json").read_text())
    assert [c["name"] for c in meta["clips"]] == ["a.mp4", "b.mp4"]
    _fake_colmap(monkeypatch, lost=set(range(10, 20)))  # the second clip lost: frames 00010-00019
    with pytest.raises(CaptureRejected) as err:
        _run(tmp_path / "lost", "s", cfg)
    m = _manifest(tmp_path / "lost", "s")
    assert m["status"] == "failed"
    assert [c["registered_frac"] for c in m["diagnostics"]["registration"]["per_clip"]] == [1.0, 0.0]
    assert "b.mp4: 0 of 10 frames registered" in str(err.value)
    # A single-clip source keeps today's metrics.
    one = {k: v for k, v in source.items() if k != "paths"} | {"path": str(a)}
    single = _run(tmp_path / "one", "s", {"source": one, "preflight": "report"})
    assert "n_clips" not in single


def test_manifest_diagnostics_written_only_when_present(tmp_path: Path) -> None:
    from world2.kaggle.artifacts import write_manifest

    assert "diagnostics" not in write_manifest(tmp_path / "a", "capture", "x", "done", {}, [])
    assert "diagnostics" not in write_manifest(tmp_path / "b", "capture", "x", "done", {}, [], diagnostics={})
    m = write_manifest(tmp_path / "c", "capture", "x", "failed", {}, [], diagnostics={"registration": {"n": [1]}})
    assert json.loads((tmp_path / "c" / "manifest.json").read_text())["diagnostics"] == {"registration": {"n": [1]}}
    assert m["diagnostics"] == {"registration": {"n": [1]}}
