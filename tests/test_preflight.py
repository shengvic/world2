"""S4 pre-flight (S4 §6.2, S4-A1): synthetic SimRoom clips, the `capture-check` command and the stage hook.

Clips are ray-cast from the SimRoom program (`world2.capture.synthetic_clip`) and written under
``tmp_path``; COLMAP is replaced by a fake, so no test needs a GPU, a download or pycolmap.
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from world2.capture import sli_sources as sli
from world2.capture import synthetic_clip as sc
from world2.capture.preflight import DEFAULT_THRESHOLDS, run_preflight, write_preflight
from world2.capture.settings import CaptureRejected, CaptureSettings

CAM01 = "sources/sli-data/DCIM/Camera01"  # one of the folders `sli_sources.scan` reads
TEXTURE_SEED = 3
CLIP_FPS = 2.0
CLIP_FRAMES = 160  # 80 s at 2 fps: above the 60 s and 150-frame warn limits
CLIP_W, CLIP_H = 256, 192  # fixture size: smaller than the plan's 320 × 240 to keep the module under 30 s
TURN_FRAMES = 80  # fixture value: half the walk keeps the module under 30 s; the turn test reads parallax only
BLUR_SIGMA = 4.0  # fixture value: at 3.0 the sharpest blurred frame measured 19.0, too near 20 (docs/01 §6.1)
NOT_CHECKED_WORDS = ("people", "mirror", "moved")


# ------------------------------------------------------------------------------------- fixtures
def _noise_clip(path: Path, n: int, w: int, h: int, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    return sc.write_clip(path, [rng.integers(0, 255, (h, w, 3), dtype=np.uint8) for _ in range(n)], 10.0)


@pytest.fixture(scope="module")
def clips(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    from world2.capture.synthetic import simroom_program

    d = tmp_path_factory.mktemp("clips")
    program = simroom_program()
    walk = [sc.render_frame(program, cam, TEXTURE_SEED) for cam in sc.walk_loop(CLIP_FRAMES, CLIP_W, CLIP_H)]
    turn = [sc.render_frame(program, cam, TEXTURE_SEED) for cam in sc.turn_only(TURN_FRAMES, CLIP_W, CLIP_H)]
    blurred = [cv2.GaussianBlur(f, (0, 0), BLUR_SIGMA) for f in walk]
    rng = np.random.default_rng(1)
    wide = [rng.integers(0, 255, (160, 320, 3), dtype=np.uint8) for _ in range(12)]
    return {
        "walk": sc.write_clip(d / "walk.mp4", walk, CLIP_FPS),
        "blurred": sc.write_clip(d / "blurred.mp4", blurred, CLIP_FPS),
        "turn": sc.write_clip(d / "turn.mp4", turn, CLIP_FPS),
        "wide": sc.write_clip(d / "wide.mp4", wide, CLIP_FPS),
    }


@pytest.fixture(scope="module")
def runs(clips: dict[str, Path], tmp_path_factory: pytest.TempPathFactory) -> dict[str, dict[str, Any]]:
    """Pre-flight once per clip: the report, where it was written, and the wall time of the call."""
    out = tmp_path_factory.mktemp("preflight")
    res: dict[str, dict[str, Any]] = {}
    for name, path in clips.items():
        t0 = time.perf_counter()
        report = run_preflight(path, "video", CaptureSettings())
        elapsed = time.perf_counter() - t0
        json_path = out / name / "preflight.json"
        write_preflight(report, json_path)
        res[name] = {"report": report, "path": json_path, "elapsed": elapsed}
    return res


def _check(report: dict[str, Any], name: str) -> dict[str, Any]:
    return next(c for c in report["checks"] if c["name"] == name)


def _summary(report: dict[str, Any]) -> str:
    return "; ".join(f"{c['name']}={c['status']} ({c['value']})" for c in report["checks"])


def _fake_colmap(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replace ``run_colmap`` with a fake that registers every frame with one pinhole camera."""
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
        files = sorted(Path(images_dir).glob("*.jpg"))
        h, w = cv2.imread(str(files[0])).shape[:2]
        params = [float(w), float(w), w / 2, h / 2]
        cams = [Camera(p.stem, w, h, *params, np.eye(3), np.zeros(3)) for p in files]
        sm = SparseModel(
            cams,
            np.zeros((0, 3)),
            np.zeros((0, 3), np.float32),
            len(cams),
            len(cams),
            camera_model="PINHOLE",
            camera_params=params,
            model_sizes=[len(cams)],
            mean_reproj_error=0.3,
        )
        sm.save(out_dir)
        info = {"registered": len(cams), "images": len(cams), "model_sizes": [len(cams)], "mean_reproj_error": 0.3}
        (out_dir / "colmap_info.json").write_text(json.dumps(info))
        return sm

    monkeypatch.setattr(colmap, "run_colmap", fake)


def _run_stage(ws_root: Path, scene: str, cfg: dict[str, Any]) -> dict[str, Any]:
    from world2.common.budget import TimeBudget
    from world2.common.paths import Workspace
    from world2.stages import run

    return run("capture", scene, cfg, Workspace(ws_root), TimeBudget())


def _manifest(ws_root: Path, scene: str) -> dict[str, Any]:
    return json.loads((ws_root / "artifacts" / "capture" / scene / "manifest.json").read_text())


# ------------------------------------------------------------------------------------- S4-A1
def test_walk_loop_passes(runs: dict[str, dict[str, Any]]) -> None:
    run = runs["walk"]
    report = run["report"]
    warned = {c["name"] for c in report["checks"] if c["status"] == "warn"}
    assert report["status"] in ("pass", "warn"), _summary(report)
    assert warned <= {"loop", "exposure"}, f"warned on {sorted(warned)}: {_summary(report)}"
    assert run["path"].exists() and json.loads(run["path"].read_text()) == report
    assert run["elapsed"] < 120


def test_blurred_copy_fails_on_sharpness(runs: dict[str, dict[str, Any]]) -> None:
    report = runs["blurred"]["report"]
    assert report["status"] == "fail" and _check(report, "sharpness")["status"] == "fail", _summary(report)
    assert runs["blurred"]["path"].exists()


def test_two_to_one_fails_naming_360(runs: dict[str, dict[str, Any]]) -> None:
    report = runs["wide"]["report"]
    proj = _check(report, "projection")
    assert report["status"] == "fail" and proj["status"] == "fail"
    assert "equirectangular 360 footage is not supported" in proj["sentence"]
    assert runs["wide"]["path"].exists()


def test_turn_only_warns_or_fails_on_parallax(runs: dict[str, dict[str, Any]]) -> None:
    report = runs["turn"]["report"]
    parallax = _check(report, "parallax")
    assert parallax["status"] in ("warn", "fail"), _summary(report)
    if parallax["status"] == "fail":
        assert "the camera turns but does not travel" in parallax["sentence"]
    assert runs["turn"]["path"].exists()


def test_each_run_under_two_minutes(runs: dict[str, dict[str, Any]]) -> None:
    for name, run in runs.items():
        assert run["report"]["seconds"] < 120, name
        assert run["report"]["seconds"] <= run["elapsed"] + 0.001, name  # `seconds` is rounded to 1 ms


# ------------------------------------------------------------------------------------- the report
def test_insv_and_unreadable_fail_on_format(clips: dict[str, Path], tmp_path: Path) -> None:
    insv = tmp_path / "clip.INSV"
    shutil.copy(clips["wide"], insv)  # a file that opens: refused for its suffix alone
    garbage = tmp_path / "garbage.mp4"
    garbage.write_bytes(b"not a video at all")
    for path in (insv, garbage, tmp_path / "missing.mp4"):
        report = run_preflight(path, "video", CaptureSettings())
        assert report["status"] == "fail", path
        assert [c["status"] for c in report["checks"]] == ["fail"] + ["not_checked"] * 7, path
        assert report["checks"][0]["name"] == "format" and report["checks"][0]["sentence"]
    photos = run_preflight(tmp_path / "missing", "photos", CaptureSettings())
    assert photos["status"] == "fail" and photos["checks"][0]["status"] == "fail"


def test_report_lists_not_checked_items(runs: dict[str, dict[str, Any]]) -> None:
    report = runs["walk"]["report"]
    assert report["schema"] == "world2.preflight/1" and report["kind"] == "video"
    assert report["source"] == "walk.mp4"  # the file name only, never an absolute path
    assert [c["name"] for c in report["checks"]] == [
        "format",
        "projection",
        "frame_count",
        "sharpness",
        "exposure",
        "overlap",
        "parallax",
        "loop",
    ]
    for c in report["checks"]:
        assert set(c) == {"name", "status", "value", "threshold", "sentence"} and c["sentence"], c
    assert len(report["not_checked"]) == 3
    for word, sentence in zip(NOT_CHECKED_WORDS, report["not_checked"], strict=True):
        assert word in sentence.lower()


def test_projection_tolerance_is_inclusive(tmp_path: Path) -> None:
    edge = run_preflight(_noise_clip(tmp_path / "edge.mp4", 4, 204, 100), "video", CaptureSettings())
    assert _check(edge, "projection")["status"] == "fail"  # 204 / 100 = 2 × 1.02 exactly
    outside = run_preflight(_noise_clip(tmp_path / "out.mp4", 4, 208, 100), "video", CaptureSettings())
    assert _check(outside, "projection")["status"] == "pass"
    # The frame-count limits are strict: exactly 150 kept frames does not warn; exactly 80 does not fail.
    settings = CaptureSettings(min_sharpness=0.0, target_frames=1000)
    n150 = run_preflight(_noise_clip(tmp_path / "n150.mp4", 150, 32, 24), "video", settings)
    assert _check(n150, "frame_count")["value"] == 150 and _check(n150, "frame_count")["status"] == "pass"
    n80 = run_preflight(_noise_clip(tmp_path / "n80.mp4", 80, 32, 24), "video", settings)
    assert _check(n80, "frame_count")["value"] == 80 and _check(n80, "frame_count")["status"] == "warn"


def test_scene_threshold_override_merges_key_by_key(clips: dict[str, Path]) -> None:
    settings = CaptureSettings(preflight_thresholds={"frame_count": {"fail_below": 5}})
    report = run_preflight(clips["wide"], "video", settings)
    fc = _check(report, "frame_count")
    assert fc["threshold"] == {"warn_below": 150, "fail_below": 5}
    assert fc["status"] == "warn"  # 12 frames: under 150, not under 5
    assert _check(report, "sharpness")["threshold"]["fail_share_above"] == 0.40
    with pytest.raises(ValueError, match="frame_cnt"):
        run_preflight(clips["wide"], "video", CaptureSettings(preflight_thresholds={"frame_cnt": {"warn_below": 1}}))


def test_default_thresholds_match_config() -> None:
    from world2.common.config import load_yaml
    from world2.common.paths import configs_dir

    assert load_yaml(configs_dir() / "capture.yaml")["preflight_thresholds"] == DEFAULT_THRESHOLDS


# ------------------------------------------------------------------------------------- the command
def test_capture_check_exit_codes(clips: dict[str, Path], tmp_path: Path) -> None:
    from typer.testing import CliRunner

    from world2.cli import app

    root = tmp_path / "configs"
    (root / "scene").mkdir(parents=True)
    (root / "capture.yaml").write_text("preflight: enforce\n")
    scenes = {
        "walk": {"kind": "video", "path": str(clips["walk"]), "pose_source": "cameras_json"},
        "wide": {"kind": "video", "path": str(clips["wide"])},
        "room": {"kind": "simroom"},
    }
    for name, source in scenes.items():
        (root / "scene" / f"{name}.yaml").write_text(json.dumps({"capture": {"source": source}}))
    out = tmp_path / "out"
    runner = CliRunner()

    def check(scene: str) -> Any:
        return runner.invoke(app, ["capture-check", "--scene", scene, "--out", str(out), "--configs", str(root)])

    walk = check("walk")
    assert walk.exit_code == 0, walk.output
    assert json.loads((out / "walk" / "preflight.json").read_text())["status"] in ("pass", "warn")
    assert "overlap" in walk.output and "parallax" in walk.output
    wide = check("wide")
    assert wide.exit_code == 1, wide.output
    assert "equirectangular 360 footage is not supported" in wide.output
    room = check("room")
    assert room.exit_code == 2, room.output
    assert "video and photo" in room.output and not (out / "room").exists()


# ------------------------------------------------------------------------------------- the stage hook
def test_stage_enforce_stops_before_ingest(clips: dict[str, Path], tmp_path: Path) -> None:
    with pytest.raises(CaptureRejected, match="projection"):
        _run_stage(tmp_path, "s", {"source": {"kind": "video", "path": str(clips["wide"])}})
    out = tmp_path / "artifacts" / "capture" / "s"
    assert not (out / "frames").exists()
    assert json.loads((out / "preflight.json").read_text())["status"] == "fail"
    m = _manifest(tmp_path, "s")
    assert m["status"] == "failed" and m["diagnostics"]["preflight"]["status"] == "fail"


def test_stage_report_continues(clips: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_colmap(monkeypatch)
    cfg = {"source": {"kind": "video", "path": str(clips["wide"]), "min_sharpness": 0.0}, "preflight": "report"}
    metrics = _run_stage(tmp_path, "s", cfg)
    m = _manifest(tmp_path, "s")
    assert m["status"] == "done" and metrics["preflight_status"] == "fail"
    assert m["metrics"]["preflight_status"] == "fail" and m["diagnostics"]["preflight"]["status"] == "fail"
    assert metrics["n_frames"] == 12 and (tmp_path / "artifacts" / "capture" / "s" / "preflight.json").exists()


def test_supplied_poses_skip_preflight(tmp_path: Path) -> None:
    from world2.common.camera import Camera, save_cameras

    clip = _noise_clip(tmp_path / "tiny.mp4", 4, 32, 24)
    cams = tmp_path / "cameras.json"
    save_cameras(cams, [Camera(f"{i:05d}", 32, 24, 30.0, 30.0, 16.0, 12.0, np.eye(3), np.zeros(3)) for i in range(4)])
    src = {"kind": "video", "path": str(clip), "pose_source": "cameras_json", "cameras_json": str(cams)}
    metrics = _run_stage(tmp_path / "ws", "s", {"source": src})
    m = _manifest(tmp_path / "ws", "s")
    assert m["status"] == "done" and metrics["preflight_status"] == "not_checked"
    pre = m["diagnostics"]["preflight"]
    assert pre["status"] == "not_checked" and "cameras_json" in pre["reason"]
    assert m["metrics"]["preflight_status"] == "not_checked"
    assert not (tmp_path / "ws" / "artifacts" / "capture" / "s" / "preflight.json").exists()


def test_preflight_rejection_registry_record(
    clips: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "6.SLI"
    (root / CAM01).mkdir(parents=True)
    shutil.copy(clips["wide"], root / CAM01 / "clip.mp4")
    sli.scan(root)
    monkeypatch.setenv("SLI_DATA_ROOT", str(root))
    src = {"kind": "video", "capture": "clip", "pose_source": "colmap"}
    with pytest.raises(CaptureRejected):
        _run_stage(tmp_path / "ws", "s", {"source": src})
    rec = sli.read_ingests(root, "world2")
    assert len(rec) == 1 and rec[0]["status"] == "failed" and rec[0]["capture_id"] == "clip"
    params = rec[0]["params"]
    assert params["preflight_status"] == "fail" and "projection" in params["preflight_failed"]
    report = json.loads((tmp_path / "ws" / "artifacts" / "capture" / "s" / "preflight.json").read_text())
    assert params["preflight_failed"] == [c["name"] for c in report["checks"] if c["status"] == "fail"]
    assert not (tmp_path / "ws" / "artifacts" / "capture" / "s" / "frames").exists()


# ------------------------------------------------------------------------------------- robustness (task 2 review)
@pytest.fixture(scope="module")
def walk_photos(clips: dict[str, Path], tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The first 8 frames of the walk clip as a photo folder: neighbours link, and the run is fast."""
    d = tmp_path_factory.mktemp("walk_photos")
    cap = cv2.VideoCapture(str(clips["walk"]))
    for i in range(8):
        ok, frame = cap.read()
        assert ok
        cv2.imwrite(str(d / f"{i:03d}.png"), frame)
    cap.release()
    return d


def test_pair_without_fundamental_model_is_skipped(monkeypatch: pytest.MonkeyPatch) -> None:
    from world2.capture import preflight as pf

    rng = np.random.default_rng(0)
    a = rng.uniform(0, 600, (40, 2)).astype(np.float32)
    matcher = pf._Matcher([np.zeros((480, 640), np.uint8)] * 2)
    monkeypatch.setattr(matcher, "matches", lambda i, j: (a, a + 5.0))
    monkeypatch.setattr(cv2, "findFundamentalMat", lambda *args, **kw: (None, None))
    pairs = pf._pair_tests(matcher)
    assert pairs[0]["linked"] and pairs[0]["rotation"] is None  # neither a rotation nor a translation
    th = DEFAULT_THRESHOLDS["parallax"]
    assert pf._check_parallax(pairs, th)["status"] == "not_checked"
    travel = {"linked": True, "shift": 0.01, "rotation": False}
    assert pf._check_parallax([*pairs, *pairs, travel], th)["value"] == 0.0  # out of the denominator too
    assert pf._check_overlap(pairs, DEFAULT_THRESHOLDS["overlap"])["status"] == "pass"  # the pair still links


def test_analysis_error_makes_checks_not_checked(walk_photos: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from world2.capture import preflight as pf

    def boom(*args: Any, **kw: Any) -> Any:
        raise cv2.error("synthetic failure")

    monkeypatch.setattr(cv2, "findHomography", boom)
    report = run_preflight(walk_photos, "photos", CaptureSettings())
    for name in ("overlap", "parallax"):
        c = _check(report, name)
        assert c["status"] == "not_checked" and "error" in c["sentence"] and "synthetic failure" in c["sentence"], c
    assert _check(report, "loop")["status"] in ("pass", "warn")
    monkeypatch.undo()
    monkeypatch.setattr(pf._Matcher, "links", boom)
    report = run_preflight(walk_photos, "photos", CaptureSettings())
    loop = _check(report, "loop")
    assert loop["status"] == "not_checked" and "synthetic failure" in loop["sentence"], loop
    assert _check(report, "overlap")["status"] in ("pass", "warn")


def test_capture_check_source_and_config_errors_exit_2(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from typer.testing import CliRunner

    from world2.cli import app

    root = tmp_path / "configs"
    (root / "scene").mkdir(parents=True)
    clip = _noise_clip(tmp_path / "n.mp4", 4, 32, 24)
    scenes = {
        "nopath": {"source": {"kind": "video"}},
        "noroot": {"source": {"kind": "video", "capture": "clip"}},
        "badth": {"source": {"kind": "video", "path": str(clip)}, "preflight_thresholds": {"frame_cnt": {}}},
        "badkey": {"source": {"kind": "video", "path": str(clip), "camera_model": "NOPE"}},
    }
    for name, cfg in scenes.items():
        (root / "scene" / f"{name}.yaml").write_text(json.dumps({"capture": cfg}))
    monkeypatch.delenv("SLI_DATA_ROOT", raising=False)
    runner = CliRunner()
    expected = {"nopath": "give `capture`", "noroot": "SLI_DATA_ROOT", "badth": "frame_cnt", "badkey": "NOPE"}
    for name, words in expected.items():
        res = runner.invoke(
            app, ["capture-check", "--scene", name, "--out", str(tmp_path / "o"), "--configs", str(root)]
        )
        assert res.exit_code == 2, (name, res.output, res.exception)
        assert words in res.output and "Traceback" not in res.output, (name, res.output)
    assert not (tmp_path / "o").exists()
