"""Several clips of one place (S4 §6.1, §6.2, §6.4): the `paths` source, its ingest and the pooled pre-flight.

Clips are ray-cast from the SimRoom program (`world2.capture.synthetic_clip`) and written under pytest's
temporary directories; nothing here needs a GPU, a download or pycolmap.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from world2.capture import preflight
from world2.capture import synthetic_clip as sc
from world2.capture.ingest import check_clip_sizes, ingest, ingest_clips
from world2.capture.preflight import CHECKS, MULTI_CHECKS, failed_checks, run_preflight
from world2.capture.settings import CaptureSettings
from world2.capture.source import resolve_capture_sources

TEXTURE_SEED = 3
OTHER_SEED = 11  # a different texture on the same geometry: a place the two loops do not share
CLIP_FPS = 2.0
CLIP_W, CLIP_H = 256, 192
LOOP_FRAMES = 96
SMALL_FRAMES, SMALL_W, SMALL_H = 24, 160, 120
# Fixture value (plan rulings 9, 24): stride 4 on two 96-frame loops keeps the recorder and one-clip runs short.
FAST_TARGET = 48
BLUR_SIGMA = 4.0  # as in test_preflight: every blurred frame measures under 10, far below min_sharpness 20
SOFT_TAIL = range(90, 96)  # the last 3 s of the first clip: 45.0 s to its end, 48.0 s
SOFT_HEAD = range(0, 6)  # the first 3 s of the second clip: 0.0 s to 3.0 s
SOFT_BLOCK = range(40, 56)  # 20.0 s to 28.0 s of the second clip, 8.0 s: the longest
SPACING = 1 / CLIP_FPS  # stride 1 on two 96-frame clips at target_frames 192: 0.5 s


# ------------------------------------------------------------------------------------- fixtures
def _render(cams: list[Any], seed: int = TEXTURE_SEED) -> list[np.ndarray]:
    from world2.capture.synthetic import simroom_program

    program = simroom_program()
    return [sc.render_frame(program, cam, seed) for cam in cams]


def _soften(frames: list[np.ndarray], soft: set[int]) -> list[np.ndarray]:
    """The frames with those in ``soft`` blurred under ``min_sharpness`` (sigma 4, as in test_preflight)."""
    return [cv2.GaussianBlur(f, (0, 0), BLUR_SIGMA) if i in soft else f for i, f in enumerate(frames)]


@pytest.fixture(scope="module")
def clips(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    d = tmp_path_factory.mktemp("clips")
    loop = sc.walk_loop(LOOP_FRAMES, CLIP_W, CLIP_H)
    inner = sc.walk_loop(LOOP_FRAMES, CLIP_W, CLIP_H, radius=(1.2, 0.9), target=(0.0, 0.0, 0.6))
    loop_frames, inner_frames = _render(loop), _render(inner)
    return {
        "walk_a": sc.write_clip(d / "walk_a.mp4", loop_frames, CLIP_FPS),
        "walk_b": sc.write_clip(d / "walk_b.mp4", inner_frames, CLIP_FPS),
        "other": sc.write_clip(d / "other.mp4", _render(loop, OTHER_SEED), CLIP_FPS),
        "small": sc.write_clip(d / "small.mp4", _render(sc.walk_loop(SMALL_FRAMES, SMALL_W, SMALL_H)), CLIP_FPS),
        "soft_tail": sc.write_clip(d / "soft_tail.mp4", _soften(loop_frames, set(SOFT_TAIL)), CLIP_FPS),
        "soft_block": sc.write_clip(
            d / "soft_block.mp4", _soften(inner_frames, set(SOFT_HEAD) | set(SOFT_BLOCK)), CLIP_FPS
        ),
    }


@pytest.fixture(scope="module")
def reports(clips: dict[str, Path]) -> dict[str, dict[str, Any]]:
    """Each pre-flight run once: two loops of one place, one loop alone, a loop with an unrelated clip."""
    a, b = clips["walk_a"], clips["walk_b"]
    return {
        "two": run_preflight([a, b], "video", CaptureSettings(target_frames=2 * LOOP_FRAMES)),
        "single": run_preflight(a, "video", CaptureSettings(target_frames=LOOP_FRAMES)),
        "one": run_preflight([a], "video", CaptureSettings(target_frames=LOOP_FRAMES)),
        "other": run_preflight([a, clips["other"]], "video", CaptureSettings(target_frames=LOOP_FRAMES)),
    }


def _check(report: dict[str, Any], name: str) -> dict[str, Any]:
    return next(c for c in report["checks"] if c["name"] == name)


def _summary(report: dict[str, Any]) -> str:
    return "; ".join(f"{c['name']}={c['status']} ({c['value']})" for c in report["checks"])


def _grey_frames(path: Path, stride: int) -> list[np.ndarray]:
    """Every ``stride``-th frame of a clip in grey, read directly with cv2."""
    cap = cv2.VideoCapture(str(path))
    out: list[np.ndarray] = []
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % stride == 0:
            out.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        idx += 1
    cap.release()
    return out


# ------------------------------------------------------------------------------------- the source
def test_resolve_sources_exactly_one_of() -> None:
    clash = [
        {"kind": "video", "path": "a.mp4", "paths": ["b.mp4"]},
        {"kind": "video", "capture": "clip", "paths": ["b.mp4"]},
        {"kind": "video"},
    ]
    for src in clash:
        with pytest.raises(ValueError) as err:
            resolve_capture_sources(src)
        assert all(f"`{k}`" in str(err.value) for k in ("capture", "path", "paths")), (src, str(err.value))
    bad = [
        {"kind": "video", "paths": []},
        {"kind": "video", "paths": "a.mp4"},
        {"kind": "video", "paths": [1]},
        {"kind": "video", "paths": ["a.mp4", "b.mp4", "a.mp4"]},
        {"kind": "photos", "paths": ["a", "b"]},
    ]
    for src in bad:
        with pytest.raises(ValueError, match="paths"):
            resolve_capture_sources(src)
    assert resolve_capture_sources({"kind": "video", "paths": ["b.mp4", "a.mp4"]}) == (
        [Path("b.mp4"), Path("a.mp4")],
        None,
    )
    assert resolve_capture_sources({"kind": "video", "path": "a.mp4"}) == ([Path("a.mp4")], None)


# ------------------------------------------------------------------------------------- ingest
@pytest.mark.slow
def test_ingest_clips_shared_stride_and_names(clips: dict[str, Path], tmp_path: Path) -> None:
    short = sc.write_clip(tmp_path / "short.mp4", _render(sc.walk_loop(24, CLIP_W, CLIP_H)), CLIP_FPS)
    meta = ingest_clips([clips["walk_a"], short], tmp_path / "frames", target_frames=30, min_sharpness=0.0)
    assert meta["stride"] == 4 and meta["total_frames"] == 120 and meta["kind"] == "video"
    assert meta["source"] == [str(clips["walk_a"]), str(short)] and meta["fps"] == pytest.approx(CLIP_FPS)
    assert [c["n_frames"] for c in meta["clips"]] == [24, 6]
    assert meta["names"] == meta["clips"][0]["names"] + meta["clips"][1]["names"]
    assert meta["names"] == [f"{k:05d}" for k in range(30)] and meta["n_frames"] == 30
    assert all((tmp_path / "frames" / "images" / f"{n}.jpg").exists() for n in meta["names"])
    keys = {"path", "name", "sha256", "total_frames", "fps", "rotation_deg", "decoded_size", "n_frames", "names"}
    for clip, path in zip(meta["clips"], [clips["walk_a"], short], strict=True):
        assert set(clip) == keys and clip["name"] == path.name and clip["path"] == str(path)
        assert clip["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
        assert clip["decoded_size"] == [CLIP_W, CLIP_H] and clip["rotation_deg"] == 0
    assert [c["total_frames"] for c in meta["clips"]] == [96, 24]
    assert json.loads((tmp_path / "frames" / "meta.json").read_text()) == meta


@pytest.mark.slow
def test_ingest_single_source_unchanged(clips: dict[str, Path], tmp_path: Path) -> None:
    meta = ingest(clips["walk_a"], tmp_path / "frames", target_frames=24, min_sharpness=0.0)
    assert list(meta) == ["source", "max_side", "kind", "fps", "stride", "total_frames", "n_frames", "names"]
    assert meta["source"] == str(clips["walk_a"]) and meta["stride"] == 4 and meta["n_frames"] == 24


@pytest.mark.slow
def test_check_clip_sizes(clips: dict[str, Path]) -> None:
    assert check_clip_sizes([clips["walk_a"], clips["walk_b"]]) is None
    with pytest.raises(ValueError) as err:
        check_clip_sizes([clips["walk_a"], clips["small"]])
    msg = str(err.value)
    assert "walk_a.mp4" in msg and "small.mp4" in msg and f"{CLIP_W}x{CLIP_H}" in msg and "160x120" in msg
    assert "resolution" in msg and "orientation" in msg
    check_clip_sizes([clips["walk_a"], clips["walk_a"].with_name("missing.mp4")])


# ------------------------------------------------------------------------------------- pooled pre-flight
@pytest.mark.slow
def test_preflight_two_loops_join(reports: dict[str, dict[str, Any]]) -> None:
    report = reports["two"]
    assert [c["name"] for c in report["checks"]] == list(MULTI_CHECKS), _summary(report)
    join = _check(report, "join")
    assert join["status"] == "pass", _summary(report)
    assert join["value"] == {"links": [["walk_a.mp4", "walk_b.mp4"]], "unjoined": []}
    fc = _check(report, "frame_count")
    assert fc["value"] == sum(c["kept"] for c in report["clips"]) and fc["status"] == "pass", fc
    assert _check(reports["single"], "frame_count")["status"] == "warn"  # one loop alone: under 150 frames
    assert report["source"] == "walk_a.mp4, walk_b.mp4" and len(report["clips"]) == 2
    assert report["status"] != "fail", _summary(report)
    keys = {"name", "duration_s", "frames", "sampled", "kept", "blurred_share", "loop"}
    assert all(set(c) == keys for c in report["clips"])
    assert [c["frames"] for c in report["clips"]] == [LOOP_FRAMES, LOOP_FRAMES]
    assert _check(report, "format")["value"] == pytest.approx(sum(c["duration_s"] for c in report["clips"]))


@pytest.mark.slow
def test_preflight_join_warns_on_unrelated_clip(reports: dict[str, dict[str, Any]]) -> None:
    report = reports["other"]
    join = _check(report, "join")
    assert join["status"] == "warn", _summary(report)
    assert join["value"]["unjoined"] == ["other.mp4"] and "other.mp4" in join["sentence"]
    assert "join" not in failed_checks(report) and report["status"] != "fail", _summary(report)


def _noise_clip(path: Path, n: int, w: int, h: int, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    return sc.write_clip(path, [rng.integers(0, 255, (h, w, 3), dtype=np.uint8) for _ in range(n)], 10.0)


@pytest.mark.slow
def test_pooled_orientation(reports: dict[str, dict[str, Any]], tmp_path: Path) -> None:
    two = _check(reports["two"], "orientation")
    assert two["status"] == "pass" and two["value"] == [[CLIP_W, CLIP_H], [CLIP_W, CLIP_H]], two
    tall = [_noise_clip(tmp_path / f"tall_{k}.mp4", 4, 96, 160, seed) for k, seed in (("a", 0), ("b", 1))]
    pooled = _check(run_preflight(tall, "video", CaptureSettings()), "orientation")
    assert pooled["status"] == "warn" and pooled["value"] == [[96, 160], [96, 160]], pooled
    assert "tall_a.mp4" in pooled["sentence"] and "tall_b.mp4" in pooled["sentence"]
    # run_preflight itself accepts clips of different sizes (the size check is the command's and the stage's).
    wide = _noise_clip(tmp_path / "wide.mp4", 4, 160, 96, 2)
    mixed = _check(run_preflight([wide, tall[0]], "video", CaptureSettings()), "orientation")
    assert mixed["status"] == "warn" and mixed["value"] == [[160, 96], [96, 160]], mixed
    assert "tall_a.mp4" in mixed["sentence"] and "wide.mp4" not in mixed["sentence"]


@pytest.mark.slow
def test_pair_tests_stay_inside_a_clip(clips: dict[str, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[list[np.ndarray]] = []
    original = preflight._pair_tests

    def recorder(m: Any) -> list[dict[str, Any]]:
        calls.append(list(m.grey))
        return original(m)

    monkeypatch.setattr(preflight, "_pair_tests", recorder)
    settings = CaptureSettings(target_frames=FAST_TARGET, min_sharpness=0.0)
    run_preflight([clips["walk_a"], clips["walk_b"]], "video", settings)
    stride = 2 * LOOP_FRAMES // FAST_TARGET
    assert len(calls) == 2
    for got, name in zip(calls, ("walk_a", "walk_b"), strict=True):
        want = _grey_frames(clips[name], stride)
        assert len(got) == len(want) == LOOP_FRAMES // stride
        assert all(np.array_equal(g, w) for g, w in zip(got, want, strict=True)), name


@pytest.mark.slow
def test_single_clip_report_unchanged(reports: dict[str, dict[str, Any]]) -> None:
    report = reports["single"]
    assert [c["name"] for c in report["checks"]] == list(CHECKS)
    assert "clips" not in report and report["source"] == "walk_a.mp4"


@pytest.mark.slow
def test_one_element_paths(reports: dict[str, dict[str, Any]]) -> None:
    report, single = reports["one"], reports["single"]
    assert [c["name"] for c in report["checks"]] == list(MULTI_CHECKS) and len(report["checks"]) == 11
    assert _check(report, "join")["status"] == "not_checked" and len(report["clips"]) == 1
    # Pooling one clip gives that clip's own figures.
    for name in CHECKS:
        assert _check(report, name)["status"] == _check(single, name)["status"], name
    for name in ("frame_count", "sharpness", "soft_run", "exposure", "overlap", "parallax"):
        assert _check(report, name)["value"] == _check(single, name)["value"], name


@pytest.mark.slow
def test_soft_run_names_its_clip_and_takes_the_longest(
    clips: dict[str, Path], reports: dict[str, dict[str, Any]]
) -> None:
    tail, block = clips["soft_tail"], clips["soft_block"]
    report = run_preflight([tail, block], "video", CaptureSettings(target_frames=2 * LOOP_FRAMES))
    soft = _check(report, "soft_run")
    assert soft["status"] == "warn", _summary(report)
    # The soft tail of the first clip and the soft head of the second are two runs, each timed from its clip's start.
    want = [("soft_tail.mp4", 45.0, 48.0), ("soft_block.mp4", 0.0, 3.0), ("soft_block.mp4", 20.0, 28.0)]
    runs = report["soft_runs"]
    assert [r["clip"] for r in runs] == [w[0] for w in want], runs
    for run, (_, start, end) in zip(runs, want, strict=True):
        assert run["start_s"] == pytest.approx(start, abs=SPACING) and run["end_s"] == pytest.approx(end, abs=SPACING)
        assert run["seconds"] == pytest.approx(end - start, abs=2 * SPACING), run
    assert soft["value"] == max(r["seconds"] for r in runs) == runs[2]["seconds"]
    assert soft["value"] == pytest.approx(8.0, abs=SPACING)
    assert soft["sentence"].startswith("soft_block.mp4 has no sharp frame for "), soft["sentence"]
    assert ", and 2 more stretches run over 2 s; COLMAP can lose the walk there" in soft["sentence"]
    assert reports["two"]["soft_runs"] == [] and _check(reports["two"], "soft_run")["value"] == 0.0


# ------------------------------------------------------------------------------------- the command
@pytest.mark.slow
def test_capture_check_multi_exit_codes(clips: dict[str, Path], tmp_path: Path) -> None:
    from typer.testing import CliRunner

    from world2.cli import app

    root = tmp_path / "configs"
    (root / "scene").mkdir(parents=True)
    (root / "capture.yaml").write_text("preflight: enforce\n")
    a, b = str(clips["walk_a"]), str(clips["walk_b"])
    scenes = {
        "sizes": {"kind": "video", "paths": [a, str(clips["small"])]},
        "both": {"kind": "video", "path": a, "paths": [b]},
        "two": {"kind": "video", "paths": [a, b], "target_frames": LOOP_FRAMES},
    }
    for name, source in scenes.items():
        (root / "scene" / f"{name}.yaml").write_text(json.dumps({"capture": {"source": source}}))
    out = tmp_path / "out"
    runner = CliRunner()

    def check(scene: str) -> Any:
        return runner.invoke(app, ["capture-check", "--scene", scene, "--out", str(out), "--configs", str(root)])

    sizes = check("sizes")
    assert sizes.exit_code == 2, sizes.output
    assert "160x120" in sizes.output and "Traceback" not in sizes.output and not (out / "sizes").exists()
    both = check("both")
    assert both.exit_code == 2, both.output
    assert "`paths`" in both.output and not (out / "both").exists()
    two = check("two")
    assert two.exit_code == 0, two.output
    assert len(json.loads((out / "two" / "preflight.json").read_text())["checks"]) == 11
    lines = two.output.splitlines()
    clip_lines = [i for i, line in enumerate(lines) if "walk_a.mp4" in line or "walk_b.mp4" in line]
    first_check = next(i for i, line in enumerate(lines) if line.strip().startswith("format"))
    assert len(clip_lines) >= 2 and max(clip_lines[:2]) < first_check, two.output
