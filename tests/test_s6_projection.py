"""S6-A1. Evidence precedes flat preflight, supplied poses, frame writes and the low-level ingest command."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import imageio_ffmpeg
import numpy as np
import pytest
from typer.testing import CliRunner

from world2.capture.settings import CaptureRejected
from world2.capture.synthetic_clip import write_clip
from world2.cli import app
from world2.common.budget import TimeBudget
from world2.common.io import sha256_file
from world2.common.paths import Workspace
from world2.stages import run

FLAT = "pinhole"
SPHERE = "equirectangular"


@pytest.mark.parametrize(
    "name,width,declared,metadata,documented,expected",
    [
        ("walk.mov", 160, "auto", None, None, FLAT),
        ("edge.mp4", 195, "auto", None, None, FLAT),
        ("edge.mp4", 196, "auto", None, None, None),
        ("edge.mp4", 204, "auto", None, None, None),
        ("edge.mp4", 205, "auto", None, None, FLAT),
        ("wide.mp4", 200, FLAT, None, FLAT, FLAT),
        ("wide.mp4", 200, "auto", FLAT, FLAT, None),
        ("wide.mp4", 200, FLAT, FLAT, None, None),
        ("sphere.MP4", 200, "auto", SPHERE, None, SPHERE),
        ("sphere.mp4", 200, SPHERE, None, SPHERE, SPHERE),
        ("sphere.mp4", 200, "auto", None, SPHERE, SPHERE),
        ("sphere.mp4", 200, SPHERE, None, None, None),
        ("sphere.mp4", 200, FLAT, SPHERE, FLAT, None),
        ("sphere.mp4", 200, FLAT, None, SPHERE, None),
        ("sphere.mp4", 200, SPHERE, FLAT, SPHERE, None),
        ("sphere.mp4", 160, "auto", SPHERE, None, None),
        ("sphere.mov", 200, SPHERE, SPHERE, None, None),
        ("raw.InSv", 200, "auto", SPHERE, None, None),
        ("other.mp4", 160, "auto", "cubemap", None, None),
        ("other.mp4", 160, "unknown", None, None, None),
    ],
)
def test_projection_matrix(
    name: str, width: int, declared: str, metadata: str | None, documented: str | None, expected: str | None
) -> None:
    from world2.capture.projection import ProjectionEvidence, ProjectionProvenance, resolve_projection

    provenance = None
    if documented:
        provenance = ProjectionProvenance(
            projection=documented, note="Fixture export settings", export_sha256="a" * 64, original_sha256="b" * 64
        )
    evidence = ProjectionEvidence(
        width=width, height=100, metadata=metadata, provenance=provenance, export_sha256="a" * 64
    )
    if expected is None:
        with pytest.raises(CaptureRejected, match="stitched.*[.]mp4" if "InSv" in name else "projection"):
            resolve_projection(Path(name), declared, evidence)
    else:
        assert resolve_projection(Path(name), declared, evidence) == expected


@pytest.fixture
def wide(tmp_path: Path) -> Path:
    rng = np.random.default_rng(9)
    return write_clip(tmp_path / "wide.mp4", [rng.integers(0, 256, (64, 128, 3), dtype=np.uint8) for _ in range(3)], 3)


def _record(path: Path, projection: str) -> dict[str, str]:
    return {
        "projection": projection,
        "note": "Synthetic export recorded by the test",
        "original_sha256": "c" * 64,
        "export_sha256": sha256_file(path),
    }


def _capture_check(root: Path, source: dict[str, Any], code: int) -> dict[str, Any]:
    configs, out = root / "configs", root / "out"
    (configs / "scene").mkdir(parents=True, exist_ok=True)
    (configs / "scene/s.yaml").write_text(json.dumps({"capture": {"source": source, "preflight": "report"}}))
    result = CliRunner().invoke(app, ["capture-check", "--scene", "s", "--out", str(out), "--configs", str(configs)])
    assert result.exit_code == code, (result.output, result.exception)
    assert not list(out.rglob("*.jpg"))
    return json.loads((out / "s/preflight.json").read_text())


def _stage(root: Path, source: dict[str, Any]) -> dict[str, Any]:
    return run("capture", "s", {"source": source, "preflight": "report"}, Workspace(root), TimeBudget())


@pytest.mark.parametrize("poses", ["colmap", "cameras_json", "colmap_dir"])
@pytest.mark.parametrize("mode", ["ambiguous", "known", "forced", "stale", "insv"])
def test_projection_precedes_flat_ingest(
    tmp_path: Path, wide: Path, poses: str, mode: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from world2.capture import preflight

    def unexpected(*args: Any, **kwargs: Any) -> None:
        pytest.fail("routed a panorama through flat image checks")

    monkeypatch.setattr(preflight, "_shrink", unexpected)
    if mode == "insv":
        wide = wide.rename(wide.with_suffix(".INSV"))
    source: dict[str, Any] = {"kind": "video", "path": str(wide), "pose_source": poses}
    if mode in ("known", "forced", "stale"):
        source["provenance"] = _record(wide, SPHERE)
        if mode == "forced":
            source["projection"] = FLAT
        if mode == "stale":
            source["provenance"]["export_sha256"] = "f" * 64
    check = _capture_check(tmp_path, source, 1)
    if mode == "known":
        assert check["projection"] == SPHERE and check["status"] == "fail"
        assert check["checks"][1]["status"] == "pass"
        assert check["checks"][2]["name"] == "view_resolution" and check["checks"][2]["value"] == 32
        assert check["checks"][2]["status"] == "fail"
    else:
        assert check["status"] == "fail"
        reason = next(c["sentence"] for c in check["checks"] if c["status"] == "fail")
        assert ("stitched" if mode == "insv" else "projection") in reason
    out = tmp_path / "artifacts/capture/s"
    with pytest.raises(CaptureRejected, match="poses|resolution" if mode == "known" else "stitched|projection"):
        _stage(tmp_path, source)
    assert not (out / "frames").exists() and not (out / "cameras.json").exists()
    assert json.loads((out / "manifest.json").read_text())["status"] == "failed"


@pytest.mark.parametrize("tag", ["projection", "GSpherical:ProjectionType"])
def test_reads_container_projection_before_accepting_flat_provenance(tmp_path: Path, wide: Path, tag: str) -> None:
    tagged = tmp_path / "tagged.mp4"
    subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-v",
            "error",
            "-i",
            str(wide),
            "-c",
            "copy",
            "-metadata",
            f"{tag}=equirectangular",
            "-movflags",
            "use_metadata_tags",
            str(tagged),
        ],
        check=True,
    )
    src = {"kind": "video", "path": str(tagged)}
    assert _capture_check(tmp_path, src, 1)["projection"] == SPHERE  # low-resolution export
    flat = dict(src, projection=FLAT, provenance=_record(tagged, FLAT))
    assert _capture_check(tmp_path, flat, 1)["status"] == "fail"
    with pytest.raises(CaptureRejected, match="projection"):
        _stage(tmp_path, flat)


def test_documented_flat_provenance_preserves_supplied_poses(tmp_path: Path, wide: Path) -> None:
    from world2.common.camera import Camera, save_cameras

    cams = tmp_path / "cameras.json"
    save_cameras(cams, [Camera(f"{i:05d}", 128, 64, 96, 96, 64, 32, np.eye(3), np.zeros(3)) for i in range(3)])
    src = dict(
        kind="video",
        path=str(wide),
        projection=FLAT,
        provenance=_record(wide, FLAT),
        pose_source="cameras_json",
        cameras_json=str(cams),
    )
    report = _capture_check(tmp_path, src, 1)  # short clip still fails the S4 frame count
    assert report["checks"][1]["status"] == "pass" and report["checks"][3]["status"] == "fail"
    metrics = _stage(tmp_path, src)
    assert metrics["n_frames"] == 3 and metrics["preflight_status"] == "not_checked"
    assert not list(tmp_path.rglob("views.json"))
    wide.write_bytes(wide.read_bytes() + b"changed")
    with pytest.raises(CaptureRejected, match=r"projection.*SHA-256"):
        _stage(tmp_path / "stale", src)


def test_single_and_pooled_ingest_reject_candidates_before_writes(tmp_path: Path, wide: Path) -> None:
    from world2.capture.ingest import ingest, ingest_clips

    out = tmp_path / "flat"
    with pytest.raises(CaptureRejected, match="projection"):
        ingest(wide, out)
    with pytest.raises(CaptureRejected, match="projection"):
        ingest_clips([wide], out)
    with pytest.raises(CaptureRejected, match="projection"):
        _stage(tmp_path, {"kind": "video", "paths": [str(wide)], "pose_source": "colmap_dir"})
    result = CliRunner().invoke(app, ["ingest", str(wide), "--out", str(out)])
    assert result.exit_code != 0 and "projection" in result.output
    assert not out.exists() and not list(tmp_path.rglob("*.jpg"))


def test_spherical_source_cannot_be_declared_as_photos(tmp_path: Path, wide: Path) -> None:
    src = {"kind": "photos", "path": str(tmp_path), "projection": SPHERE, "provenance": _record(wide, SPHERE)}
    with pytest.raises(CaptureRejected, match=r"projection.*video"):
        _stage(tmp_path, {**src, "pose_source": "cameras_json"})
    assert not list(tmp_path.rglob("frames"))


@pytest.mark.parametrize("key,value", [("note", "  "), ("export_sha256", "invalid"), ("projection", "auto")])
def test_provenance_must_be_a_documented_export(tmp_path: Path, wide: Path, key: str, value: str) -> None:
    record = _record(wide, FLAT)
    record[key] = value
    with pytest.raises(CaptureRejected, match="projection provenance"):
        _stage(tmp_path, {"kind": "video", "path": str(wide), "projection": FLAT, "provenance": record})
    assert not list(tmp_path.rglob("frames"))


def test_probe_failure_does_not_authorize_flat_processing(
    tmp_path: Path, wide: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import cv2

    def fail(*args: Any) -> None:
        raise cv2.error("decoder failed")

    monkeypatch.setattr(cv2, "VideoCapture", fail)
    check = _capture_check(tmp_path, {"kind": "video", "path": str(wide)}, 1)
    assert check["checks"][0]["status"] == "fail" and check["checks"][1]["status"] == "not_checked"
    with pytest.raises(CaptureRejected):
        _stage(tmp_path, {"kind": "video", "path": str(wide), "pose_source": "cameras_json"})
    assert not list(tmp_path.rglob("frames"))


def test_raw_clip_in_list_never_reaches_decoder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import cv2

    raw = tmp_path / "raw.insv"
    raw.write_bytes(b"dual fisheye")
    src = {"kind": "video", "paths": [str(raw)]}

    def unexpected(*args: Any) -> None:
        pytest.fail("raw .insv reached the decoder")

    monkeypatch.setattr(cv2, "VideoCapture", unexpected)
    assert "stitched" in _capture_check(tmp_path, src, 1)["checks"][0]["sentence"]
    with pytest.raises(CaptureRejected, match="stitched"):
        _stage(tmp_path, src)


def test_display_rotation_cannot_hide_an_encoded_candidate(tmp_path: Path, wide: Path) -> None:
    from world2.capture.ingest import ingest
    from world2.capture.projection import inspect_projection
    from world2.capture.settings import capture_settings

    def rotate(path: Path) -> Path:
        dest = path.with_name("rotated_" + path.name)
        subprocess.run(
            [
                imageio_ffmpeg.get_ffmpeg_exe(),
                "-v",
                "error",
                "-display_rotation:v:0",
                "90",
                "-i",
                str(path),
                "-c",
                "copy",
                str(dest),
            ],
            check=True,
        )
        return dest

    rotated = rotate(wide)
    src = dict(kind="video", path=str(rotated), pose_source="cameras_json")
    check = _capture_check(tmp_path, src, 1)
    assert check["checks"][1]["status"] == "fail"
    with pytest.raises(CaptureRejected, match="projection"):
        ingest(rotated, tmp_path / "ingest")
    with pytest.raises(CaptureRejected, match="projection"):
        _stage(tmp_path, src)
    assert not list(tmp_path.rglob("*.jpg"))

    doc = dict(src, projection=FLAT, provenance=_record(rotated, FLAT))
    assert inspect_projection(rotated, capture_settings({"source": doc}))[0] == FLAT
    # A real phone video with portrait display and 16:9 encoded dimensions stays on the flat path.
    ordinary = rotate(write_clip(tmp_path / "phone.mp4", [np.zeros((72, 128, 3), np.uint8)], 1))
    assert inspect_projection(ordinary, capture_settings({}))[0] == FLAT


def test_failed_replacement_cannot_supply_old_flat_frames(
    tmp_path: Path, wide: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from world2.common.camera import Camera, save_cameras
    from world2.stages import StageContext

    cams = tmp_path / "cameras.json"
    save_cameras(cams, [Camera(f"{i:05d}", 96, 64, 96, 96, 48, 32, np.eye(3), np.zeros(3)) for i in range(4)])
    flat = write_clip(tmp_path / "flat.mp4", [np.full((64, 96, 3), i, np.uint8) for i in range(4)], 4)
    src = dict(kind="video", path=str(flat), pose_source="cameras_json", cameras_json=str(cams), min_sharpness=0)
    ws = Workspace(tmp_path)
    assert _stage(tmp_path, src)["n_frames"] == 4
    ctx = StageContext("recon", "s", {}, ws, TimeBudget())
    folder = ctx.input("capture")
    assert folder is not None and (folder / "cameras.json").is_file()
    with pytest.raises(CaptureRejected):
        _stage(tmp_path, dict(src, path=str(wide), provenance=_record(wide, SPHERE)))
    assert json.loads((folder / "manifest.json").read_text())["status"] == "failed"
    with pytest.raises(FileNotFoundError, match="capture"):
        ctx.input("capture")
    assert ctx.input("capture", required=False) is None
    # A stale successful mount cannot silently override the failed local attempt.
    mounted = tmp_path / "mounted"
    other = mounted / "capture/s"
    other.mkdir(parents=True)
    (other / "manifest.json").write_text(json.dumps({"status": "done"}))
    monkeypatch.setenv("WORLD2_INPUT_ROOTS", str(mounted))
    with pytest.raises(FileNotFoundError, match="capture"):
        ctx.input("capture")
    assert _stage(tmp_path, src)["n_frames"] == 4 and ctx.input("capture") == folder


@pytest.mark.parametrize("stale", [False, True])
def test_rejected_sphere_keeps_registry_read_only(
    tmp_path: Path, wide: Path, monkeypatch: pytest.MonkeyPatch, stale: bool
) -> None:
    from world2.capture import sli_sources as sli

    root = tmp_path / "registry"
    clip = root / "sources/sli-data/DCIM/Camera01/clip.mp4"
    clip.parent.mkdir(parents=True)
    clip.write_bytes(wide.read_bytes())
    sli.scan(root)
    monkeypatch.setenv("SLI_DATA_ROOT", str(root))
    record = _record(clip, SPHERE)
    if stale:
        record["export_sha256"] = "a" * 64
    before = {p: sha256_file(p) for p in root.rglob("*") if p.is_file()}
    with pytest.raises(CaptureRejected):
        _stage(tmp_path, dict(kind="video", capture="clip", projection="auto", provenance=record))
    assert json.loads((tmp_path / "artifacts/capture/s/manifest.json").read_text())["status"] == "failed"
    assert {p: sha256_file(p) for p in root.rglob("*") if p.is_file()} == before
