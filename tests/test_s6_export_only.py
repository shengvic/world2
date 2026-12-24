"""A local MP4-only solve must stay separate from reviewed S6 captures."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any

import cv2
import imageio_ffmpeg
import pytest
from child_process import run_in_child
from s6_walk import walk_config
from typer.testing import CliRunner

from world2.capture.settings import CaptureRejected
from world2.cli import app
from world2.common.io import load_json, save_json, sha256_file
from world2.common.paths import Workspace

CANARY = "private-mp4-canary"


def _tagged(tmp_path: Path, width: int) -> tuple[Path, dict[str, Any]]:
    raw = tmp_path / "untagged.mp4"
    layout = walk_config(raw, width=width)["source"]["views"]
    clip = tmp_path / f"{CANARY}.mp4"
    subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-v",
            "error",
            "-i",
            str(raw),
            "-c",
            "copy",
            "-metadata",
            "projection=equirectangular",
            "-movflags",
            "use_metadata_tags",
            str(clip),
        ],
        check=True,
    )
    return clip, layout


def _check_manifest(ws: Workspace, digest: str, status: str) -> dict[str, Any]:
    cap = ws.stage_dir("capture", "export_only", create=False)
    assert list(ws.artifacts.iterdir()) == [cap.parent]
    assert list(cap.parent.iterdir()) == [cap]
    assert not list(ws.root.rglob("*.mp4"))
    for path in ws.root.rglob("*.json"):
        assert CANARY not in path.read_text()
    record = load_json(cap / "manifest.json")
    assert record["status"] == status and not record["inputs"]
    cfg = record["config"]
    assert cfg["experiment"] == {
        "mode": "export_only",
        "acceptance_eligible": False,
        "original_sha256": None,
        "export_sha256": digest,
    }
    assert not {"path", "capture", "paths", "provenance"} & cfg["source"].keys()
    assert cfg["source"]["target_frames"] == 30
    assert cfg["preflight"] == "enforce" and cfg["min_registered_frac"] == 0.9
    return record


def test_cli_checks_full_digest_before_decode(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    clip = tmp_path / f"{CANARY}.mp4"
    clip.write_bytes(b"replaced")
    work = tmp_path / "private"
    monkeypatch.setattr(cv2, "VideoCapture", lambda *_: pytest.fail("decoder opened"))
    for digest in ("abc", "0" * 64, sha256_file(clip) + "\n"):
        result = CliRunner().invoke(
            app,
            [
                "rehearse-export-only",
                "--mp4",
                str(clip),
                "--export-sha256",
                digest,
                "--panoramas",
                "30",
                "--out",
                str(work),
            ],
        )
        assert result.exit_code != 0 and "SHA-256" in result.output
        assert CANARY not in result.output and not work.exists()


def test_local_fresh_private_workspace_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from world2.stages import rehearse_export_only

    clip = tmp_path / f"{CANARY}.mp4"
    clip.write_bytes(b"test")
    alias = tmp_path / "link.mp4"
    alias.symlink_to(clip)
    raw = tmp_path / "raw.insv"
    raw.write_bytes(clip.read_bytes())
    digest = sha256_file(clip)
    ws = Workspace(tmp_path / "work")
    monkeypatch.setattr(cv2, "VideoCapture", lambda *_: pytest.fail("decoder opened"))
    for invalid in (alias, raw, tmp_path, tmp_path / "missing.mp4"):
        with pytest.raises(CaptureRejected, match="MP4"):
            rehearse_export_only(invalid, digest, ws)
    with pytest.raises(CaptureRejected, match="panoramas"):
        rehearse_export_only(clip, digest, ws, target_frames=1)
    with monkeypatch.context() as patch:
        patch.setattr("world2.common.paths.is_kaggle", lambda: True)
        with pytest.raises(CaptureRejected, match="local"):
            rehearse_export_only(clip, digest, ws)
    assert not ws.root.exists()
    ws.root.mkdir()
    sentinel = ws.root / "existing"
    sentinel.write_text("keep")
    with pytest.raises(CaptureRejected, match="new"):
        rehearse_export_only(clip, digest, ws)
    assert sentinel.read_text() == "keep" and not ws.artifacts.exists()


def test_requires_tag_and_quality_checks(tmp_path: Path) -> None:
    from world2.capture.views import export_views
    from world2.stages import rehearse_export_only

    tagged, _ = _tagged(tmp_path, 320)
    for clip in (tmp_path / "untagged.mp4", tagged):
        ws = Workspace(tmp_path / clip.stem)
        with pytest.raises(CaptureRejected):
            rehearse_export_only(clip, sha256_file(clip), ws)
        record = _check_manifest(ws, sha256_file(clip), "failed")
        report = record["diagnostics"]["preflight"]
        assert report["status"] == "fail"
        assert report["projection"] == ("equirectangular" if clip == tagged else "unresolved")
        assert not (ws.stage_dir("capture", "export_only") / "frames").exists()
    # Copying the experiment marker into a normal scene must never opt it in.
    cfg = record["config"]
    cfg["source"]["path"] = str(tagged)
    with pytest.raises(CaptureRejected, match="provenance"):
        export_views(cfg, tmp_path / "ordinary")


def test_recheck_neutral_snapshot_before_decode(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from world2.stages import rehearse_export_only

    clip = tmp_path / f"{CANARY}.mp4"
    clip.write_bytes(b"reviewed")
    monkeypatch.setattr(shutil, "copyfile", lambda src, dst: dst.write_bytes(b"changed"))
    monkeypatch.setattr(cv2, "VideoCapture", lambda *_: pytest.fail("decoder opened"))
    ws = Workspace(tmp_path / "work")
    with pytest.raises(CaptureRejected, match="SHA-256"):
        rehearse_export_only(clip, sha256_file(clip), ws)
    assert not ws.artifacts.exists()


def test_experiment_cannot_resolve_as_local_or_mounted_input(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from world2.kaggle.artifacts import find_input

    ws = Workspace(tmp_path / "work")
    mounted = tmp_path / "mounted"
    monkeypatch.setenv("WORLD2_INPUT_ROOTS", str(mounted))
    capture = Path("capture/scene/manifest.json")
    marker = {"mode": "export_only", "acceptance_eligible": False}
    for record in ({"metrics": marker}, {"config": {"experiment": marker}}):
        save_json(mounted / capture, {"status": "done", **record})
        assert find_input("capture", "scene", ws, require_done=True) is None
    # An older, ordinary mount must not silently stand in for a local experiment.
    save_json(mounted / capture, {"status": "done"})
    assert find_input("capture", "scene", ws) == mounted / capture.parent
    save_json(ws.artifacts / capture, {"status": "done", "config": {"experiment": marker}})
    assert find_input("capture", "scene", ws) is None


@pytest.mark.slow
def test_export_only_no_model_keeps_diagnostics_but_no_crops(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from world2.capture import colmap
    from world2.capture.panorama import ViewLayout
    from world2.stages import rehearse_export_only

    clip, layout = _tagged(tmp_path, 2560)
    digest = sha256_file(clip)
    ws = Workspace(tmp_path / "private")

    def no_model(*args: Any, **kwargs: Any) -> None:
        assert kwargs["experimental_export_sha256"] == digest
        assert kwargs["min_registered_frac"] == 0.9
        raise colmap.ColmapNoModel("No translation")

    monkeypatch.setattr(colmap, "run_colmap", no_model)
    with pytest.raises(CaptureRejected, match="translation"):
        rehearse_export_only(clip, digest, ws, views=ViewLayout(**layout))
    failed = _check_manifest(ws, digest, "failed")
    diag = failed["diagnostics"]
    assert diag["extraction"]["sampled_panoramas"] == diag["registration"]["n_ingested"] == 8
    assert diag["registration"]["n_registered"] == 0 and not diag["registration"]["passed"]
    assert {p.name for p in ws.stage_dir("capture", "export_only").iterdir()} == {"manifest.json", "preflight.json"}


@pytest.mark.slow
def test_export_only_real_solve_is_not_a_pipeline_input(tmp_path: Path) -> None:
    from world2.capture.views import ViewIndex, capture_views, read_views, split_views
    from world2.kaggle.artifacts import find_input

    clip, layout = _tagged(tmp_path, 2560)
    digest = sha256_file(clip)
    ws = Workspace(tmp_path / "private")
    result = run_in_child(
        """
        def main(args):
            from pathlib import Path
            from world2.capture.panorama import ViewLayout
            from world2.common.paths import Workspace
            from world2.stages import rehearse_export_only

            path, digest, work, layout = args
            return rehearse_export_only(Path(path), digest, Workspace(Path(work)), views=ViewLayout(**layout))
        """,
        [str(clip), digest, str(ws.root), layout],
        timeout=240,
    )
    assert result["registered_panoramas"] == result["sampled_panoramas"] == 8
    assert result["acceptance_eligible"] is False and result["mode"] == "export_only"
    record = _check_manifest(ws, digest, "done")
    assert record["metrics"] == result
    assert ws.root.stat().st_mode & 0o077 == 0
    cap = ws.stage_dir("capture", "export_only")
    assert find_input("capture", "export_only", ws) is None
    assert find_input("capture", "export_only", ws, require_done=True) is None
    path = cap / "views.json"
    with pytest.raises(ValueError, match="experimental"):
        capture_views(cap)
    with pytest.raises(ValueError, match="experimental"):
        read_views(path)
    with pytest.raises(ValueError, match="SHA-256"):
        read_views(path, experimental_export_sha256="0" * 64)
    index = read_views(path, export=clip, experimental_export_sha256=digest)
    assert index.schema_version == "world2.experimental-views/1"
    assert index.source.original_sha256 is None and index.source.export_sha256 == digest
    assert record["diagnostics"]["extraction"]["views"] == len(index.frames)
    with pytest.raises(ValueError, match="experimental"):
        split_views(index)
    raw = load_json(path)
    with pytest.raises(ValueError):
        ViewIndex.model_validate(dict(raw, schema="world2.views/1"))
    raw["source"]["original_sha256"] = digest
    with pytest.raises(ValueError):
        ViewIndex.model_validate(raw)
