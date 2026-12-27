"""A local MP4-only solve must stay separate from reviewed S6 captures."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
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
    # The staged copy and its folder are gone once the run has ended, whatever the outcome.
    assert list(ws.root.iterdir()) == [ws.artifacts]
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


def test_cli_names_only_the_type_of_an_unexpected_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    clip = tmp_path / f"{CANARY}.mp4"
    clip.write_bytes(b"reviewed")
    digest = sha256_file(clip)
    work = tmp_path / "private"

    def unexpected(*_: Any, **__: Any) -> None:
        raise KeyError(CANARY)  # a type no stage code translates, carrying private text

    monkeypatch.setattr("world2.capture.preflight.run_preflight", unexpected)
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
    assert result.exit_code == 2, repr(result.exception)
    assert "Export-only rehearsal failed (KeyError). Check the private workspace." in result.output
    assert CANARY not in result.output
    # The private record keeps the same type and nothing of the message.
    assert _check_manifest(Workspace(work), digest, "failed")["metrics"] == {"error": "KeyError"}


def test_cli_first_record_that_cannot_be_written_leaves_the_workspace_free_for_a_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clip = tmp_path / f"{CANARY}.mp4"
    clip.write_bytes(b"reviewed")
    digest = sha256_file(clip)
    work = tmp_path / "private"
    command = ["rehearse-export-only", "--mp4", str(clip), "--export-sha256", digest, "--out", str(work)]
    replace = os.replace

    def full(src: Any, dst: Any) -> None:
        # The volume fills up as the first stage record is put in place.
        if Path(dst).name == "manifest.json":
            raise OSError(28, "No space left on device", str(dst))
        replace(src, dst)

    with monkeypatch.context() as volume:
        volume.setattr(os, "replace", full)
        first = CliRunner().invoke(app, command)
    assert first.exit_code == 2, repr(first.exception)
    assert "Export-only rehearsal failed (OSError). Check the private workspace." in first.output
    assert CANARY not in first.output and str(tmp_path) not in first.output
    # Nothing was recorded, so no folder is left behind.
    assert not work.exists()

    # With space again, the same path starts afresh and records its own outcome.
    second = CliRunner().invoke(app, command)
    assert "Choose a new private workspace" not in second.output
    _check_manifest(Workspace(work), digest, "failed")


def test_cli_quality_rejection_names_the_check_without_the_workspace_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from world2.capture import preflight

    clip, _ = _tagged(tmp_path, 320)
    digest = sha256_file(clip)
    work = tmp_path / "private"

    def soft_level_views(path: Path, width: int, settings: Any, th: dict[str, Any]) -> list[dict[str, Any]]:
        # Sharp panoramas whose level views are soft: the one failed check that leaves the walk itself usable.
        return [preflight._check_sharpness(0.45, settings.min_sharpness, th["sharpness"])]

    monkeypatch.setattr(preflight, "_spherical_checks", soft_level_views)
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
    assert result.exit_code == 1, repr(result.exception)
    assert "Export-only rehearsal rejected. pre-flight failed on sharpness" in result.output
    assert "45% of sampled frames are blurred (sharpness under 20)" in result.output
    # The reason points into the workspace without saying where it is, and offers no setting this command lacks.
    assert "see artifacts/capture/export_only/preflight.json in the private workspace" in result.output
    assert str(tmp_path) not in result.output and "capture.preflight" not in result.output
    assert CANARY not in result.output
    record = _check_manifest(Workspace(work), digest, "failed")
    assert record["metrics"] == {"error": "CaptureRejected"}
    assert record["diagnostics"]["preflight"]["status"] == "fail"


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
    staged: list[Path] = []

    def replaced(src: Path, dst: Path) -> None:
        staged.append(dst)
        dst.write_bytes(b"changed")

    monkeypatch.setattr(shutil, "copyfile", replaced)
    monkeypatch.setattr(cv2, "VideoCapture", lambda *_: pytest.fail("decoder opened"))
    ws = Workspace(tmp_path / "work")
    with pytest.raises(CaptureRejected, match="SHA-256"):
        rehearse_export_only(clip, sha256_file(clip), ws)
    # The neutral copy is made inside the private workspace, never in shared temporary storage.
    assert [dst.name for dst in staged] == ["export.mp4"] and ws.root in staged[0].parents
    assert not ws.root.exists()


def test_failed_staging_leaves_the_workspace_free_for_a_retry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from world2.stages import rehearse_export_only

    clip = tmp_path / f"{CANARY}.mp4"
    clip.write_bytes(b"reviewed")
    digest = sha256_file(clip)

    def full(src: Path, dst: Path) -> None:
        raise OSError(28, "No space left on device", str(dst))

    monkeypatch.setattr(shutil, "copyfile", full)
    monkeypatch.setattr(cv2, "VideoCapture", lambda *_: pytest.fail("decoder opened"))
    ws = Workspace(tmp_path / "parent" / "work")
    with pytest.raises(CaptureRejected, match="Cannot stage") as rejected:
        rehearse_export_only(clip, digest, ws)
    assert CANARY not in str(rejected.value) and str(tmp_path) not in str(rejected.value)
    assert not ws.root.exists()
    # The same path is judged on the export again, not refused as a used workspace.
    monkeypatch.setattr(shutil, "copyfile", lambda src, dst: dst.write_bytes(b"changed"))
    with pytest.raises(CaptureRejected, match="SHA-256"):
        rehearse_export_only(clip, digest, ws)
    assert not ws.root.exists()


def test_interrupt_removes_the_staged_copy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from world2.stages import rehearse_export_only

    clip = tmp_path / f"{CANARY}.mp4"
    clip.write_bytes(b"reviewed")
    digest = sha256_file(clip)
    ws = Workspace(tmp_path / "private")
    staged: list[Path] = []

    def interrupted(*_: Any, **__: Any) -> None:
        staged.extend(ws.root.rglob("export.mp4"))
        raise KeyboardInterrupt

    monkeypatch.setattr("world2.capture.preflight.run_preflight", interrupted)
    with pytest.raises(KeyboardInterrupt):
        rehearse_export_only(clip, digest, ws)
    assert len(staged) == 1  # the copy was in the workspace when the interrupt arrived
    # The record stays at running, and no copy or staging folder is left beside it.
    _check_manifest(ws, digest, "running")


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


WRONG_TYPES = pytest.mark.parametrize("damaged", ["text", ["mode", "export_only"], 7])


@WRONG_TYPES
def test_input_lookup_reads_past_a_manifest_part_of_the_wrong_type(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damaged: Any
) -> None:
    from world2.kaggle.artifacts import find_input

    monkeypatch.delenv("WORLD2_INPUT_ROOTS", raising=False)
    ws = Workspace(tmp_path / "work")
    capture = Path("capture/scene/manifest.json")
    marker = {"mode": "export_only", "acceptance_eligible": False}
    # The marker check judges only a well-formed marker, so an ordinary capture resolves as it did before.
    for record in ({"config": damaged}, {"metrics": damaged}, {"config": {"experiment": damaged}}):
        save_json(ws.artifacts / capture, {"status": "done", **record})
        assert find_input("capture", "scene", ws, require_done=True) == ws.artifacts / capture.parent
    # A damaged part never hides the marker kept in the other part.
    for record in ({"config": damaged, "metrics": marker}, {"metrics": damaged, "config": {"experiment": marker}}):
        save_json(ws.artifacts / capture, {"status": "done", **record})
        assert find_input("capture", "scene", ws, require_done=True) is None


@WRONG_TYPES
def test_view_lookup_reads_past_an_experiment_entry_of_the_wrong_type(tmp_path: Path, damaged: Any) -> None:
    from world2.capture.views import capture_views

    save_json(tmp_path / "manifest.json", {"status": "done", "config": {"experiment": damaged}})
    assert capture_views(tmp_path) is None  # a flat capture with no view index, as before


def test_solver_inputs_of_an_experiment_stay_in_its_private_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from world2.capture.colmap import _feature_inputs
    from world2.capture.views import export_views

    clip, _ = _tagged(tmp_path, 320)
    digest = sha256_file(clip)
    source = {"kind": "video", "path": str(clip), "projection": "equirectangular", "views": {"size": 32}}
    cap = tmp_path / "private" / "capture"
    index = export_views(
        {"source": {**source, "target_frames": 2, "min_sharpness": 0.0}}, cap, experimental_export_sha256=digest
    )
    shared = tmp_path / "shared"
    shared.mkdir()
    # A killed run leaves these masked crops behind, so they must never sit in shared temporary storage.
    monkeypatch.setattr(tempfile, "tempdir", str(shared))
    with _feature_inputs(cap / "frames" / "images", "equirectangular", digest) as (clean, masks, _):
        assert masks is not None and clean.parent == masks.parent
        assert clean.parent.parent == cap and clean.parent.name.startswith("world2-colmap-")
        assert sorted(p.name for p in clean.iterdir()) == sorted(index.frames)
        assert not list(shared.iterdir())
    assert sorted(p.name for p in cap.iterdir()) == ["frames", "views.json"]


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
            import tempfile
            from pathlib import Path
            from world2.capture.panorama import ViewLayout
            from world2.common.paths import Workspace
            from world2.stages import rehearse_export_only

            path, digest, work, shared, layout = args
            # Staging the export, its crops or the match database in shared temporary storage fails here.
            tempfile.tempdir = shared
            return rehearse_export_only(Path(path), digest, Workspace(Path(work)), views=ViewLayout(**layout))
        """,
        [str(clip), digest, str(ws.root), str(tmp_path / "no-shared-temp"), layout],
        timeout=240,
    )
    assert result["registered_panoramas"] == result["sampled_panoramas"] == 8
    assert result["acceptance_eligible"] is False and result["mode"] == "export_only"
    record = _check_manifest(ws, digest, "done")
    assert record["metrics"] == result
    assert ws.root.stat().st_mode & 0o077 == 0
    cap = ws.stage_dir("capture", "export_only")
    # The cut folder and the masked feature inputs staged beside the cuts are not published with them.
    assert not [p for p in cap.rglob("*") if p.name.startswith((".sphere-", "world2-colmap-"))]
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
