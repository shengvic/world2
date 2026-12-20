"""S6 rehearsal. Exactly one reviewed export and a private, capture-only CPU worker."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import cv2
import pytest
from child_process import run_in_child
from s6_walk import walk_config

from world2.capture.settings import CaptureRejected
from world2.common.io import load_json, sha256_file
from world2.common.paths import Workspace

CANARY = "private-location-canary"


def _proof(clip: Path) -> dict[str, str]:
    return {
        "projection": "equirectangular",
        "original_sha256": "a" * 64,
        "export_sha256": sha256_file(clip),
        "note": f"Reviewed {CANARY}",
    }


def test_wrong_mount_refused(tmp_path: Path) -> None:
    from world2.capture.source import resolve_reviewed_export

    mount = tmp_path / CANARY
    file = mount / f"{CANARY}.MP4"
    other = tmp_path / "other"
    other.write_bytes(b"synthetic")
    digest = sha256_file(other)

    def refused(path: Path, expected: str = digest) -> None:
        with pytest.raises(CaptureRejected) as exc:
            resolve_reviewed_export(path, expected)
        assert CANARY not in str(exc.value)

    refused(mount)
    mount.mkdir()
    refused(mount)
    file.symlink_to(other)
    refused(mount)
    file.unlink()
    file.write_bytes(other.read_bytes())
    assert resolve_reviewed_export(mount, digest) == file
    refused(file)
    alias = tmp_path / "link"
    alias.symlink_to(mount, target_is_directory=True)
    refused(alias)
    refused(mount, "x" * 64)
    refused(mount, digest + "\n")
    for name in ("second.mp4", "sibling.insv", "sidecar.txt", ".hidden"):
        sibling = mount / name
        sibling.write_bytes(file.read_bytes())
        refused(mount)
        sibling.unlink()
    file.rename(mount / "raw.insv")
    refused(mount)


def test_hash_mismatch_before_decode(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from world2.stages import rehearse_capture

    mount = tmp_path / CANARY
    mount.mkdir()
    clip = mount / "one.mp4"
    clip.write_bytes(b"reviewed")
    proof = _proof(clip)
    clip.write_bytes(b"replaced")
    monkeypatch.setattr(cv2, "VideoCapture", lambda *_: pytest.fail("decoder opened"))
    ws = Workspace(tmp_path / "work")
    with pytest.raises(CaptureRejected, match="SHA-256"):
        rehearse_capture(mount, proof, ws)
    for bad in (dict(proof, projection="pinhole"), dict(proof, original_sha256=""), dict(proof, note="")):
        with pytest.raises(CaptureRejected, match="provenance") as exc:
            rehearse_capture(mount, bad, ws)
        assert CANARY not in str(exc.value)
    assert not ws.artifacts.exists()


def test_staged_export_is_rechecked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from world2.stages import rehearse_capture

    mount = tmp_path / CANARY
    mount.mkdir()
    clip = mount / "one.mp4"
    clip.write_bytes(b"reviewed")
    monkeypatch.setattr(shutil, "copyfile", lambda src, dst: dst.write_bytes(b"changed during staging"))
    monkeypatch.setattr(cv2, "VideoCapture", lambda *_: pytest.fail("decoder opened"))
    ws = Workspace(tmp_path / "work")
    with pytest.raises(CaptureRejected, match="SHA-256"):
        rehearse_capture(mount, _proof(clip), ws)
    assert not ws.artifacts.exists()


def _private_records(ws: Workspace, status: str) -> dict[str, Any]:
    cap = ws.stage_dir("capture", "rehearsal", create=False)
    assert list(ws.artifacts.iterdir()) == [cap.parent]
    assert list(cap.parent.iterdir()) == [cap]
    assert not list(ws.artifacts.rglob("*.mp4"))
    for path in ws.artifacts.rglob("*.json"):
        assert CANARY not in path.read_text()
    manifest = load_json(cap / "manifest.json")
    assert manifest["status"] == status
    assert manifest["stage"] == "capture" and manifest["inputs"] == []
    assert not {"path", "paths", "capture"} & manifest["config"]["source"].keys()
    return manifest


def test_failed_decode_is_private(tmp_path: Path, capfd: pytest.CaptureFixture[str]) -> None:
    from world2.stages import rehearse_capture

    mount = tmp_path / CANARY
    mount.mkdir()
    clip = mount / f"{CANARY}.mp4"
    clip.write_bytes(b"invalid video")
    ws = Workspace(tmp_path / "work")
    with pytest.raises(CaptureRejected) as exc:
        rehearse_capture(mount, _proof(clip), ws)
    assert CANARY not in str(exc.value)
    _private_records(ws, "failed")
    assert CANARY not in "".join(capfd.readouterr())


@pytest.mark.slow
def test_rehearsal_capture_only(tmp_path: Path) -> None:
    from world2.capture.views import read_views

    mount = tmp_path / CANARY
    mount.mkdir()
    clip = mount / f"{CANARY}.mp4"
    source = walk_config(clip, width=2560)["source"]
    ws = Workspace(tmp_path / "work")
    result = run_in_child(
        """
        def main(args):
            import os,sys
            from pathlib import Path
            from world2.common.paths import Workspace
            from world2.capture.panorama import ViewLayout
            from world2.stages import REGISTRY, rehearse_capture

            os.environ.pop("SLI_DATA_ROOT", None)
            mount, proof, work, views = args
            capture = REGISTRY["capture"]
            REGISTRY.clear()
            REGISTRY["capture"] = capture
            result = rehearse_capture(Path(mount), proof, Workspace(Path(work)), views=ViewLayout(**views))
            assert "world2.capture.sli_sources" not in sys.modules
            return result
        """,
        [str(mount), _proof(clip), str(ws.root), source["views"]],
        timeout=240,
    )
    assert result["registered_panoramas"] == result["sampled_panoramas"] == 8 and result["rig"] == "rig"
    manifest = _private_records(ws, "done")
    assert manifest["metrics"] == result
    cap = ws.stage_dir("capture", "rehearsal")
    assert all(sha256_file(cap / k) == v for k, v in manifest["diagnostics"]["spherical_files"].items())
    index = read_views(cap / "views.json", export=clip)
    assert index.source.original_sha256 == "a" * 64 and index.source.export_sha256 == sha256_file(clip)
    assert load_json(cap / "metrics.json") == result


def test_private_cpu_kernel() -> None:
    from world2.kaggle.rehearsal import rehearsal_metadata

    source = "owner/world2-s6-synthetic/1"
    meta = rehearsal_metadata("owner/world2-s6-rehearsal", source)
    assert meta["is_private"] == "true" and meta["enable_gpu"] == "false"
    assert not meta["machine_shape"]
    assert meta["dataset_sources"] == [source]
    assert meta["competition_sources"] == meta["kernel_sources"] == meta["model_sources"] == []
    for ref in (
        "owner/world2-s6-synthetic",
        "owner/world2-s6-synthetic/0",
        "owner/mipnerf360/1",
        "other/world2-s6-x/2",
    ):
        with pytest.raises(ValueError):
            rehearsal_metadata("owner/world2-s6-rehearsal", ref)
