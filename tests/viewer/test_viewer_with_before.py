"""S5 Task 10: ``world2 viewer export --edit NAME --with-before`` writes both worlds of an edit in one bundle.

The top level is the after world exactly as ``--edit`` writes it; ``worlds`` holds the before world (the proxy
program and splat, under ``before/``) and a copy of the after block. Each world's tracks match only that world's
program. Edit drive clips carry their ``rgb.mp4`` as media.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from world2.cli import app
from world2.common.io import load_json, save_json, sha256_file
from world2.common.paths import Workspace
from world2.proxy.program import SceneProgram
from world2.recon.gaussians import GaussianSet
from world2.sim.rollout import Rollout
from world2.viewer.bundle import Bundle, BundleError, export_bundle
from world2.viewer.programs import match_program
from world2.viewer.tracks import rollout_to_track

SCENE = "simroom"
NAME = "viewer-site"
BEFORE = f"edit-{NAME}-drive-before"
AFTER = f"edit-{NAME}-drive-after"


def _edit_dir(ws: Workspace) -> Path:
    return ws.artifacts / "edit" / SCENE / NAME


def _export(ws: Workspace, out: Path, **kw: Any) -> Path:
    kw.setdefault("data_only", True)
    kw.setdefault("with_before", True)
    return export_bundle(SCENE, ws, out, edit=NAME, **kw)


def _bundle(out: Path) -> Bundle:
    return Bundle.model_validate(load_json(out / "bundle.json"))


def _copy_ws(ws: Workspace, tmp_path: Path) -> Workspace:
    shutil.copytree(ws.root, tmp_path / "ws")
    return Workspace(tmp_path / "ws")


@pytest.mark.slow
def test_with_before_writes_both_worlds(viewer_edit_ws: Workspace, tmp_path: Path) -> None:
    d = _edit_dir(viewer_edit_ws)
    proxy = viewer_edit_ws.artifacts / "proxy" / SCENE
    out = _export(viewer_edit_ws, tmp_path / "bundle", rollouts=5)
    b = _bundle(out)
    before_prog = SceneProgram.load(d / "program_before.json")
    after_prog = SceneProgram.load(d / "program_after.json")
    assert b.worlds is not None
    w_before, w_after = b.worlds.before, b.worlds.after

    # the top level is the after world, and worlds.after repeats it
    assert b.program == "program.json" and b.program_sha == after_prog.sha()
    top = b.model_dump(include=set(type(w_after).model_fields))
    assert w_after.model_dump() == top
    assert [r.name for r in b.rollouts] == [AFTER]
    assert b.rollouts[0].media == f"media/{AFTER}.mp4"
    assert (out / f"media/{AFTER}.mp4").read_bytes() == (d / "drive" / "after" / "rgb.mp4").read_bytes()
    assert b.edit_enabled is False

    # the before world: the proxy program and splat, under before/
    assert w_before.program == "before/program.json"
    assert (out / w_before.program).read_bytes() == (proxy / "scene_program.json").read_bytes()
    assert w_before.program_sha == before_prog.sha() == SceneProgram.load(proxy / "scene_program.json").sha()
    assert 6 in {o.id for o in w_before.objects} and 6 not in {o.id for o in b.objects}
    assert [(r.name, r.origin) for r in w_before.rollouts] == [
        (BEFORE, "edit-drive-before"),
        ("r00000", "rollouts"),
        ("r00001", "rollouts"),
    ]
    drive = w_before.rollouts[0]
    assert drive.file == f"before/tracks/{BEFORE}.json" and drive.media == f"before/media/{BEFORE}.mp4"
    assert (out / drive.media).read_bytes() == (d / "drive" / "before" / "rgb.mp4").read_bytes()
    assert load_json(out / drive.file) == rollout_to_track(Rollout.load(d / "drive" / "before"))
    assert all(r.media is None for r in w_before.rollouts[1:])  # SimRoom rollouts have no rgb.mp4
    rollouts_manifest = viewer_edit_ws.artifacts / "rollouts" / SCENE / "manifest.json"
    assert b.source.rollouts_manifest_sha == sha256_file(rollouts_manifest)

    # each world's tracks match its own program only, both ways
    for world, own, other in ((w_before, before_prog, after_prog), (w_after, after_prog, before_prog)):
        for r in world.rollouts:
            assert match_program(r.program_sha_recorded, own) is not None, r.name
            assert match_program(r.program_sha_recorded, other) is None, r.name

    # pieces: the before splat whole; a piece equal byte for byte to the after piece of its name points there
    splat = GaussianSet.load_pt(proxy / "splats.pt")
    assert sum(p.count for p in w_before.pieces) == w_before.splat.count == len(splat)
    after_files = {p.file for p in b.pieces}
    for p in w_before.pieces:
        assert (out / p.file).is_file(), p.file
        name = Path(p.file).name
        if p.file.startswith("before/"):
            assert p.file == f"before/pieces/{name}"
            if f"pieces/{name}" in after_files:
                assert (out / p.file).read_bytes() != (out / "pieces" / name).read_bytes()
        else:
            assert p.file in after_files
    assert any(p.file.startswith("before/") for p in w_before.pieces)  # object 6 exists only before

    # files covers every data file of both worlds
    on_disk = {p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()} - {"bundle.json"}
    assert set(b.files) == on_disk
    assert all(sha256_file(out / rel) == sha for rel, sha in b.files.items())

    # the model refuses a worlds.after that differs from the top level
    doc = load_json(out / "bundle.json")
    doc["worlds"]["after"]["program_sha"] = before_prog.sha()
    with pytest.raises(ValidationError, match=r"worlds\.after"):
        Bundle.model_validate(doc)


@pytest.mark.slow
def test_with_before_no_site_no_media(viewer_edit_ws: Workspace, tmp_path: Path) -> None:
    ws = _copy_ws(viewer_edit_ws, tmp_path)
    d = _edit_dir(ws)
    m = load_json(d / "metrics.json")
    m.update({"site": None, "clips": None, "clips_skipped_reason": "no_edit_site", "drive": None})
    save_json(d / "metrics.json", m)
    shutil.rmtree(d / "drive")
    b = _bundle(_export(ws, tmp_path / "bundle", media=False, rollouts=1))
    assert b.worlds is not None
    assert b.rollouts == [] and b.rollouts_note is not None
    assert [r.name for r in b.worlds.before.rollouts] == ["r00000"]
    assert all(r.media is None for r in b.worlds.before.rollouts)
    assert not (tmp_path / "bundle" / "media").exists() and not (tmp_path / "bundle" / "before" / "media").exists()


@pytest.mark.slow
def test_with_before_refuses_foreign_proxy_program(viewer_edit_ws: Workspace, tmp_path: Path) -> None:
    ws = _copy_ws(viewer_edit_ws, tmp_path)
    path = ws.artifacts / "proxy" / SCENE / "scene_program.json"
    prog = SceneProgram.load(path)
    prog.objects[0].pose.pos = [p + 0.25 for p in prog.objects[0].pose.pos]
    prog.save(path)
    out = tmp_path / "bundle"
    with pytest.raises(BundleError, match=r"program_before\.json"):
        _export(ws, out)
    assert not out.exists()


def test_cli_with_before_needs_edit(viewer_ws: Workspace, tmp_path: Path) -> None:
    out = tmp_path / "bundle"
    args = ["viewer", "export", "--scene", SCENE, "--workspace", str(viewer_ws.root), "--data-only", "--with-before"]
    r = CliRunner().invoke(app, [*args, "--out", str(out)])
    assert r.exit_code == 2, r.output
    assert "--with-before" in r.output and "--edit" in r.output
    assert not out.exists()
