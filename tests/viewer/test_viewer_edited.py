"""S5 Task 12: ``world2 viewer export --edit NAME`` exports the after world of an S3 edit (A2, I1; ruling 30)."""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Any, cast

import pytest
import torch
from typer.testing import CliRunner

from world2.cli import app
from world2.common.io import load_json, save_json, sha256_file
from world2.common.paths import Workspace
from world2.proxy.edit import EditFile
from world2.proxy.program import SceneProgram
from world2.recon.gaussians import GaussianSet
from world2.sim.rollout import Rollout
from world2.viewer.bundle import Bundle, BundleError, export_bundle
from world2.viewer.tracks import attach_tracks, rollout_to_track

SCENE = "simroom"
NAME = "viewer-site"
TRACK = f"edit-{NAME}-drive-after"
EDITED_REASON = (
    "this bundle shows an edited world; `world2 edit` applies edit files to the proxy world, so export the proxy "
    "world to write a new edit"
)
NO_SITE_NOTE = "this edit has no edit site, so S3 recorded no drive clip"


# ---- helpers ------------------------------------------------------------------------------------


def _copy_ws(ws: Workspace, tmp_path: Path) -> Workspace:
    dst = tmp_path / "ws"
    shutil.copytree(ws.root, dst)
    return Workspace(dst)


def _stage_dir(ws: Workspace) -> Path:
    return ws.artifacts / "edit" / SCENE


def _edit_dir(ws: Workspace) -> Path:
    return _stage_dir(ws) / NAME


def _export(ws: Workspace, out: Path, **kw: Any) -> Path:
    kw.setdefault("data_only", True)
    return export_bundle(SCENE, ws, out, edit=NAME, **kw)


def _bundle(out: Path) -> Bundle:
    return Bundle.model_validate(load_json(out / "bundle.json"))


def _cli(ws: Workspace, out: Path | None, name: str = NAME) -> Any:
    args = ["viewer", "export", "--scene", SCENE, "--edit", name, "--workspace", str(ws.root), "--data-only"]
    if out is not None:
        args += ["--out", str(out)]
    return CliRunner().invoke(app, args)


def _assert_refused(r: Any, out: Path, *needles: str) -> None:
    assert r.exit_code == 2, r.output
    assert "refused:" in r.output
    for n in needles:
        assert n in r.output, (n, r.output)
    assert not out.exists()
    if out.parent.exists():
        assert not [p for p in out.parent.iterdir() if p.name.startswith(f".{out.name}.")]


# ---- the after world (S5-A2 on the edited world, I1) ---------------------------------------------


@pytest.mark.slow
def test_edit_bundle_is_after_world(viewer_edit_ws: Workspace, tmp_path: Path) -> None:
    d = _edit_dir(viewer_edit_ws)
    out = _export(viewer_edit_ws, tmp_path / "bundle")
    b = _bundle(out)
    after = SceneProgram.load(d / "program_after.json")
    before = SceneProgram.load(d / "program_before.json")
    assert b.program_sha == after.sha() != before.sha()
    assert (out / b.program).read_bytes() == (d / "program_after.json").read_bytes()
    assert 6 not in {o.id for o in b.objects}  # the edit removed the bin

    splats_after = GaussianSet.load_pt(d / "splats_after.pt")
    piece = next(p for p in b.pieces if p.id == 7)
    got = GaussianSet.load_ply(out / piece.file)
    want = splats_after.by_object(7)
    assert len(got) == len(want) == piece.count > 0
    back = got.transformed(after.object_by_id(7).pose.matrix())
    assert torch.allclose(back.means, want.means, atol=1e-5, rtol=0)
    dots = (back.quats * want.quats).sum(-1, keepdim=True).sign()
    assert torch.allclose(back.quats * dots, want.quats, atol=1e-5, rtol=0)
    assert sum(p.count for p in b.pieces) == len(splats_after) == b.splat.count == b.splat.source_count

    metrics = load_json(d / "metrics.json")
    e = b.source.edit
    assert e is not None
    assert e.name == NAME
    assert e.edits_sha == EditFile.load(d / "edits.json").sha() == metrics["edit"]["edits_sha"]
    assert e.base_program_sha == metrics["edit"]["base_program_sha"] == before.sha()
    assert e.program_before_sha == before.sha()
    assert e.program_after_sha == after.sha()
    assert e.program_after_sha_recorded == metrics["edit"]["program_after_sha"] == after.sha()
    assert b.source.proxy_manifest_sha == metrics["inputs"]["proxy"]["manifest_sha256"]
    assert b.source.proxy_manifest_sha == sha256_file(viewer_edit_ws.artifacts / "proxy" / SCENE / "manifest.json")
    assert b.source.rollouts_manifest_sha is None
    assert b.edit_enabled is False
    assert b.edit_disabled_reason == EDITED_REASON
    for rel, sha in b.files.items():
        assert sha256_file(out / rel) == sha, rel


@pytest.mark.slow
def test_edit_bundle_attaches_drive_after(viewer_edit_ws: Workspace, tmp_path: Path) -> None:
    out = _export(viewer_edit_ws, tmp_path / "bundle")
    b = _bundle(out)
    assert [r.name for r in b.rollouts] == [TRACK]
    r = b.rollouts[0]
    assert r.program_sha_form == "current" and r.origin == "edit-drive-after"
    assert r.file == f"tracks/{TRACK}.json" and r.media == f"media/{TRACK}.mp4"
    assert (out / r.media).read_bytes() == (_edit_dir(viewer_edit_ws) / "drive" / "after" / "rgb.mp4").read_bytes()
    assert b.worlds is None
    drive = Rollout.load(_edit_dir(viewer_edit_ws) / "drive" / "after")
    assert r.program_sha_recorded == drive.meta["program_sha"] == b.program_sha
    assert r.frames == drive.n_frames
    assert load_json(out / r.file) == rollout_to_track(drive)
    assert sorted(p.name for p in (out / "tracks").iterdir()) == [f"{TRACK}.json"]
    assert b.rollouts_note is None


@pytest.mark.slow
def test_edit_bundle_shows_set_fields_next_to_a_move(viewer_ws: Workspace, tmp_path: Path) -> None:
    """Final integration review M7: an edit whose `set` changes name, class and colour of the object it also
    moves; the bundle shows the object as the edit left it (S3 × S5 seam on the Python side)."""
    from world2.viewer.workspace import make_simroom_edit

    ws = _copy_ws(viewer_ws, tmp_path)
    site = load_json(Path(__file__).resolve().parents[1] / "fixtures" / "viewer_edit_site.json")
    name, color = "viewer-site-set", [0.1, 0.2, 0.3]
    remove, move = site["ops"]
    site["name"] = name
    site["ops"] = [remove, {"op": "set", "id": 7, "name": "crate_set", "cls": "crate", "color": color}, move]
    edits = tmp_path / "edits.json"
    save_json(edits, site)
    d = make_simroom_edit(ws, edits)
    before = SceneProgram.load(d / "program_before.json")
    after = SceneProgram.load(d / "program_after.json")
    assert before.object_by_id(7).name != "crate_set" and before.object_by_id(7).color != color

    out = export_bundle(SCENE, ws, tmp_path / "bundle", edit=name, data_only=True)
    b = _bundle(out)
    assert b.labels_status == "no_naming_stage"
    o = next(e for e in b.objects if e.id == 7)
    assert (o.name, o.cls, o.cls_source, o.cls_confidence) == ("crate_set", "crate", "manual", None)
    shown = SceneProgram.load(out / b.program).object_by_id(7)
    assert shown.color == color
    assert shown.pose == after.object_by_id(7).pose != before.object_by_id(7).pose
    assert b.program_sha == after.sha()
    assert b.source.edit is not None and b.source.edit.name == name


@pytest.mark.slow
def test_proxy_rollout_refused_against_edited_program(viewer_edit_ws: Workspace, tmp_path: Path) -> None:
    after = SceneProgram.load(_edit_dir(viewer_edit_ws) / "program_after.json")
    r0 = viewer_edit_ws.artifacts / "rollouts" / SCENE / "rollouts" / "r00000"
    with pytest.raises(BundleError, match="matches no accepted hash"):
        attach_tracks([r0], after)
    b = _bundle(_export(viewer_edit_ws, tmp_path / "bundle", rollouts=5))
    assert all(r.origin == "edit-drive-after" for r in b.rollouts)
    assert not (tmp_path / "bundle" / "tracks" / "r00000.json").exists()


@pytest.mark.slow
def test_edit_bundle_without_site_exports_note(viewer_edit_ws: Workspace, tmp_path: Path) -> None:
    """Damaged-copy form (S3 Task 8 is not merged): the metrics rewritten to the no-site form, no clips."""
    ws = _copy_ws(viewer_edit_ws, tmp_path)
    d = _edit_dir(ws)
    m = load_json(d / "metrics.json")
    m.update({"site": None, "clips": None, "clips_skipped_reason": "no_edit_site", "drive": None})
    save_json(d / "metrics.json", m)
    shutil.rmtree(d / "drive")
    shutil.rmtree(d / "orbit")
    b = _bundle(_export(ws, tmp_path / "bundle"))
    assert b.rollouts == []
    assert b.rollouts_note == NO_SITE_NOTE
    assert not (tmp_path / "bundle" / "tracks").exists()


@pytest.mark.slow
def test_edit_bundle_labels_attach_by_before_id(viewer_edit_ws: Workspace, tmp_path: Path) -> None:
    from world2.kaggle.artifacts import write_manifest

    ws = _copy_ws(viewer_edit_ws, tmp_path)
    before = SceneProgram.load(_edit_dir(ws) / "program_before.json")
    named = before.model_copy(deep=True)
    for o in named.objects:
        o.name = f"named_{o.id}"
    nd = ws.artifacts / "name_objects" / SCENE
    nd.mkdir(parents=True)
    named.save(nd / "scene_program.json")
    write_manifest(nd, "name_objects", SCENE, "done", {}, [])
    out = _export(ws, tmp_path / "bundle")
    b = _bundle(out)
    assert b.labels_status == "applied"
    assert {o.id: o.name for o in b.objects} == {o.id: f"named_{o.id}" for o in named.objects if o.id != 6}
    assert set(load_json(out / "labels.json")) == {str(o.id) for o in b.objects}
    assert b.source.name_objects_manifest_sha == sha256_file(nd / "manifest.json")


@pytest.mark.slow
def test_cli_edit_export_default_out(
    viewer_edit_ws: Workspace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # the default is under the repository root, wherever the command runs (S5 final review A-M2)
    root = tmp_path / "repo"
    (root / "viewer").mkdir(parents=True)
    monkeypatch.setattr("world2.common.paths.repo_root", lambda: root)
    monkeypatch.chdir(root / "viewer")
    r = _cli(viewer_edit_ws, None)
    assert r.exit_code == 0, r.output
    b = _bundle(root / "out" / "viewer" / f"{SCENE}-edit-{NAME}")
    assert [t.name for t in b.rollouts] == [TRACK]
    assert not (root / "out" / "viewer" / SCENE).exists()
    assert not (root / "viewer" / "out").exists()


# ---- refusals (ruling 30): exit 2, the message, nothing written ---------------------------------------


@pytest.mark.slow
def test_edit_without_drive_refused(viewer_edit_ws: Workspace, tmp_path: Path) -> None:
    ws = _copy_ws(viewer_edit_ws, tmp_path)
    shutil.rmtree(_edit_dir(ws) / "drive" / "after")
    out = tmp_path / "bundle"
    _assert_refused(_cli(ws, out), out, "the edit is marked complete but has no drive clip")


@pytest.mark.slow
def test_edit_drive_missing_file_refused(viewer_edit_ws: Workspace, tmp_path: Path) -> None:
    ws = _copy_ws(viewer_edit_ws, tmp_path)
    (_edit_dir(ws) / "drive" / "after" / "cameras.json").unlink()
    out = tmp_path / "bundle"
    _assert_refused(_cli(ws, out), out, "cameras.json", "drive/after")


@pytest.mark.slow
@pytest.mark.parametrize("case", ["missing", "before_world"])
def test_edit_drive_foreign_hash_refused(viewer_edit_ws: Workspace, tmp_path: Path, case: str) -> None:
    ws = _copy_ws(viewer_edit_ws, tmp_path)
    d = _edit_dir(ws)
    meta_path = d / "drive" / "after" / "meta.json"
    meta = load_json(meta_path)
    before_sha = SceneProgram.load(d / "program_before.json").sha()
    if case == "missing":
        meta.pop("program_sha")
        needles: tuple[str, ...] = ("program_sha is missing in meta.json",)
    else:
        meta["program_sha"] = before_sha
        after_sha = SceneProgram.load(d / "program_after.json").sha()
        needles = (before_sha, "matches no accepted hash of the edited program", after_sha)
    save_json(meta_path, meta)
    out = tmp_path / "bundle"
    _assert_refused(_cli(ws, out), out, *needles)
    with pytest.raises(BundleError):
        _export(ws, out)
    assert not out.exists()


@pytest.mark.slow
@pytest.mark.parametrize("case", ["incomplete", "source_changed", "unknown", "bad_name"])
def test_incomplete_or_unknown_edit_refused(viewer_edit_ws: Workspace, tmp_path: Path, case: str) -> None:
    ws = _copy_ws(viewer_edit_ws, tmp_path)
    name, needles = NAME, cast("tuple[str, ...]", ())
    if case in ("incomplete", "source_changed"):
        key = "complete" if case == "incomplete" else "source_unchanged"
        index = load_json(_stage_dir(ws) / "metrics.json")
        index["edits"][NAME][key] = False
        save_json(_stage_dir(ws) / "metrics.json", index)
        needles = (f"edits[{NAME}].{key}",)
    elif case == "unknown":
        name, needles = "no-such-edit", ("no-such-edit", "not in the edit stage index", NAME)
    else:
        name, needles = "../proxy", ("../proxy", "edit name")
    out = tmp_path / "bundle"
    r = _cli(ws, out, name=name)
    _assert_refused(r, out, *needles)


@pytest.mark.slow
def test_edit_whose_program_after_differs_from_its_record_refused(viewer_edit_ws: Workspace, tmp_path: Path) -> None:
    """S5 final review C-1: metrics.json's edit.program_after_sha must be the hash of program_after.json."""
    ws = _copy_ws(viewer_edit_ws, tmp_path)
    d = _edit_dir(ws)
    metrics = load_json(d / "metrics.json")
    metrics["edit"]["program_after_sha"] = "0" * 64
    save_json(d / "metrics.json", metrics)
    after_sha = SceneProgram.load(d / "program_after.json").sha()
    out = tmp_path / "bundle"
    _assert_refused(_cli(ws, out), out, "program_after.json hashes to", after_sha, "0" * 64)


@pytest.mark.slow
@pytest.mark.parametrize("case", ["not_json", "not_schema"])
def test_edit_whose_edits_json_is_damaged_refused(viewer_edit_ws: Workspace, tmp_path: Path, case: str) -> None:
    """Final integration review M3: a damaged edits.json is a refusal (exit 2), not a traceback."""
    ws = _copy_ws(viewer_edit_ws, tmp_path)
    p = _edit_dir(ws) / "edits.json"
    if case == "not_json":
        p.write_text("{ not json", encoding="utf-8")
        needle = "not valid JSON"
    else:
        raw = load_json(p)
        raw["schema"] = "world2.edits/0"
        save_json(p, raw)
        needle = "schema"
    out = tmp_path / "bundle"
    with pytest.raises(BundleError, match=f"edit {NAME!r}: .*edits.json"):
        _export(ws, out)
    assert not out.exists()
    _assert_refused(_cli(ws, out), out, f"edit {NAME!r}", "edits.json", needle)


@pytest.mark.slow
def test_edit_bundle_guard_rejects_edit_dir(viewer_edit_ws: Workspace, tmp_path: Path) -> None:
    ws = _copy_ws(viewer_edit_ws, tmp_path)
    stage = _stage_dir(ws)
    before = {str(p): sha256_file(p) for p in sorted(stage.rglob("*")) if p.is_file()}
    for out, rel in ((stage, "is"), (_edit_dir(ws) / "bundle", "lies inside"), (ws.artifacts / "edit", "contains")):
        with pytest.raises(BundleError) as ei:
            _export(ws, out, force=True)
        msg = str(ei.value)
        assert f"{rel} an input of this export ({stage.resolve()})" in msg, msg
    assert not (_edit_dir(ws) / "bundle").exists()
    assert {str(p): sha256_file(p) for p in sorted(stage.rglob("*")) if p.is_file()} == before
    assert os.listdir(ws.artifacts / "edit") == [SCENE]


# ---- orphan IDs (carried from Task 1, ruling 11) -------------------------------------------------------


def test_orphan_ids_go_to_background_piece(viewer_ws: Workspace, tmp_path: Path) -> None:
    ws = _copy_ws(viewer_ws, tmp_path)
    pt = ws.artifacts / "proxy" / SCENE / "splats.pt"
    splat = GaussianSet.load_pt(pt)
    program = SceneProgram.load(ws.artifacts / "proxy" / SCENE / "scene_program.json")
    orphan = max(o.id for o in program.objects) + 100
    rows = torch.nonzero(splat.object_ids >= 0).reshape(-1)[:5]
    ids = splat.object_ids.clone()
    ids[rows] = orphan
    GaussianSet(**{**splat.tensors(), "object_ids": ids}, meta=dict(splat.meta)).save_pt(pt)
    out = export_bundle(SCENE, ws, tmp_path / "bundle", data_only=True)
    b = _bundle(out)
    bg_entry = next(p for p in b.pieces if p.id == -1)
    known = torch.as_tensor([o.id for o in program.objects], dtype=ids.dtype)
    assert bg_entry.count == int((~torch.isin(ids, known)).sum())
    bg = GaussianSet.load_ply(out / bg_entry.file)
    for r in rows.tolist():
        assert bool((bg.means - splat.means[r]).abs().amax(-1).le(1e-6).any()), r
    assert sum(p.count for p in b.pieces) == b.splat.count == len(splat)
    assert orphan not in {o.id for o in b.objects}
