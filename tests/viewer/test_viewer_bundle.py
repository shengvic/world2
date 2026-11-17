"""S5 build slice 1: the viewer bundle exporter (S5-A1, A2, A3; rulings 5–13, 26, 29)."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from world2.capture.synthetic import simroom_program
from world2.common.io import load_json, save_json, sha256_file, sha256_json
from world2.common.paths import Workspace, repo_root
from world2.proxy.program import BoxShape, Joint, Pose, SceneObject, SceneProgram
from world2.recon.gaussians import GaussianSet
from world2.sim.rollout import Rollout
from world2.viewer import guard
from world2.viewer.bundle import Bundle, BundleError, cap_indices, export_bundle
from world2.viewer.guard import check_out_path
from world2.viewer.programs import accepted_program_hashes, match_program

SCENE = "simroom"


# ---- helpers ------------------------------------------------------------------------------------


def _copy_ws(ws: Workspace, tmp_path: Path) -> Workspace:
    dst = tmp_path / "ws"
    shutil.copytree(ws.root, dst)
    return Workspace(dst)


def _proxy_dir(ws: Workspace) -> Path:
    return ws.artifacts / "proxy" / SCENE


def _rollout_dir(ws: Workspace, name: str) -> Path:
    return ws.artifacts / "rollouts" / SCENE / "rollouts" / name


def _export(ws: Workspace, out: Path, **kw: Any) -> Path:
    kw.setdefault("data_only", True)
    return export_bundle(SCENE, ws, out, **kw)


def _bundle(out: Path) -> Bundle:
    return Bundle.model_validate(load_json(out / "bundle.json"))


def _tree_hashes(root: Path) -> dict[str, str]:
    return {str(p.relative_to(root)): sha256_file(p) for p in sorted(root.rglob("*")) if p.is_file()}


def _set_rollout_sha(ws: Workspace, sha: str | None, names: tuple[str, ...] = ("r00000", "r00001")) -> None:
    for name in names:
        p = _rollout_dir(ws, name) / "meta.json"
        meta = load_json(p)
        if sha is None:
            meta.pop("program_sha", None)
        else:
            meta["program_sha"] = sha
        save_json(p, meta)


def _legacy_sha(program: SceneProgram) -> str:
    dump = program.model_dump(mode="json")
    for o in dump["objects"]:
        o.pop("cls_source")
        o.pop("cls_confidence")
    return sha256_json(dump)


def _write_named(ws: Workspace, named: SceneProgram) -> None:
    from world2.kaggle.artifacts import write_manifest

    d = ws.artifacts / "name_objects" / SCENE
    d.mkdir(parents=True)
    named.save(d / "scene_program.json")
    write_manifest(d, "name_objects", SCENE, "done", {}, [])


def _source_splat(ws: Workspace) -> GaussianSet:
    return GaussianSet.load_pt(_proxy_dir(ws) / "splats.pt")


def _assert_nothing_created(out: Path) -> None:
    assert not out.exists()
    if out.parent.exists():
        assert not [p for p in out.parent.iterdir() if p.name.startswith(f".{out.name}.")]


# ---- S5-A1 --------------------------------------------------------------------------------------


def test_export_writes_bundle_and_validates(viewer_ws: Workspace, tmp_path: Path) -> None:
    out = _export(viewer_ws, tmp_path / "bundle")
    b = _bundle(out)
    assert b.schema_ == "world2.viewer-bundle/1"
    assert b.scene == SCENE
    for rel, sha in b.files.items():
        assert sha256_file(out / rel) == sha, rel
    assert "program.json" in b.files
    assert b.program_sha == simroom_program().sha()
    assert SceneProgram.load(out / b.program).sha() == b.program_sha
    assert b.viewer is None
    assert b.labels is None and b.labels_status == "no_naming_stage"
    first = (out / "bundle.json").read_bytes()
    out2 = _export(viewer_ws, tmp_path / "bundle2")
    assert (out2 / "bundle.json").read_bytes() == first


def test_export_leaves_upstream_unchanged(viewer_ws: Workspace, tmp_path: Path) -> None:
    ws = _copy_ws(viewer_ws, tmp_path)
    roots = [_proxy_dir(ws), ws.artifacts / "rollouts" / SCENE]
    before = [_tree_hashes(r) for r in roots]
    _export(ws, tmp_path / "bundle")
    assert [_tree_hashes(r) for r in roots] == before


def test_both_fixture_rollouts_exported(viewer_ws: Workspace, tmp_path: Path) -> None:
    out = _export(viewer_ws, tmp_path / "bundle", rollouts=5)
    b = _bundle(out)
    assert [r.name for r in b.rollouts] == ["r00000", "r00001"]
    assert all(r.media is None for r in b.rollouts)
    assert not (out / "media").exists()
    assert b.rollouts_note is None
    assert [r.file for r in b.rollouts] == ["tracks/r00000.json", "tracks/r00001.json"]
    assert all(r.origin == "rollouts" and r.frames == 8 for r in b.rollouts)


def test_track_is_exact_copy(viewer_ws: Workspace, tmp_path: Path) -> None:
    out = _export(viewer_ws, tmp_path / "bundle", rollouts=1)
    track = load_json(out / "tracks" / "r00000.json")
    ro = Rollout.load(_rollout_dir(viewer_ws, "r00000"))
    assert track["schema"] == "world2.viewer-track/1"
    for key in ("obj_pose", "robot_base", "t", "action"):
        arr = np.asarray(track[key], dtype=np.float64)
        assert np.array_equal(arr, getattr(ro, key).astype(np.float64)), key
        assert np.array_equal(arr.astype(np.float32), getattr(ro, key)), key
    assert np.array_equal(np.asarray(track["blocked"], dtype=bool), ro.blocked_flags())
    assert track["object_ids"] == ro.object_ids
    assert track["cameras"] == [c.to_dict() for c in ro.cameras]
    assert track["events"] == json.loads(json.dumps(ro.events))
    assert track["meta"]["program_sha"] == ro.meta["program_sha"]


# ---- S5-A2 --------------------------------------------------------------------------------------


def test_pieces_reassemble_source(viewer_ws: Workspace, tmp_path: Path) -> None:
    out = _export(viewer_ws, tmp_path / "bundle")
    b = _bundle(out)
    src = _source_splat(viewer_ws)
    program = SceneProgram.load(_proxy_dir(viewer_ws) / "scene_program.json")
    assert b.pieces[0].id == -1
    total = 0
    for piece in b.pieces:
        got = GaussianSet.load_ply(out / piece.file)
        assert len(got) == piece.count
        total += piece.count
        want = src.by_object(piece.id)
        assert len(got) == len(want)
        if piece.id == -1:
            for k in ("means", "quats", "scales_log", "opacities_logit", "sh0"):
                assert torch.equal(getattr(got, k), getattr(want, k)), k
            continue
        back = got.transformed(program.object_by_id(piece.id).pose.matrix())
        assert torch.allclose(back.means, want.means, atol=1e-5, rtol=0)
        dots = (back.quats * want.quats).sum(-1, keepdim=True).sign()
        assert torch.allclose(back.quats * dots, want.quats, atol=1e-5, rtol=0)
        assert torch.equal(got.opacities_logit, want.opacities_logit)
    assert total == len(src) == b.splat.count == b.splat.source_count
    assert b.splat.sh_degree == 0 and b.splat.max_gaussians is None


def test_cap_indices_exact() -> None:
    logits = np.array([0.5, 2.0, 1.0, 2.0, -1.0, 1.0, 1.0, 3.0, -1.0, 0.0], dtype=np.float32)
    assert cap_indices(logits, 5).tolist() == [1, 2, 3, 5, 7]
    assert cap_indices(torch.as_tensor(logits), 5).tolist() == [1, 2, 3, 5, 7]
    assert cap_indices(logits, 20).tolist() == list(range(10))


def test_max_gaussians_export_counts(viewer_ws: Workspace, tmp_path: Path) -> None:
    ws = _copy_ws(viewer_ws, tmp_path)
    src = _source_splat(ws)
    rng = np.random.default_rng(0)
    logits = rng.integers(-3, 4, size=len(src)).astype(np.float32)  # many ties
    dropped_id = 7  # the box: every one of its Gaussians ranks below the cap
    logits[(src.object_ids == dropped_id).numpy()] = -10.0
    src.opacities_logit = torch.as_tensor(logits)
    src.save_pt(_proxy_dir(ws) / "splats.pt")
    cap = int(0.6 * len(src))
    out = _export(ws, tmp_path / "bundle", max_gaussians=cap)
    b = _bundle(out)
    assert b.splat.count == cap and b.splat.source_count == len(src) and b.splat.max_gaussians == cap
    kept = src.subset(cap_indices(logits, cap))
    program = SceneProgram.load(_proxy_dir(ws) / "scene_program.json")
    assert sum(p.count for p in b.pieces) == cap
    for piece in b.pieces:
        got = GaussianSet.load_ply(out / piece.file)
        want = kept.by_object(piece.id)
        assert len(got) == len(want) == piece.count > 0
        assert torch.equal(got.opacities_logit, want.opacities_logit)
        if piece.id >= 0:
            got = got.transformed(program.object_by_id(piece.id).pose.matrix())
        assert torch.allclose(got.means, want.means, atol=1e-5, rtol=0)
    entry = next(o for o in b.objects if o.id == dropped_id)
    assert entry.drawn is False and entry.count == 0 and entry.source_count > 0
    assert entry.movable is True and entry.not_movable_reason is None
    assert dropped_id not in [p.id for p in b.pieces]


def test_object_counts_and_movability(viewer_ws: Workspace, tmp_path: Path) -> None:
    ws = _copy_ws(viewer_ws, tmp_path)
    program = SceneProgram.load(_proxy_dir(ws) / "scene_program.json")
    objs = [o.model_copy(deep=True) for o in program.objects]
    objs[2] = objs[2].model_copy(update={"mobility": "articulated", "joint": Joint(type="hinge")})
    objs.append(
        SceneObject(id=8, name="ghost", cls="box", shape=BoxShape(size=[0.2, 0.2, 0.2]), pose=Pose(pos=[0, 0, 0.1]))
    )
    edited = program.copy_with(objects=objs)
    edited.save(_proxy_dir(ws) / "scene_program.json")
    _set_rollout_sha(ws, edited.sha())
    out = _export(ws, tmp_path / "bundle")
    b = _bundle(out)
    src = _source_splat(ws)
    assert [o.id for o in b.objects] == [o.id for o in edited.objects]
    for o in b.objects:
        assert o.source_count == int((src.object_ids == o.id).sum())
        assert o.count == o.source_count and o.drawn == (o.count > 0)
    art = next(o for o in b.objects if o.id == objs[2].id)
    assert art.movable is False and art.not_movable_reason == "articulated"
    ghost = next(o for o in b.objects if o.id == 8)
    assert ghost.movable is False and ghost.not_movable_reason == "no_gaussians"
    assert ghost.drawn is False and ghost.source_count == 0
    assert all(o.movable for o in b.objects if o.id not in (objs[2].id, 8))
    assert b.edit_enabled is True and b.edit_disabled_reason is None


def test_sh_degree_above_source_refused(viewer_ws: Workspace, tmp_path: Path) -> None:
    out = tmp_path / "bundle"
    with pytest.raises(BundleError, match="sh"):
        _export(viewer_ws, out, sh_degree=1)
    _assert_nothing_created(out)


# ---- S5-A3 and the matching addendum --------------------------------------------------------------


def test_match_current_hash(viewer_ws: Workspace, tmp_path: Path) -> None:
    program = SceneProgram.load(_proxy_dir(viewer_ws) / "scene_program.json")
    meta = load_json(_rollout_dir(viewer_ws, "r00000") / "meta.json")
    assert match_program(meta["program_sha"], program) == "current"
    b = _bundle(_export(viewer_ws, tmp_path / "bundle"))
    assert {r.program_sha_form for r in b.rollouts} == {"current"}
    assert {r.program_sha_recorded for r in b.rollouts} == {program.sha()}


def test_match_pre_adr015_hash(viewer_ws: Workspace, tmp_path: Path) -> None:
    ws = _copy_ws(viewer_ws, tmp_path)
    program = SceneProgram.load(_proxy_dir(ws) / "scene_program.json")
    legacy = _legacy_sha(program)
    assert legacy != program.sha()
    _set_rollout_sha(ws, legacy, names=("r00000",))
    assert match_program(legacy, program) == "pre-adr015"
    b = _bundle(_export(ws, tmp_path / "bundle"))
    r0 = next(r for r in b.rollouts if r.name == "r00000")
    assert r0.program_sha_form == "pre-adr015" and r0.program_sha_recorded == legacy
    assert b.program_sha == program.sha()


def test_unrelated_hash_refused(viewer_ws: Workspace, tmp_path: Path) -> None:
    ws = _copy_ws(viewer_ws, tmp_path)
    _set_rollout_sha(ws, "0" * 64, names=("r00001",))
    program = SceneProgram.load(_proxy_dir(ws) / "scene_program.json")
    out = tmp_path / "bundle"
    with pytest.raises(BundleError) as ei:
        _export(ws, out)
    msg = str(ei.value)
    assert "r00001" in msg and "0" * 64 in msg
    assert program.sha() in msg and _legacy_sha(program) in msg
    assert "current" in msg and "pre-adr015" in msg
    _assert_nothing_created(out)


def test_missing_program_sha_refused(viewer_ws: Workspace, tmp_path: Path) -> None:
    ws = _copy_ws(viewer_ws, tmp_path)
    _set_rollout_sha(ws, None, names=("r00000",))
    out = tmp_path / "bundle"
    with pytest.raises(BundleError, match=r"r00000.*missing"):
        _export(ws, out)
    _assert_nothing_created(out)


def test_non_default_cls_source_has_no_legacy_form(viewer_ws: Workspace, tmp_path: Path) -> None:
    ws = _copy_ws(viewer_ws, tmp_path)
    program = SceneProgram.load(_proxy_dir(ws) / "scene_program.json")
    objs = [o.model_copy(deep=True) for o in program.objects]
    objs[0] = objs[0].model_copy(update={"cls_source": "clip"})
    named = program.copy_with(objects=objs)
    assert list(accepted_program_hashes(named)) == ["current"]
    legacy = _legacy_sha(named)
    assert match_program(legacy, named) is None
    named.save(_proxy_dir(ws) / "scene_program.json")
    _set_rollout_sha(ws, legacy)
    out = tmp_path / "bundle"
    with pytest.raises(BundleError, match="r00000"):
        _export(ws, out)
    _assert_nothing_created(out)


# ---- label overlay -------------------------------------------------------------------------------


def _renamed(program: SceneProgram, **extra: Any) -> SceneProgram:
    objs = []
    for o in program.objects:
        upd: dict[str, Any] = {"cls": f"{o.cls}_n", "name": f"{o.name}_n", "cls_source": "clip", "cls_confidence": 0.5}
        objs.append(o.model_copy(update=upd))
    if extra:
        objs[1] = objs[1].model_copy(update=extra)
    return program.copy_with(objects=objs)


def test_label_overlay_passes(viewer_ws: Workspace, tmp_path: Path) -> None:
    ws = _copy_ws(viewer_ws, tmp_path)
    program = SceneProgram.load(_proxy_dir(ws) / "scene_program.json")
    named = _renamed(program)
    _write_named(ws, named)
    out = _export(ws, tmp_path / "bundle")
    b = _bundle(out)
    assert b.labels_status == "applied"
    assert b.labels is not None and b.labels.labels_program_sha == named.sha()
    assert b.files[b.labels.file] == sha256_file(out / b.labels.file)
    labels = load_json(out / b.labels.file)
    assert labels[str(program.objects[0].id)]["name"] == f"{program.objects[0].name}_n"
    for o, e in zip(program.objects, b.objects, strict=True):
        assert (e.name, e.cls, e.cls_source, e.cls_confidence) == (f"{o.name}_n", f"{o.cls}_n", "clip", 0.5)
    assert b.program_sha == program.sha()
    assert {r.program_sha_form for r in b.rollouts} == {"current"}
    assert b.source.name_objects_manifest_sha == sha256_file(ws.artifacts / "name_objects" / SCENE / "manifest.json")


def test_label_overlay_fails(viewer_ws: Workspace, tmp_path: Path) -> None:
    ws = _copy_ws(viewer_ws, tmp_path)
    program = SceneProgram.load(_proxy_dir(ws) / "scene_program.json")
    _write_named(ws, _renamed(program, mass=99.0))
    out = _export(ws, tmp_path / "bundle")
    b = _bundle(out)
    assert b.labels_status.startswith("refused:") and "mass" in b.labels_status
    assert b.labels is None and not (out / "labels.json").exists()
    assert [(o.name, o.cls) for o in b.objects] == [(o.name, o.cls) for o in program.objects]


# ---- the output guard (C2) -----------------------------------------------------------------------


def _refused(ws: Workspace, out: Path, **kw: Any) -> None:
    existed = out.exists()
    before = _tree_hashes(out) if existed and out.is_dir() else None
    with pytest.raises(BundleError):
        _export(ws, out, **kw)
    if existed:
        assert _tree_hashes(out) == before
    else:
        _assert_nothing_created(out)


def test_out_guard_rejects_upstream(viewer_ws: Workspace, tmp_path: Path) -> None:
    ws = _copy_ws(viewer_ws, tmp_path)
    _refused(ws, _proxy_dir(ws), force=True)
    _refused(ws, ws.artifacts / "rollouts" / SCENE, force=True)


def test_out_guard_rejects_parent_of_upstream(viewer_ws: Workspace, tmp_path: Path) -> None:
    ws = _copy_ws(viewer_ws, tmp_path)
    _refused(ws, ws.artifacts / "proxy", force=True)
    _refused(ws, ws.root, force=True)


def test_out_guard_rejects_child_of_upstream(viewer_ws: Workspace, tmp_path: Path) -> None:
    ws = _copy_ws(viewer_ws, tmp_path)
    _refused(ws, _proxy_dir(ws) / "viewer")
    _refused(ws, ws.artifacts / "rollouts" / SCENE / "rollouts" / "bundle")


def test_out_guard_rejects_workspace_artifacts(viewer_ws: Workspace, tmp_path: Path) -> None:
    ws = _copy_ws(viewer_ws, tmp_path)
    _refused(ws, ws.artifacts / "viewer" / SCENE)
    _refused(ws, ws.artifacts, force=True)


def test_out_guard_rejects_data_dir(viewer_ws: Workspace, tmp_path: Path) -> None:
    ws = _copy_ws(viewer_ws, tmp_path)
    _refused(ws, ws.root / "data" / "bundle")
    with pytest.raises(BundleError):  # checked only: the repository's data/ is never written
        check_out_path(repo_root() / "data" / "_s5_never_created", [], ws, False)
    assert not (repo_root() / "data" / "_s5_never_created").exists()


def test_out_guard_rejects_input_root(viewer_ws: Workspace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pulled = tmp_path / "pulled"
    (pulled / "artifacts").mkdir(parents=True)
    monkeypatch.setenv("WORLD2_INPUT_ROOTS", str(pulled / "artifacts"))
    _refused(viewer_ws, pulled / "artifacts" / "viewer-probe")
    _refused(viewer_ws, pulled / "x")


def test_out_guard_allows_beside_workspace(viewer_ws: Workspace, tmp_path: Path) -> None:
    ws = _copy_ws(viewer_ws, tmp_path)
    out = _export(ws, ws.root / ".." / "bundle")
    assert out == (tmp_path / "bundle").resolve()
    assert (out / "bundle.json").exists()


def test_out_guard_rejects_tracked_path(viewer_ws: Workspace) -> None:
    out = repo_root() / "docs" / "_s5_never_created"
    with pytest.raises(BundleError, match="ignored"):
        _export(viewer_ws, out)
    assert not out.exists()


def test_out_guard_accepts_ignored_repo_path(viewer_ws: Workspace) -> None:
    out = repo_root() / "out" / "_s5_guard_probe"
    assert not out.exists()
    assert check_out_path(out, [], viewer_ws, False) == out.resolve()
    assert not out.exists()


def test_force_refuses_non_bundle_dir(viewer_ws: Workspace, tmp_path: Path) -> None:
    out = tmp_path / "bundle"
    out.mkdir()
    (out / "notes.txt").write_text("mine")
    _refused(viewer_ws, out, force=True)
    assert (out / "notes.txt").read_text() == "mine"


def test_force_replaces_bundle_dir(viewer_ws: Workspace, tmp_path: Path) -> None:
    out = tmp_path / "bundle"
    _export(viewer_ws, out, rollouts=1)
    with pytest.raises(BundleError, match="exists"):
        _export(viewer_ws, out)
    _export(viewer_ws, out, rollouts=2, force=True)
    assert len(_bundle(out).rollouts) == 2
    assert sorted(p.name for p in tmp_path.iterdir()) == ["bundle"]


def test_out_guard_fails_closed_without_git(
    viewer_ws: Workspace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "repo" / ".git").mkdir(parents=True)
    out = tmp_path / "repo" / "bundle"
    with monkeypatch.context() as m:

        def _no_git(*a: Any, **k: Any) -> Any:
            raise FileNotFoundError("git")

        m.setattr(guard.subprocess, "run", _no_git)
        with pytest.raises(BundleError, match="git"):
            check_out_path(out, [], viewer_ws, False)
    probe = subprocess.run(["git", "-C", str(tmp_path / "repo"), "check-ignore", "-q", "--", str(out)], check=False)
    assert probe.returncode not in (0, 1)
    with pytest.raises(BundleError, match="git"):
        check_out_path(out, [], viewer_ws, False)
    assert not out.exists()


def test_out_guard_allows_outside_repo(viewer_ws: Workspace, tmp_path: Path) -> None:
    assert check_out_path(tmp_path / "b", [], viewer_ws, False) == (tmp_path / "b").resolve()
    out = _export(viewer_ws, tmp_path / "b")
    assert (out / "bundle.json").exists()


# ---- the built viewer (ruling 29, I10) -----------------------------------------------------------


def _fake_dist(root: Path, js: str = "console.log(1)") -> Path:
    dist = root / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<!doctype html><title>v</title>")
    (dist / "assets" / "a.js").write_text(js)
    save_json(dist / "build-info.json", {"commit": "abc123", "dirty": True, "lock_sha256": "f" * 64})
    return dist


def test_missing_viewer_dist_fails_without_data_only(viewer_ws: Workspace, tmp_path: Path) -> None:
    out = tmp_path / "bundle"
    with pytest.raises(BundleError, match=r"index\.html"):
        _export(viewer_ws, out, data_only=False, viewer_dist=tmp_path / "nodist")
    _assert_nothing_created(out)


def test_dist_without_build_info_refused(viewer_ws: Workspace, tmp_path: Path) -> None:
    dist = _fake_dist(tmp_path)
    (dist / "build-info.json").unlink()
    out = tmp_path / "bundle"
    with pytest.raises(BundleError, match=r"build-info\.json"):
        _export(viewer_ws, out, data_only=False, viewer_dist=dist)
    _assert_nothing_created(out)


def test_viewer_block_hashes_dist(viewer_ws: Workspace, tmp_path: Path) -> None:
    dist = _fake_dist(tmp_path / "v1")
    out = _export(viewer_ws, tmp_path / "bundle", data_only=False, viewer_dist=dist)
    b = _bundle(out)
    assert b.viewer is not None
    assert set(b.viewer.files) == {"index.html", "assets/a.js", "build-info.json"}
    for rel, sha in b.viewer.files.items():
        assert sha == sha256_file(dist / rel) == sha256_file(out / rel)
    assert (b.viewer.lock_sha256, b.viewer.build_commit, b.viewer.build_dirty) == ("f" * 64, "abc123", True)
    assert not set(b.viewer.files) & set(b.files)
    dist2 = _fake_dist(tmp_path / "v2", js="console.log(2)")
    out2 = _export(viewer_ws, tmp_path / "bundle2", data_only=False, viewer_dist=dist2)
    assert sha256_file(out2 / "bundle.json") != sha256_file(out / "bundle.json")
    assert _bundle(out2).files == b.files


def test_a_non_finite_rollout_value_is_refused_by_rollout_and_field(tmp_path: Path) -> None:
    """S5 final review A-I3 (deferred 67): NaN in a track is a `refused:` BundleError, not a bare ValueError."""
    from world2.viewer.tracks import write_track

    path = tmp_path / "tracks" / "r00007.json"
    with pytest.raises(BundleError, match=r"rollout r00007: robot_base holds a non-finite value"):
        write_track(path, {"t": [0.0, 1.0], "robot_base": [[0.0, float("nan")]], "blocked": [False, False]})
    assert not path.exists()


def test_a_failed_install_puts_the_old_bundle_back(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """S5 final review A-M1 (deferred 66): if the new folder cannot take the bundle's name, the old one gets it back."""
    from world2.viewer.bundle import _install

    out, tmp = tmp_path / "bundle", tmp_path / ".bundle.tmp"
    out.mkdir()
    (out / "bundle.json").write_text("old", encoding="utf-8")
    tmp.mkdir()
    (tmp / "bundle.json").write_text("new", encoding="utf-8")
    real = Path.rename

    def rename(self: Path, target: Any) -> Path:
        if self == tmp:
            raise OSError("cannot rename")
        return real(self, target)

    monkeypatch.setattr(Path, "rename", rename)
    with pytest.raises(OSError, match="cannot rename"):
        _install(tmp, out)
    assert (out / "bundle.json").read_text(encoding="utf-8") == "old"
    assert sorted(p.name for p in tmp_path.iterdir()) == [".bundle.tmp", "bundle"]


def test_an_incomplete_rollout_folder_is_skipped_with_a_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """S5 final review A-M11: a rollout folder lacking a file is left out and named in the log, not silently."""
    from world2.viewer.tracks import ROLLOUT_FILES, rollout_dirs

    for name, files in (("r00000", ROLLOUT_FILES), ("r00001", ROLLOUT_FILES[:2])):
        d = tmp_path / "rollouts" / name
        d.mkdir(parents=True)
        for f in files:
            (d / f).write_bytes(b"x")
    with caplog.at_level("WARNING", logger="world2"):
        dirs = rollout_dirs(tmp_path)
    assert [d.name for d in dirs] == ["r00000"]
    assert "r00001" in caplog.text and "meta.json" in caplog.text
    assert "r00000" not in caplog.text
