"""``world2 edit``, the scan mode of the ``edit`` stage and ``world2 edit-pick`` (S3 Task 5; S3-A2, S3-A10)."""

from __future__ import annotations

import json
import math
import re
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch
from typer.testing import CliRunner

from world2 import stages
from world2.capture.synthetic import SimRoomSpec
from world2.cli import app
from world2.common.budget import TimeBudget
from world2.common.io import load_json, save_json, sha256_file
from world2.common.paths import Workspace
from world2.kaggle.artifacts import HISTORY
from world2.proxy.edit import EditFile, MoveOp, RemoveOp, apply_edits, placement_report
from world2.proxy.program import SceneProgram
from world2.recon.gaussians import GaussianSet

SCENE = "simroom"
BOX_MOVE = {"op": "move", "id": 7, "by": {"dpos": [0.6, -0.6]}}
EDIT_O = ["renderer=cpu", "image_w=48", "image_h=36", "orbit_views=2", "drive_frames=8", "fps=8"]
SCAN_O = ["renderer=cpu", "scan_views=2", "scan_w=32", "scan_h=24", "scan_candidates=8"]

Writer = Callable[[Path, SceneProgram, GaussianSet, str], Path]
Src = tuple[SceneProgram, GaussianSet, Writer]
Scanned = tuple[Path, Any, list[set[int]]]  # workspace, CLI result, IDs removed per edit_splats call
runner = CliRunner()


def _opts(over: list[str]) -> list[str]:
    return [a for o in over for a in ("-o", o)]


def _raw(program: SceneProgram, name: str, ops: list[dict[str, Any]]) -> dict[str, Any]:
    sha = program.sha()
    return {"schema": "world2.edits/1", "scene": program.name, "name": name, "base_program_sha": sha, "ops": ops}


def _write_raw(path: Path, raw: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(raw), encoding="utf-8")
    return path


def _edit(root: Path, edits: Path, over: list[str] | None = None) -> Any:
    args = ["edit", "--scene", SCENE, "--edits", str(edits), "--workspace", str(root), *_opts(over or EDIT_O)]
    return runner.invoke(app, args)


def _scan(root: Path, over: list[str] | None = None) -> Any:
    return runner.invoke(app, ["edit", "--scene", SCENE, "--scan", "--workspace", str(root), *_opts(over or SCAN_O)])


def _drop(splats: GaussianSet, ids: set[int] | None = None) -> GaussianSet:
    """``splats`` without the rows of ``ids`` (every object row when ``None``); ``meta`` is kept."""
    keep = splats.object_ids == -1 if ids is None else ~torch.isin(splats.object_ids, torch.tensor(sorted(ids)))
    return splats.subset(torch.nonzero(keep).squeeze(1))


def _scan_cfg(**over: Any) -> dict[str, Any]:
    cfg = stages.load_stage_config("edit", SCENE, [*SCAN_O, "scan=true"])
    cfg.update(over)
    return cfg


def _stage_dir(root: Path) -> Path:
    return root / "artifacts" / "edit" / SCENE


def _canon(v: Any) -> str:
    return json.dumps(v, sort_keys=True, separators=(",", ":"))


@pytest.fixture(scope="module")
def src(edit_room: tuple[SimRoomSpec, SceneProgram, GaussianSet], proxy_artifact: Writer) -> Src:
    return edit_room[1], edit_room[2], proxy_artifact


@pytest.fixture(scope="module")
def demo(tmp_path_factory: pytest.TempPathFactory, src: Src) -> tuple[Path, Any]:
    """A workspace with the proxy and the complete edit ``a`` (box moved), run through ``world2 edit``."""
    program, splats, write = src
    root = tmp_path_factory.mktemp("demo_ws")
    write(root, program, splats, SCENE)
    path = EditFile.model_validate(_raw(program, "a", [BOX_MOVE]))
    path.save(root / "edits" / "a.json")
    return root, _edit(root, root / "edits" / "a.json")


def _spy(monkeypatch: pytest.MonkeyPatch) -> list[set[int]]:
    import world2.render.edit as redit

    calls: list[set[int]] = []
    real = redit.edit_splats

    def spy(splats: GaussianSet, before: SceneProgram, after: SceneProgram) -> Any:
        calls.append({o.id for o in before.objects} - {o.id for o in after.objects})
        return real(splats, before, after)

    monkeypatch.setattr(redit, "edit_splats", spy)
    return calls


@pytest.fixture(scope="module")
def scanned(tmp_path_factory: pytest.TempPathFactory, demo: tuple[Path, Any], src: Src) -> Scanned:
    """A copy of the demo workspace whose proxy splat lost the cabinet's rows (ID 3), then ``world2 edit --scan``.

    One scan serves the ranking, the index and the no-Gaussians tests (the module's time ceiling is 4 s).
    """
    root = tmp_path_factory.mktemp("scan_ws") / "ws"
    shutil.copytree(demo[0], root)
    _drop(src[1], {3}).save_pt(root / "artifacts" / "proxy" / SCENE / "splats.pt")
    with pytest.MonkeyPatch.context() as mp:
        calls = _spy(mp)
        res = _scan(root)
    return root, res, calls


# ---- validation (exit 2, nothing written) ------------------------------------------------------------------


def _bad_hash(raw: dict[str, Any]) -> None:
    raw["base_program_sha"] = "0" * 64


def _unknown_id(raw: dict[str, Any]) -> None:
    raw["ops"] = [{"op": "move", "id": 99, "by": {"dpos": [0.1, 0.0]}}]


def _to_and_by(raw: dict[str, Any]) -> None:
    raw["ops"] = [{"op": "move", "id": 7, "to": {"pos": [0.0, 0.0]}, "by": {"dpos": [0.1, 0.0]}}]


def _top_field(raw: dict[str, Any]) -> None:
    raw["colour"] = "red"


def _shape_field(raw: dict[str, Any]) -> None:
    obj = {
        "name": "crate",
        "cls": "box",
        "shape": {"type": "box", "size": [0.3, 0.3, 0.3], "radius": 0.1},
        "pose": {"pos": [0.0, 1.0, 0.15]},
    }
    raw["ops"] = [{"op": "add", "object": obj}]


@pytest.mark.parametrize(
    ("mutate", "needle"),
    [
        (_bad_hash, "base_program_sha"),
        (_unknown_id, "unknown ID 99"),
        (_to_and_by, "exactly one of 'to' and 'by'"),
        (_top_field, "colour"),
        (_shape_field, "radius"),
    ],
    ids=["wrong_hash", "unknown_id", "to_and_by", "top_level_field", "nested_shape_field"],
)
def test_bad_edit_file_exits_2_and_writes_nothing(
    tmp_path: Path, src: Src, mutate: Callable[[dict[str, Any]], None], needle: str
) -> None:
    program, splats, write = src
    write(tmp_path, program, splats, SCENE)
    raw = _raw(program, "bad", [BOX_MOVE])
    mutate(raw)
    res = _edit(tmp_path, _write_raw(tmp_path / "edits" / "bad.json", raw))
    assert res.exit_code == 2, res.output
    assert needle in res.output
    assert not (tmp_path / "artifacts" / "edit").exists()


def test_both_or_neither_flag_exits_2(tmp_path: Path, src: Src) -> None:
    program, splats, write = src
    write(tmp_path, program, splats, SCENE)
    path = EditFile.model_validate(_raw(program, "a", [BOX_MOVE]))
    path.save(tmp_path / "a.json")
    both = ["edit", "--scene", SCENE, "--edits", str(tmp_path / "a.json"), "--scan", "--workspace", str(tmp_path)]
    neither = ["edit", "--scene", SCENE, "--workspace", str(tmp_path)]
    for args in (both, neither):
        res = runner.invoke(app, args)
        assert res.exit_code == 2, res.output
        assert "exactly one of --edits and --scan" in res.output
    assert not (tmp_path / "artifacts" / "edit").exists()


def test_edit_mode_overrides_end_with_scan_false(tmp_path: Path, src: Src, monkeypatch: pytest.MonkeyPatch) -> None:
    """Task 6 ruling 5: in edit mode a user ``-o scan=true`` cannot win (no real stage run)."""
    program, splats, write = src
    write(tmp_path, program, splats, SCENE)
    path = tmp_path / "a.json"
    EditFile.model_validate(_raw(program, "a", [BOX_MOVE])).save(path)
    seen: list[dict[str, Any]] = []

    def fake_run(stage: str, scene: str, cfg: dict[str, Any], ws: Any, budget: Any) -> dict[str, Any]:
        seen.append(cfg)
        raise RuntimeError("captured")

    monkeypatch.setattr(stages, "run", fake_run)
    res = _edit(tmp_path, path, [*EDIT_O, "scan=true"])
    assert res.exit_code == 1, res.output
    assert len(seen) == 1 and seen[0]["scan"] is False
    assert seen[0]["edits"] == str(path.resolve())


def test_missing_proxy_exits_2(tmp_path: Path, src: Src) -> None:
    program = src[0]
    path = EditFile.model_validate(_raw(program, "a", [BOX_MOVE]))
    path.save(tmp_path / "a.json")
    for res in (_edit(tmp_path, tmp_path / "a.json"), _scan(tmp_path)):
        assert res.exit_code == 2, res.output
        assert "no proxy" in res.output
    assert not (tmp_path / "artifacts" / "edit").exists()


def test_missing_edit_file_exits_2(tmp_path: Path, src: Src) -> None:
    program, splats, write = src
    write(tmp_path, program, splats, SCENE)
    res = _edit(tmp_path, tmp_path / "nope.json")
    assert res.exit_code == 2, res.output
    assert "nope.json" in res.output
    assert not (tmp_path / "artifacts" / "edit").exists()


def test_edit_help_shows_the_dedicated_command() -> None:
    res = runner.invoke(app, ["edit", "--help"])
    assert res.exit_code == 0
    # rich styles the option names when colour is forced (GITHUB_ACTIONS, FORCE_COLOR): match the plain text
    plain = re.sub(r"\x1b\[[0-9;]*m", "", res.output)
    assert "--edits" in plain and "--scan" in plain


# ---- one edit -----------------------------------------------------------------------------------------------


@pytest.mark.slow
def test_incomplete_edit_exits_1(tmp_path: Path, src: Src, monkeypatch: pytest.MonkeyPatch) -> None:
    import world2.common.io as io

    real = io.write_mp4

    def skip_compare(path: Path | str, frames: Any, fps: int = 24) -> Path:
        if Path(path).name == "compare.mp4":
            return Path(path)
        return real(path, frames, fps)

    monkeypatch.setattr(io, "write_mp4", skip_compare)
    program, splats, write = src
    write(tmp_path, program, splats, SCENE)
    EditFile.model_validate(_raw(program, "r", [BOX_MOVE])).save(tmp_path / "r.json")
    cheap = ["renderer=cpu", "image_w=24", "image_h=18", "orbit_views=2", "drive_frames=4", "fps=4", "settle_s=0.5"]
    res = _edit(tmp_path, tmp_path / "r.json", cheap)
    assert res.exit_code == 1, res.output
    assert "missing:compare.mp4" in res.output
    assert load_json(_stage_dir(tmp_path) / "manifest.json")["status"] == "partial"


@pytest.mark.slow
def test_good_edit_exits_0_and_prints_gates(demo: tuple[Path, Any]) -> None:
    root, res = demo
    assert res.exit_code == 0, res.output
    out = res.output
    assert str(_stage_dir(root) / "a") in out
    assert "renderer cpu" in out and "device cpu" in out
    m = load_json(_stage_dir(root) / "a" / "metrics.json")
    assert m["complete"] is True
    for key in ("source_unchanged", "locality_psnr_min_db", "settle_penetration_m", "determinism"):
        assert f"{key} {m['gates'][key]}" in out
    assert f"not_measured {m['gates']['not_measured']}" in out


def test_kernel_forwards_renderer_override(tmp_path: Path) -> None:
    from world2.kaggle.cli import kaggle_user, render_kernel, upstream_slug

    f = render_kernel("edit", "mipnerf360_room", overrides=["renderer=gsplat"], out_root=tmp_path)
    script = (f / "run.py").read_text(encoding="utf-8")
    assert "NEEDS_GPU_STACK = True" in script
    line = next(ln for ln in script.splitlines() if ln.startswith("OVERRIDES = "))
    assert '"renderer=gsplat"' in line
    meta = load_json(f / "kernel-metadata.json")
    assert meta["kernel_sources"] == [f"{kaggle_user()}/{upstream_slug('proxy', 'mipnerf360_room', '')}"]
    assert meta["enable_gpu"] == "true"


# ---- scan --------------------------------------------------------------------------------------------------


@pytest.mark.slow
def test_scan_ranks_evaluable_objects(scanned: Scanned, src: Src) -> None:
    root, res, _ = scanned
    assert res.exit_code == 0, res.output
    s = load_json(_stage_dir(root) / "scan.json")
    rows = {r["id"]: r for r in s["objects"]}
    assert sorted(rows) == sorted(o.id for o in src[0].objects)
    evaluable = {i for i, r in rows.items() if r["evaluable"]}
    assert evaluable and set(s["ranked"]) == evaluable and len(s["ranked"]) == len(evaluable)
    locs = [rows[i]["locality_min_db"] for i in s["ranked"]]
    assert locs == sorted(locs, reverse=True)
    for key in ("missing", "zero_gaussians", "skipped"):
        assert isinstance(s[key], list)
    assert s["n_evaluable"] == len(evaluable)
    assert 0.0 <= s["pass_rate"] <= 1.0
    assert s["candidates_per_object"] == 8
    for r in rows.values():
        n = r["candidates_searched"]
        assert isinstance(n, int) and 0 <= n <= 8
        if r["move_target"] is None and r["evaluable"] and src[0].object_by_id(r["id"]).mobility != "articulated":
            assert n == 8
    assert s["order_check_id"] == s["ranked"][0]
    assert s["order_check_psnr_db"] == 100.0
    assert s["renderer"] == "cpu" and s["device"] == "cpu"
    assert s["complete"] is True and s["incomplete_reason"] == []
    # no per-edit dir; _history holds the demo run's record, which the scan's run moved aside
    assert not [p for p in _stage_dir(root).iterdir() if p.is_dir() and p.name not in ("a", HISTORY)]


@pytest.mark.slow
def test_scan_keeps_edit_index(scanned: Scanned, demo: tuple[Path, Any]) -> None:
    root = scanned[0]
    index = load_json(_stage_dir(root) / "metrics.json")
    before = load_json(_stage_dir(demo[0]) / "metrics.json")
    assert _canon(index["edits"]["a"]) == _canon(before["edits"]["a"])
    s = load_json(_stage_dir(root) / "scan.json")
    assert index["scan"]["pass_rate"] == s["pass_rate"]
    assert set(index["scan"]) == {"n_evaluable", "n_pass", "pass_rate", "demo_ready", "complete", "renderer", "device"}
    assert index["complete"] is True
    assert load_json(_stage_dir(root) / "manifest.json")["status"] == "done"
    # final review I1: the top-level `complete`/`inputs` now describe the scan, labelled by `last_run`; the
    # top-level `gates` and `gates_of` still name the edit they copy
    assert before["last_run"] == "edit:a" and index["last_run"] == "scan"
    assert index["gates_of"] == before["gates_of"] == "a"
    assert _canon(index["gates"]) == _canon(before["gates"])


def test_scan_no_evaluable(tmp_path: Path, src: Src, monkeypatch: pytest.MonkeyPatch) -> None:
    program, splats, write = src
    write(tmp_path, program, _drop(splats), SCENE)
    calls = _spy(monkeypatch)
    res = _scan(tmp_path)
    assert res.exit_code == 1, res.output
    assert calls == []
    s = load_json(_stage_dir(tmp_path) / "scan.json")
    ids = sorted(o.id for o in program.objects)
    assert s["pass_rate"] is None and s["complete"] is False
    assert s["incomplete_reason"] == ["scan_no_evaluable"]
    assert s["skipped"] == [{"id": i, "reason": "no_gaussians"} for i in ids]
    assert s["zero_gaussians"] == ids and s["ranked"] == [] and s["demo_ready"] is False
    assert s["order_check_psnr_db"] is None and s["order_check_id"] is None


@pytest.mark.slow
def test_scan_skips_object_without_gaussians(scanned: Scanned, src: Src) -> None:
    root, res, calls = scanned
    program = src[0]
    assert res.exit_code == 0, res.output
    s = load_json(_stage_dir(root) / "scan.json")
    assert s["skipped"] == [{"id": 3, "reason": "no_gaussians"}]
    assert s["zero_gaussians"] == [3] and s["missing"] == [3]
    assert {3} not in calls
    others = sorted(o.id for o in program.objects if o.id != 3)
    assert sorted(next(iter(c)) for c in calls) == others
    rows = {r["id"]: r for r in s["objects"]}
    assert rows[3]["evaluable"] is False and rows[3]["reason"] == "no_gaussians" and rows[3]["n_gaussians"] == 0
    assert all(rows[i]["n_gaussians"] > 0 for i in others)


@pytest.mark.slow
def test_failed_scan_after_demo_is_not_done(tmp_path: Path, demo: tuple[Path, Any], src: Src) -> None:
    root = tmp_path / "ws"
    shutil.copytree(demo[0], root)
    before = load_json(_stage_dir(root) / "metrics.json")["edits"]["a"]
    _drop(src[1]).save_pt(root / "artifacts" / "proxy" / SCENE / "splats.pt")
    res = _scan(root)
    assert res.exit_code == 1, res.output
    index = load_json(_stage_dir(root) / "metrics.json")
    assert index["complete"] is False and index["scan"]["complete"] is False
    assert load_json(_stage_dir(root) / "manifest.json")["status"] != "done"
    assert _canon(index["edits"]["a"]) == _canon(before)


def test_failed_fresh_scan_is_not_done(tmp_path: Path, src: Src) -> None:
    program, splats, write = src
    write(tmp_path, program, _drop(splats), SCENE)
    index = stages.run("edit", SCENE, _scan_cfg(), Workspace(tmp_path), TimeBudget.unlimited())
    assert index["complete"] is False and index["edits"] == {}
    assert load_json(_stage_dir(tmp_path) / "manifest.json")["status"] != "done"
    assert _scan(tmp_path).exit_code == 1


class _StopAfterFirst(TimeBudget):
    """``should_stop`` is false at the first check and true from the second on."""

    def __init__(self) -> None:
        super().__init__()
        self.checks = 0

    def should_stop(self) -> bool:
        self.checks += 1
        return self.checks > 1


class _TimeLeftFalls(TimeBudget):
    """Never ``should_stop``; ``remaining()`` is unlimited at the first call, then a millisecond."""

    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    def should_stop(self) -> bool:
        return False

    def remaining(self) -> float:
        self.calls += 1
        return math.inf if self.calls == 1 else 1e-3


@pytest.mark.slow
def test_scan_budget_checked_per_object(tmp_path: Path, src: Src) -> None:
    program, splats, write = src
    write(tmp_path, program, splats, SCENE)
    index = stages.run("edit", SCENE, _scan_cfg(), Workspace(tmp_path), _StopAfterFirst())
    s = load_json(_stage_dir(tmp_path) / "scan.json")
    first = min(o.id for o in program.objects)
    assert [r["id"] for r in s["objects"]] == [first]
    assert "time_budget" in s["incomplete_reason"] and s["complete"] is False
    assert index["complete"] is False


def test_scan_skips_object_longer_than_time_left(tmp_path: Path, src: Src) -> None:
    """The second object is not started when the time left is below the first object's measured time."""
    program, splats, write = src
    write(tmp_path, program, splats, SCENE)
    b = _TimeLeftFalls()
    stages.run("edit", SCENE, _scan_cfg(), Workspace(tmp_path), b)
    s = load_json(_stage_dir(tmp_path) / "scan.json")
    assert len(s["objects"]) == 1 and s["incomplete_reason"][0] == "time_budget"
    assert b.calls >= 2


# ---- edit-pick ---------------------------------------------------------------------------------------------


@pytest.mark.slow
def test_pick_writes_valid_demo_file(scanned: Scanned, tmp_path: Path) -> None:
    root = scanned[0]
    scan = _stage_dir(root) / "scan.json"
    prog_path = root / "artifacts" / "proxy" / SCENE / "scene_program.json"
    out = tmp_path / "configs" / "edits" / SCENE / "demo.json"
    args = ["edit-pick", "--scan", str(scan), "--program", str(prog_path), "--scene", SCENE, "--out", str(out)]
    res = runner.invoke(app, args)
    assert res.exit_code == 0, res.output
    program = SceneProgram.load(prog_path)
    f = EditFile.load(out)
    assert f.name == "demo" and f.scene == program.name and f.base_program_sha == program.sha()
    move, remove = f.ops
    assert isinstance(move, MoveOp) and isinstance(remove, RemoveOp)
    assert move.to is not None and move.by is None
    s = load_json(scan)
    r = s["ranked"]  # R2-fix: the first pair in (i + j, i) order whose whole file passes the dry plan
    assert move.id in r and remove.id in r and move.id != remove.id
    assert "dry plan: orbit" in res.output and "drive none" in res.output
    after = apply_edits(program, f)
    assert placement_report(after, [move.id])["possible"] is True
    side = load_json(out.with_name("demo.ranked.json"))  # fix B: the ranked list travels beside the edit file
    assert side == {
        "schema": "world2.edit-ranked/1",
        "scene": SCENE,
        "scan_sha256": sha256_file(scan),
        "program_sha": program.sha(),
        "ranked": s["ranked"],
    }
    text = out.with_name("demo.ranked.json").read_text()
    assert str(tmp_path) not in text and str(root) not in text and "scan.json" not in text  # no path, only hashes


def test_pick_exits_1_when_not_demo_ready(tmp_path: Path, src: Src) -> None:
    program = src[0]
    prog_path = tmp_path / "scene_program.json"
    program.save(prog_path)
    row = {"id": 7, "name": "box", "cls": "box", "n_gaussians": 24, "locality_min_db": 50.0, "residue": None}
    rows = [{**row, "evaluable": True, "reason": None, "move_target": [0.0, 1.0, 0.2], "candidates_searched": 1}]
    scan = {"objects": rows, "ranked": [7], "n_evaluable": 1, "n_pass": 1, "pass_rate": 1.0, "demo_ready": False}
    save_json(tmp_path / "scan.json", scan)
    out = tmp_path / "demo.json"
    args = ["edit-pick", "--scan", str(tmp_path / "scan.json"), "--program", str(prog_path), "--scene", SCENE]
    res = runner.invoke(app, [*args, "--out", str(out)])
    assert res.exit_code == 1, res.output
    assert "fewer than two evaluable objects: R2 is not pushed" in res.output
    assert not out.exists() and not (tmp_path / "demo.ranked.json").exists()
