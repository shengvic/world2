"""Height-aware edit planning, the CPU dry plan and the demo pick (S3 §5.4, §5.6; ruling R2-fix)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from typer.testing import CliRunner

from world2.capture.synthetic import SimRoomSpec, make_simroom
from world2.cli import app
from world2.common.budget import TimeBudget
from world2.common.io import load_json
from world2.common.paths import Workspace
from world2.proxy.edit import EditFile, MoveOp, RemoveOp
from world2.proxy.program import BoxShape, Pose, SceneObject, SceneProgram
from world2.sim.occupancy import occupancy_from_program
from world2.sim.rollout import RolloutConfig, camera_grid, robot_grid

SCENE = "simroom"
runner = CliRunner()
# SHA-256 of ``occupied.tobytes()`` of the default grids of the SimRoom program below, taken at BASE f1c56e0
BASE_HASHES = {
    "occupancy": "cd86e83ae140c56ff80272008bad1af03e1bd15330f788aec630e713a28f4971",
    "camera": "46164d5159fc362a620bbc038a33941d3fb5b2287fbcff5b0bb98ad9cd062ef8",
    "robot": "388159b3be53d1bbbb0f3ab0014d4a16a1153ba88cfbc0ed0f53850bafa2e7bb",
}
CUP = {
    "op": "add",
    "object": {"name": "cup", "cls": "box", "shape": {"type": "box", "size": [0.2, 0.2, 0.2]},
               "pose": {"pos": [0.0, -0.4, 0.55]}, "mobility": "dynamic"},
}  # fmt: skip
FAST_EDIT = ["image_w=48", "image_h=36", "orbit_views=8", "drive_frames=8", "fps=8", "settle_s=0.5"]


def _sha(grid: Any) -> str:
    return hashlib.sha256(grid.occupied.tobytes()).hexdigest()


def _with_box(
    program: SceneProgram, oid: int, xy: tuple[float, float], z0: float, z1: float, size: float = 0.4
) -> SceneProgram:
    """``program`` plus a static box ``oid`` at ``xy`` spanning ``z0 … z1`` (it may float)."""
    box = SceneObject(
        id=oid,
        name=f"probe_{oid}",
        cls="box",
        shape=BoxShape(size=[size, size, z1 - z0]),
        pose=Pose(pos=[xy[0], xy[1], (z0 + z1) / 2]),
    )
    return program.copy_with(objects=[*program.objects, box])


def _edits(program: SceneProgram, ops: list[dict[str, Any]], name: str = "p") -> EditFile:
    raw = {"schema": "world2.edits/1", "scene": program.name, "name": name, "base_program_sha": program.sha()}
    return EditFile.model_validate({**raw, "ops": ops})


def _occupied(grid: Any, xy: tuple[float, float]) -> bool:
    return not grid.is_free(np.asarray(xy, dtype=np.float64))


# ---- grids -----------------------------------------------------------------------------------------------------


def test_default_grids_byte_equal_to_base() -> None:
    p = make_simroom(SimRoomSpec(spacing=0.25, image_w=48, image_h=36, n_ring=4, n_corner=0)).program
    got = {"occupancy": _sha(occupancy_from_program(p)), "camera": _sha(camera_grid(p)), "robot": _sha(robot_grid(p))}
    assert got == BASE_HASHES


def test_low_box_does_not_block_eye_band_but_site_object_does(edit_room: Any) -> None:
    from world2.render.edit_clips import edit_camera_grids

    _, program, _ = edit_room
    p = _with_box(program, 50, (-1.5, -0.5), 0.0, 0.4)
    eye = 1.2
    assert _occupied(camera_grid(p), (-1.5, -0.5))  # today: every footprint counts
    assert not _occupied(camera_grid(p, eye_z=eye), (-1.5, -0.5))  # 0.0-0.4 m misses 1.05-1.35 m
    assert _occupied(camera_grid(p, eye_z=eye, always=(50,)), (-1.5, -0.5))
    raised = _with_box(program, 51, (-1.5, -0.5), 1.1, 1.5)
    assert _occupied(camera_grid(raised, eye_z=eye), (-1.5, -0.5))  # a box in the band still counts
    after = p.copy_with(objects=[o for o in p.objects if o.id != 50])
    after = after.copy_with(meta={**after.meta, "edit": {"ops": [{"kind": "remove", "id": 50}], "created": {}}})
    gb, _ = edit_camera_grids(p, after, eye)
    assert _occupied(gb, (-1.5, -0.5))  # the removed object is a site object: it always counts


def test_orbit_eye_with_no_free_cell_is_dropped(edit_room: Any) -> None:
    from world2.proxy.edit import apply_edits, edited_ids
    from world2.render.edit_clips import ClipConfig, edit_site, orbit_cameras

    _, program, _ = edit_room
    wall = _with_box(program, 60, (0.0, 0.0), 0.0, 2.6, size=12.0)  # covers the room at every eye height
    after = apply_edits(wall, _edits(wall, [{"op": "remove", "id": 7}]))
    cfg = ClipConfig(orbit_views=8)
    centre, radius, height = edit_site(wall, after, edited_ids(wall, after), cfg)
    cams, dropped = orbit_cameras(wall, after, centre, radius, height, cfg)
    assert cams == [] and dropped == 8  # never placed on the centre


def test_floating_box_above_body_top_does_not_block_robot(edit_room: Any) -> None:
    from world2.eval.edit_plan import drive_clearance, drive_grids
    from world2.proxy.compile_mjcf import builtin_body_top

    _, program, _ = edit_room
    assert builtin_body_top(program.robots[0]) == pytest.approx(0.40)
    c = drive_clearance(program)
    assert c == pytest.approx(0.45)
    high = _with_box(program, 70, (-1.5, -0.5), 0.5, 0.9)
    at_top = _with_box(program, 71, (-1.5, -0.5), 0.40, 0.9)
    assert _occupied(robot_grid(high), (-1.5, -0.5))  # today
    assert not _occupied(robot_grid(high, clearance=c), (-1.5, -0.5))
    assert _occupied(robot_grid(at_top, clearance=c), (-1.5, -0.5))
    plan, cam = drive_grids(high, None, follow=False)
    assert cam is None and not _occupied(plan, (-1.5, -0.5))


def test_follow_grid_or_of_body_and_eye_height_camera(edit_room: Any) -> None:
    from world2.eval.edit_plan import drive_grids
    from world2.sim.cameras import FOLLOW_UP_M

    _, program, _ = edit_room
    rcfg = RolloutConfig(camera="follow")
    plan, cam = drive_grids(program, rcfg, follow=True)
    assert cam is not None
    assert np.array_equal(cam.occupied, camera_grid(program, eye_z=FOLLOW_UP_M).occupied)
    body = robot_grid(program, clearance=0.45)
    assert np.array_equal(plan.occupied, body.occupied | cam.occupied)
    start = program.robots[0].pose.pos[:2]
    assert cam.is_free(np.asarray(start)) and plan.is_free(np.asarray(start))
    plan_first, cam_first = drive_grids(program, RolloutConfig(camera="first"), follow=True)
    assert cam_first is None and np.array_equal(plan_first.occupied, body.occupied)


def test_non_builtin_robot_keeps_todays_grid(edit_room: Any) -> None:
    from world2.eval.edit_plan import drive_clearance, drive_grids

    _, program, _ = edit_room
    other = program.copy_with(robots=[program.robots[0].model_copy(update={"model": "menagerie:other"})])
    assert drive_clearance(other) is None
    plan, cam = drive_grids(other, RolloutConfig(camera="follow"), follow=True)
    assert cam is None and np.array_equal(plan.occupied, robot_grid(other).occupied)


# ---- edit-pick ---------------------------------------------------------------------------------------------


def _scan_for(program: SceneProgram, ranked: list[int], no_target: tuple[int, ...] = ()) -> dict[str, Any]:
    rows = []
    for oid in ranked:
        o = program.object_by_id(oid)
        tgt = None if oid in no_target else [o.pose.pos[0], o.pose.pos[1], o.pose.pos[2]]
        rows.append({"id": oid, "evaluable": True, "move_target": tgt})
    return {"objects": rows, "ranked": ranked, "n_evaluable": len(ranked), "n_pass": len(ranked), "demo_ready": True}


def test_pair_order() -> None:
    from world2.eval.edit_pick import pair_order

    assert pair_order(3) == [(0, 1), (1, 0), (0, 2), (2, 0), (1, 2), (2, 1)]


def test_pick_skips_undrivable_top_pair(edit_room: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    from world2.eval import edit_plan as eplan
    from world2.eval.edit_pick import pick_demo

    _, program, _ = edit_room
    seen: list[tuple[int, int]] = []

    def fake(before: SceneProgram, f: EditFile, cfg: dict[str, Any]) -> dict[str, Any]:
        mv, rm = (int(getattr(op, "id", -1)) for op in f.ops)
        seen.append((mv, rm))
        ok = (mv, rm) == (6, 7)
        orbit = {"kept": 24, "dropped": 0, "minimum": 12, "pass": True}
        return {"orbit": orbit, "drive": {"reason": "none" if ok else "drive_no_route"}, "pass": ok}

    monkeypatch.setattr(eplan, "plan_edit", fake)
    log: list[str] = []
    pick = pick_demo(_scan_for(program, [7, 6, 4]), program, "demo", {}, log=log.append)
    assert (pick.move, pick.remove) == (6, 7) and seen == [(7, 6), (6, 7)]
    assert pick.rejected == [{"move": 7, "remove": 6, "reason": "drive_no_route"}] and pick.dry_plans == 2
    assert log == ["rejected move 7 remove 6: drive_no_route"]
    move, remove = pick.edits.ops
    assert isinstance(move, MoveOp) and isinstance(remove, RemoveOp) and (move.id, remove.id) == (6, 7)


def test_pick_cheap_checks_and_not_ready(edit_room: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    from world2.eval import edit_plan as eplan
    from world2.eval.edit_pick import NotDemoReadyError, pick_demo

    _, program, _ = edit_room
    calls: list[int] = []

    def never(before: SceneProgram, f: EditFile, cfg: dict[str, Any]) -> dict[str, Any]:
        calls.append(1)
        return {"orbit": {"kept": 3, "dropped": 21, "minimum": 12, "pass": False}, "drive": None, "pass": False}

    monkeypatch.setattr(eplan, "plan_edit", never)
    with pytest.raises(NotDemoReadyError, match="6 pairs tried, 4 dry plans") as e:
        pick_demo(_scan_for(program, [7, 6, 4], no_target=(6,)), program, "demo", {})
    reasons = [(r["move"], r["reason"]) for r in e.value.rejected]
    assert reasons[1] == (6, "no_move_target") and reasons[0] == (7, "orbit_too_few_views (3 of 24, minimum 12)")
    assert len(calls) == 4  # the two pairs moving 6 never reach a dry plan
    with pytest.raises(NotDemoReadyError, match="cap 2"):
        pick_demo(_scan_for(program, [7, 6, 4]), program, "demo", {}, max_plans=2)


# ---- critic objects ---------------------------------------------------------------------------------------------


def test_critic_objects_skip_unplaceable(edit_room: Any) -> None:
    from world2.eval import edit_critic as crit

    _, program, _ = edit_room
    p = _with_box(program, 80, (-1.5, -0.5), 1.0, 1.3)  # floats with nothing under it
    assert not crit.placeable(p, 80) and not crit.placeable(p, 999) and crit.placeable(p, 7)
    cfg = {"scan": {"ranked": [80, 7, 999, 6, 7]}, "objects_source": "ranked_file", "critic_objects": 3}
    got = crit.choose_objects(p, cfg, None)
    assert got["objects"] == [7, 6, 7] and got["not_placeable"] == [80, 999]
    fb = crit.choose_objects(p, {"critic_objects": 2}, None)
    assert fb["objects_source"] == "fallback" and 80 not in fb["objects"] and len(fb["objects"]) == 5  # uncapped


def test_pair_specs_rotate_objects() -> None:
    from world2.eval.edit_critic import pair_specs

    slots = pair_specs(3, 9, [7, 6])
    assert [[t.object_id for t in s] for s in slots] == [[7, 6, 7], [6, 7, 6], [7, 6, 7]]
    assert [[t.seed for t in s] for s in slots] == [[0, 3, 6], [1, 4, 7], [2, 5, 8]]


def test_critic_objects_ids_from_config(edit_room: Any) -> None:
    from world2.eval import edit_critic as crit

    _, program, _ = edit_room
    p = _with_box(program, 80, (-1.5, -0.5), 1.0, 1.3)
    got = crit.choose_objects(p, {"objects_ids": [80, 7], "scan": {"ranked": [6]}}, None)
    assert got == {"objects_source": "config", "objects": [80, 7], "not_placeable": []}  # as given, not filtered
    assert crit.config_object_ids(p, [80, 7]) == [80, 7]
    for bad in ([], [7, 999]):
        with pytest.raises(ValueError, match="critic_objects_ids"):
            crit.config_object_ids(p, bad)


# ---- edit-plan ------------------------------------------------------------------------------------------------


def _plan_args(tmp_path: Path, program: SceneProgram, ops: list[dict[str, Any]], *extra: str) -> list[str]:
    prog = tmp_path / "scene_program.json"
    program.save(prog)
    edits = tmp_path / "e.json"
    _edits(program, ops).save(edits)
    over = [a for o in FAST_EDIT for a in ("-o", o)]
    base = ["edit-plan", "--program", str(prog), "--edits", str(edits), "--scene", SCENE]
    return [*base, "--out", str(tmp_path / "plan.json"), *over, *extra]


def test_edit_plan_schema_and_exit_codes(tmp_path: Path, edit_room: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    from world2.eval import edit_plan as eplan

    _, program, _ = edit_room
    args = _plan_args(tmp_path, program, [{"op": "remove", "id": 6}])
    res = runner.invoke(app, args)
    rec = load_json(tmp_path / "plan.json")
    assert rec["schema"] == "world2.edit-plan/1" and rec["program_sha"] == program.sha()
    assert rec["edits_sha"] == EditFile.load(tmp_path / "e.json").sha()
    assert set(rec["orbit"]) >= {"kept", "dropped", "minimum", "pass"} and rec["orbit"]["minimum"] == 4
    assert set(rec["drive"]) >= {"reason", "site", "candidate", "sites_skipped", "crossing_frames"}
    assert res.exit_code == (0 if rec["pass"] else 1), res.output
    monkeypatch.setattr(eplan, "plan_drive", lambda *a, **k: ("drive_no_route", {"sites_skipped": []}, None))
    res = runner.invoke(app, args)
    rec = load_json(tmp_path / "plan.json")  # still written
    assert res.exit_code == 1 and rec["drive"]["reason"] == "drive_no_route" and rec["pass"] is False
    bad = [*args[:5], str(tmp_path / "absent.json"), *args[6:]]
    assert runner.invoke(app, bad).exit_code == 2
    (tmp_path / "e.json").write_text(json.dumps({"schema": "world2.edits/1"}), encoding="utf-8")
    assert runner.invoke(app, args).exit_code == 2


def _no_site(program: SceneProgram) -> list[dict[str, Any]]:
    """An add removed again: a file with no edit site."""
    return [CUP, {"op": "remove", "id": max(o.id for o in program.objects) + 1}]


def test_edit_plan_no_site_passes(tmp_path: Path, edit_room: Any) -> None:
    _, program, _ = edit_room
    res = runner.invoke(app, _plan_args(tmp_path, program, _no_site(program)))
    rec = load_json(tmp_path / "plan.json")
    assert res.exit_code == 0, res.output
    assert rec["orbit"] is None and rec["drive"] is None and rec["pass"] is True


def test_edit_plan_critic_records_objects_and_checks(
    tmp_path: Path, edit_room: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from world2.eval import edit_critic as crit
    from world2.eval.edit_critic import PairPlan

    _, program, _ = edit_room
    reasons = iter(["no_place", None, "drive_no_route", None, None])
    monkeypatch.setattr(crit, "plan_pair", lambda *a, **k: PairPlan(reason=next(reasons)))
    over = ["critic_pairs=3", "critic_max_tries=6", "critic_objects_ids=[7,6]", "image_w=64", "image_h=48"]
    args = [*_plan_args(tmp_path, program, _no_site(program)), "--critic", *[a for o in over for a in ("-o", o)]]
    res = runner.invoke(app, args)
    assert res.exit_code == 1, res.output  # 3 valid < A11_MIN_VALID
    c = load_json(tmp_path / "plan.json")["critic"]
    assert c["objects_source"] == "config" and c["objects"] == [7, 6] and c["n_valid"] == 3
    assert c["min_valid"] == crit.A11_MIN_VALID and c["pass"] is False and c["not_included"]
    assert [r["object_id"] for r in c["tries"]] == [7, 6, 6, 7, 7]  # rotation (s + k) mod 2
    first, second, third = (c["per_class"][k] for k in crit.IMPOSSIBLE_CLASSES)  # slot s has class s mod 3
    assert first == {"tries": 2, "valid": 1, "reasons": {"no_place": 1}}
    assert second == {"tries": 2, "valid": 1, "reasons": {"drive_no_route": 1}}
    assert third == {"tries": 1, "valid": 1, "reasons": {}}


def _critic_args(tmp_path: Path, program: SceneProgram, *extra: str) -> list[str]:
    over = ["critic_pairs=1", "critic_max_tries=1", "critic_objects_ids=[7]", "image_w=64", "image_h=48"]
    return [*_plan_args(tmp_path, program, _no_site(program)), "--critic", *[a for o in over for a in ("-o", o)],
            *extra]  # fmt: skip


def _spy_rcfg(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    from world2.eval import edit_critic as crit
    from world2.eval.edit_critic import PairPlan

    seen: list[Any] = []

    def fake(program: Any, spec: Any, rcfg: Any, *a: Any, **k: Any) -> PairPlan:
        seen.append(rcfg)
        return PairPlan(reason=None)

    monkeypatch.setattr(crit, "plan_pair", fake)
    return seen


def _rollouts_manifest(path: Path, config: dict[str, Any] | None) -> Path:
    rec: dict[str, Any] = {"stage": "rollouts", "scene": SCENE, "status": "done"}
    if config is not None:
        rec["config"] = config
    path.write_text(json.dumps(rec), encoding="utf-8")
    return path


def test_edit_plan_rollouts_manifest_changes_inputs_and_hash(
    tmp_path: Path, edit_room: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """(a) a manifest whose config differs in duration_s plans from it; source ``manifest``, another hash."""
    from world2 import stages

    _, program, _ = edit_room
    seen = _spy_rcfg(monkeypatch)
    res = runner.invoke(app, _critic_args(tmp_path, program))
    local = load_json(tmp_path / "plan.json")["critic"]
    assert res.exit_code in (0, 1), res.output
    assert "local rollouts config" in res.output
    assert local["rollouts_config_source"] == "local" and len(local["rollouts_config_sha256"]) == 64
    local_cfg = stages.load_stage_config("rollouts", SCENE)
    assert seen[-1].duration_s == float(local_cfg["duration_s"])
    other = {**local_cfg, "duration_s": float(local_cfg["duration_s"]) + 1.5}
    man = _rollouts_manifest(tmp_path / "manifest.json", other)
    res = runner.invoke(app, _critic_args(tmp_path, program, "--rollouts-manifest", str(man)))
    c = load_json(tmp_path / "plan.json")["critic"]
    assert res.exit_code in (0, 1), res.output
    assert "local rollouts config" not in res.output
    assert c["rollouts_config_source"] == "manifest" and seen[-1].duration_s == other["duration_s"]
    assert c["rollouts_config_sha256"] != local["rollouts_config_sha256"]


def test_rollouts_config_hash_ignores_extra_keys(
    tmp_path: Path, edit_room: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """(b) the same planning keys give the local hash, whatever other keys the manifest holds."""
    from world2 import stages
    from world2.eval import edit_plan as eplan

    _, program, _ = edit_room
    _spy_rcfg(monkeypatch)
    local_cfg = stages.load_stage_config("rollouts", SCENE)
    runner.invoke(app, _critic_args(tmp_path, program))
    local = load_json(tmp_path / "plan.json")["critic"]["rollouts_config_sha256"]
    extra = {**local_cfg, "scene_meta": {"floor_z": 0.1}, "n_rollouts": 999, "modes": ["rgb"]}
    man = _rollouts_manifest(tmp_path / "manifest.json", extra)
    res = runner.invoke(app, _critic_args(tmp_path, program, "--rollouts-manifest", str(man)))
    c = load_json(tmp_path / "plan.json")["critic"]
    assert res.exit_code in (0, 1), res.output
    assert c["rollouts_config_source"] == "manifest" and c["rollouts_config_sha256"] == local
    assert eplan.rollouts_config_sha256(extra) == eplan.rollouts_config_sha256(local_cfg) == local
    assert eplan.rollouts_config_sha256({**local_cfg, "fps": 12}) != local


@pytest.mark.parametrize("kind", ["missing", "no_config", "not_json"])
def test_edit_plan_bad_rollouts_manifest_exits_2(
    tmp_path: Path, edit_room: Any, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    """(c) a missing, config-less or unreadable manifest exits 2 and names the file."""
    _, program, _ = edit_room
    _spy_rcfg(monkeypatch)
    man = tmp_path / f"{kind}-manifest.json"
    if kind == "no_config":
        _rollouts_manifest(man, None)
    elif kind == "not_json":
        man.write_text("{not json", encoding="utf-8")
    res = runner.invoke(app, _critic_args(tmp_path, program, "--rollouts-manifest", str(man)))
    assert res.exit_code == 2, res.output
    assert man.name in res.output and not (tmp_path / "plan.json").exists()


def _generation_record(folder: Path, config: dict[str, Any]) -> Path:
    """A rollouts stage folder as a run of ``config`` leaves it: only the record's ``settings`` are read here."""
    from world2.sim.generation import GENERATION_FILE, RolloutSettings

    (folder / "rollouts").mkdir(parents=True)
    rec = {"proxy": {}, "renderer": {}, "settings": RolloutSettings.from_cfg(config).identity()}
    (folder / "rollouts" / GENERATION_FILE).write_text(json.dumps(rec), encoding="utf-8")
    return folder


@pytest.mark.parametrize("as_folder", [True, False])
def test_rollouts_manifest_is_held_to_the_generation_record(tmp_path: Path, as_folder: bool) -> None:
    """A manifest beside a generation record is read only when its config is the one the rollouts were made
    with; a refused rerun's config (the manifest of a later run, the rollouts of the run before) is refused by
    the name of what differs. Given as the stage folder or as the file."""
    from world2.eval import edit_plan as eplan

    made = {"fps": 8, "duration_s": 3.0, "image_w": 64, "image_h": 64, "seed": 3}
    d = _generation_record(tmp_path / "ro", made)
    man = _rollouts_manifest(d / "manifest.json", dict(made))
    arg = d if as_folder else man
    assert eplan.rollouts_config_from_manifest(arg) == made
    _rollouts_manifest(man, {**made, "duration_s": 6.0, "fps": 12})
    with pytest.raises(ValueError, match=r"manifest\.json.*duration_s") as e:
        eplan.rollouts_config_from_manifest(arg)
    assert "fps" in str(e.value) and "6.0" not in str(e.value)  # names, never values
    _rollouts_manifest(man, {**made, "n_gpus": 2, "time_budget_s": 10.0})  # keys no rollout is made from
    assert eplan.rollouts_config_from_manifest(arg)["n_gpus"] == 2


def test_rollouts_manifest_checks_the_digest_even_when_settings_match(tmp_path: Path) -> None:
    """The renderer or proxy can change without changing any of the settings the critic plans with."""
    from world2.eval.edit_plan import rollouts_config_from_manifest
    from world2.sim.generation import generation_digest

    cfg = {"fps": 8, "duration_s": 3.0}
    folder = _generation_record(tmp_path / "ro", cfg)
    generation = folder / "rollouts" / "generation.json"
    key = load_json(generation)
    manifest = _rollouts_manifest(folder / "manifest.json", cfg)
    meta = {**load_json(manifest), "metrics": {"generation_sha256": generation_digest(key)}}
    manifest.write_text(json.dumps(meta))
    assert rollouts_config_from_manifest(folder) == cfg
    generation.write_text(json.dumps({**key, "renderer": {"kind": "cpu"}}))
    with pytest.raises(ValueError, match="generation_sha256"):
        rollouts_config_from_manifest(folder)


def test_rollouts_manifest_without_a_record_is_read_as_it_is(tmp_path: Path) -> None:
    """A lone manifest file, or a folder made before records existed, has nothing to be held to."""
    from world2.eval import edit_plan as eplan

    conf = {"fps": 8, "duration_s": 6.0}
    assert eplan.rollouts_config_from_manifest(_rollouts_manifest(tmp_path / "manifest.json", conf)) == conf
    (tmp_path / "rollouts").mkdir()  # a legacy folder: rollouts, no record
    assert eplan.rollouts_config_from_manifest(tmp_path) == conf


@pytest.mark.parametrize("text", ["{not json", "[]", '{"proxy": {}}'])
def test_rollouts_manifest_beside_an_unreadable_record_is_refused(tmp_path: Path, text: str) -> None:
    from world2.eval import edit_plan as eplan
    from world2.sim.generation import GENERATION_FILE

    conf = {"fps": 8, "duration_s": 3.0}
    d = _generation_record(tmp_path / "ro", conf)
    _rollouts_manifest(d / "manifest.json", conf)
    (d / "rollouts" / GENERATION_FILE).write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match=rf"manifest\.json.*{GENERATION_FILE}"):
        eplan.rollouts_config_from_manifest(d)


@pytest.mark.parametrize("bad", [{"cameras": []}, {"seed": "s3cr3t"}])
def test_rollouts_manifest_with_settings_that_cannot_be_compared_is_refused(
    tmp_path: Path, bad: dict[str, Any]
) -> None:
    """Review of the fix wave, P3: a failed rerun leaves a manifest with its own config, which may be one no
    rollout can be made from. An empty camera list ended in ``ZeroDivisionError``, past the refusal ``world2
    edit-plan`` turns into exit 2, and a bad value was repeated in the message. Every such config is the one
    refusal, which names the kind of error and no value."""
    from world2.eval import edit_plan as eplan

    made = {"fps": 8, "duration_s": 3.0, "image_w": 64, "image_h": 64, "seed": 3}
    d = _generation_record(tmp_path / "ro", made)
    _rollouts_manifest(d / "manifest.json", {**made, **bad})
    with pytest.raises(ValueError, match=r"manifest\.json.*cannot be compared") as e:
        eplan.rollouts_config_from_manifest(d)
    assert "s3cr3t" not in str(e.value)


# ---- stage resilience ------------------------------------------------------------------------------------------


@pytest.mark.slow
def test_metrics_written_before_critic(
    tmp_path: Path, edit_room: Any, proxy_artifact: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from world2 import stages
    from world2.kaggle.artifacts import write_manifest

    _, program, splats = edit_room
    ws = Workspace(tmp_path)
    proxy_artifact(tmp_path, program, splats, SCENE)
    for name in ("rollouts", "jepa_features", "jepa_train"):
        # the rollouts config is read before any edit output (2026-12-15), so the stand-in manifest carries one
        write_manifest(ws.stage_dir(name, SCENE), name, SCENE, "done", {"fps": 8} if name == "rollouts" else {}, [])
    edits = tmp_path / "c.json"
    _edits(program, [{"op": "move", "id": 7, "by": {"dpos": [0.6, -0.6]}}], name="c").save(edits)

    def boom(*a: Any, **k: Any) -> dict[str, Any]:
        raise RuntimeError("critic crashed")

    monkeypatch.setattr(stages, "_edit_critic", boom)
    cfg = stages.load_stage_config("edit", SCENE, None)
    cfg.update({"edits": str(edits), "renderer": "cpu", "orbit_views": 2, "drive_frames": 8, "critic_enabled": True})
    cfg.update({"fps": 8, "image_w": 48, "image_h": 36, "settle_s": 0.5})
    with pytest.raises(RuntimeError, match="critic crashed"):
        stages.run("edit", SCENE, cfg, ws, TimeBudget.unlimited())
    m = load_json(tmp_path / "artifacts" / "edit" / SCENE / "c" / "metrics.json")
    assert m["complete"] is False and "critic_pending" in m["incomplete_reason"]
    assert m["clips"]["orbit_minimum"] == 1 and m.get("critic") is None
