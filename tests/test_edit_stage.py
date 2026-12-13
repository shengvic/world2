"""The ``edit`` stage on the S3 edit room (spec §5.4–5.5, S3-A7 stage part, A8, A9; rulings 15–20, 26–28)."""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from typer.testing import CliRunner

from world2 import stages
from world2.capture.synthetic import SimRoomSpec, make_simroom
from world2.cli import app
from world2.common.budget import TimeBudget
from world2.common.camera import load_cameras
from world2.common.io import load_json, sha256_file
from world2.common.paths import Workspace
from world2.proxy.edit import EditFile, apply_edits, placement_report
from world2.proxy.program import SceneProgram
from world2.recon.gaussians import GaussianSet
from world2.sim.rollout import camera_grid

SCENE = "simroom"
CLIP_PATHS = [
    f"{clip}/{side}/{name}"
    for clip, names in (
        ("orbit", ("rgb.mp4", "seg.npz", "alpha.npz", "cameras.json", "rollout.npz")),
        ("drive", ("rgb.mp4", "seg.npz", "cameras.json", "rollout.npz")),
    )
    for side in ("before", "after")
    for name in names
]
EDIT_PATHS = [
    "edits.json",
    "program_before.json",
    "program_after.json",
    "splats_after.pt",
    "splats_after.ply",
    "scene.xml",
    *CLIP_PATHS,
    "compare.mp4",
]
METRIC_KEYS = {
    "schema",
    "source_unchanged",
    "locality_psnr_db",
    "hole_fraction",
    "residue_ratio",
    "placement",
    "settle",
    "determinism",
    "order_check_psnr_db",
    "ops",
    "transient",
    "site",
    "clips",
    "clips_skipped_reason",
    "drive",
    "edit",
    "inputs",
    "renderer",
    "device",
    "complete",
    "incomplete_reason",
    "critic",
    "planning",
    "gates",
}
BOX_MOVE = {"op": "move", "id": 7, "by": {"dpos": [0.6, -0.6]}}
TABLE_INTO_WALL = {"op": "move", "id": 4, "to": {"pos": [2.7, -0.4, 0.225]}}
BOX_RAISED = {"op": "move", "id": 7, "to": {"pos": [-0.5, 1.5, 0.6]}}


def _file(program: SceneProgram, name: str, ops: list[dict[str, Any]]) -> EditFile:
    return EditFile.model_validate(
        {"schema": "world2.edits/1", "scene": program.name, "name": name, "base_program_sha": program.sha(), "ops": ops}
    )


def _cfg(edits: Path, **over: Any) -> dict[str, Any]:
    cfg = stages.load_stage_config("edit", SCENE, None)
    cfg.update(
        {
            "edits": str(edits),
            "renderer": "cpu",
            "image_w": 48,
            "image_h": 36,
            "orbit_views": 4,
            "drive_frames": 16,
            "fps": 8,
            **over,
        }
    )
    return cfg


def _run(
    root: Path,
    program: SceneProgram,
    name: str,
    ops: list[dict[str, Any]],
    budget: TimeBudget | None = None,
    **over: Any,
) -> dict[str, Any]:
    path = root / "edits" / f"{name}.json"
    _file(program, name, ops).save(path)
    return stages.run("edit", SCENE, _cfg(path, **over), Workspace(root), budget or TimeBudget.unlimited())


Writer = Callable[[Path, SceneProgram, GaussianSet, str], Path]
Src = tuple[SceneProgram, GaussianSet, Writer]


@pytest.fixture(scope="module")
def src(edit_room: tuple[SimRoomSpec, SceneProgram, GaussianSet], proxy_artifact: Writer) -> Src:
    """The edit room's program and splat, and the conftest proxy-artifact writer (F2)."""
    return edit_room[1], edit_room[2], proxy_artifact


class Ran:
    def __init__(self, root: Path, program: SceneProgram, sha_before: dict[str, str]) -> None:
        self.root = root
        self.program = program
        self.sha_before = sha_before
        self.stage_dir = root / "artifacts" / "edit" / SCENE
        self.proxy_dir = root / "artifacts" / "proxy" / SCENE

    def edit(self, name: str) -> Path:
        return self.stage_dir / name

    def metrics(self, name: str) -> dict[str, Any]:
        return load_json(self.edit(name) / "metrics.json")


@pytest.fixture(scope="module")
def ran(tmp_path_factory: pytest.TempPathFactory, src: Src) -> Ran:
    program, splats, write = src
    root = tmp_path_factory.mktemp("edit_ws")
    prox = write(root, program, splats, SCENE)
    sha = {"program": sha256_file(prox / "scene_program.json"), "splats": sha256_file(prox / "splats.pt")}
    _run(root, program, "a", [BOX_MOVE])
    _run(root, program, "b", [TABLE_INTO_WALL, BOX_RAISED])
    return Ran(root, program, sha)


def _small(tmp_path: Path, src: Src, budget: TimeBudget | None = None) -> tuple[dict[str, Any], dict[str, Any], Path]:
    program, splats, write = src
    write(tmp_path, program, splats, SCENE)
    index = _run(tmp_path, program, "r", [BOX_MOVE], budget, orbit_views=2, drive_frames=8)
    d = tmp_path / "artifacts" / "edit" / SCENE / "r"
    return index, load_json(d / "metrics.json"), d


# ---- the two full runs -------------------------------------------------------------------------------------


@pytest.mark.slow
def test_fresh_directory_clean_edit_is_complete(ran: Ran) -> None:
    d = ran.edit("a")
    missing = [p for p in EDIT_PATHS if not (d / p).exists()]
    assert missing == []
    m = ran.metrics("a")
    assert m["schema"] == "world2.edit-metrics/1"
    assert set(m) >= METRIC_KEYS
    assert set(m["gates"]) == {
        "source_unchanged",
        "locality_psnr_min_db",
        "settle_penetration_m",
        "determinism",
        "not_measured",
    }
    assert m["complete"] is True
    assert m["incomplete_reason"] == []
    assert m["critic"] is None and m["planning"] is None
    assert m["renderer"] == "cpu" and m["device"] == "cpu"
    assert m["clips"] == {
        "orbit_views": 4,
        "orbit_dropped": m["clips"]["orbit_dropped"],
        "orbit_kept": 4 - m["clips"]["orbit_dropped"],
        "orbit_minimum": 2,
        "orbit_min_eye_dist_m": m["clips"]["orbit_min_eye_dist_m"],
        "orbit_occluded": m["clips"]["orbit_occluded"],
        "drive_frames": 16,
        "fps": 8,
        "w": 48,
        "h": 36,
    }
    assert m["locality_psnr_db"]["min"] == m["gates"]["locality_psnr_min_db"]


@pytest.mark.slow
def test_metrics_written_last_and_indexed(ran: Ran) -> None:
    d = ran.edit("a")
    t = (d / "metrics.json").stat().st_mtime_ns
    others = [p for p in d.rglob("*") if p.is_file() and p.name != "metrics.json"]
    assert others and all(p.stat().st_mtime_ns <= t for p in others)
    index = load_json(ran.stage_dir / "metrics.json")
    assert index["schema"] == "world2.edit-index/1"
    entry = index["edits"]["a"]
    assert (ran.stage_dir / entry["path"]).resolve() == (d / "metrics.json").resolve()
    assert entry["complete"] is True and entry["source_unchanged"] is True
    assert entry["gates"] == ran.metrics("a")["gates"]


@pytest.mark.slow
def test_metrics_record_upstream_inputs(ran: Ran) -> None:
    man = load_json(ran.proxy_dir / "manifest.json")
    want = {
        "commit": man["commit"],
        "finished": man["finished"],
        "status": "done",
        "manifest_sha256": sha256_file(ran.proxy_dir / "manifest.json"),
    }
    assert man["finished"] is not None
    assert ran.metrics("a")["inputs"] == {"proxy": want}
    assert load_json(ran.stage_dir / "metrics.json")["inputs"] == {"proxy": want}


@pytest.mark.slow
def test_source_unchanged_true(ran: Ran) -> None:
    now = {
        "program": sha256_file(ran.proxy_dir / "scene_program.json"),
        "splats": sha256_file(ran.proxy_dir / "splats.pt"),
    }
    assert now == ran.sha_before
    assert ran.metrics("a")["source_unchanged"] is True
    assert ran.metrics("a")["gates"]["source_unchanged"] is True


@pytest.mark.slow
def test_possible_edit_settles_and_is_deterministic(ran: Ran) -> None:
    m = ran.metrics("a")
    assert m["placement"]["possible"] is True
    assert m["settle"]["gate_applies"] is True
    assert m["settle"]["pass"] is True
    assert m["settle"]["max_penetration_m"] <= 0.02
    assert m["determinism"]["pass"] is True
    assert m["determinism"]["sha_1"] == m["determinism"]["sha_2"]
    assert m["gates"]["determinism"] is True
    assert m["gates"]["settle_penetration_m"] <= 0.02


@pytest.mark.slow
def test_drive_crosses_site_and_shares_camera(ran: Ran) -> None:
    d = ran.edit("a")
    m = ran.metrics("a")
    assert m["drive"]["crosses_edit_site"] is True
    assert len(m["drive"]["crossing_frames"]) > 0
    assert m["drive"]["route_found"] is True and m["drive"]["camera_free"] is True
    b = (d / "drive" / "before" / "cameras.json").read_bytes()
    a = (d / "drive" / "after" / "cameras.json").read_bytes()
    assert b == a
    before = SceneProgram.load(d / "program_before.json")
    after = SceneProgram.load(d / "program_after.json")
    eye = load_cameras(d / "drive" / "after" / "cameras.json")[0].position
    assert camera_grid(before).is_free(eye[:2]) and camera_grid(after).is_free(eye[:2])


@pytest.mark.slow
def test_impossible_edits_are_reported_not_moved(ran: Ran) -> None:
    m = ran.metrics("b")
    objs = m["placement"]["objects"]
    assert objs["4"]["max_overlap_m"] > 0
    assert objs["7"]["supported_by"] is None
    assert m["placement"]["possible"] is False
    after = SceneProgram.load(ran.edit("b") / "program_after.json")
    assert after.object_by_id(4).pose.pos == TABLE_INTO_WALL["to"]["pos"]
    assert after.object_by_id(7).pose.pos == BOX_RAISED["to"]["pos"]
    assert after.object_by_id(4).pose.quat == ran.program.object_by_id(4).pose.quat
    assert after.object_by_id(7).pose.quat == ran.program.object_by_id(7).pose.quat


@pytest.mark.slow
def test_static_into_wall_gate_does_not_apply(ran: Ran) -> None:
    m = ran.metrics("b")
    assert m["placement"]["objects"]["4"]["max_overlap_m"] > 0
    assert m["gates"]["settle_penetration_m"] is None
    assert "settle_penetration_m" in m["gates"]["not_measured"]
    assert m["settle"]["gate_applies"] is False


@pytest.mark.slow
def test_residue_not_measured_is_listed(ran: Ran) -> None:
    m = ran.metrics("a")
    assert m["residue_ratio"]["measurable"] is False
    assert set(m["residue_ratio"]) == {"per_id", "max", "measurable", "warn", "threshold"}
    assert "residue_ratio" in m["gates"]["not_measured"]
    assert m["gates"]["not_measured"] == sorted(m["gates"]["not_measured"])


@pytest.mark.slow
def test_manifest_indexes_edits(ran: Ran) -> None:
    index = load_json(ran.stage_dir / "metrics.json")
    assert set(index["edits"]) == {"a", "b"}
    assert index["n_edits"] == 2 and index["last_edit"] == "b"
    assert index["gates"] == ran.metrics("b")["gates"]
    assert index["gates_of"] == "b" and index["last_run"] == "edit:b"  # final review I1: the copy is labelled
    assert index["edits"]["a"]["gates"] == ran.metrics("a")["gates"]  # each edit's gates stay under its name
    man = load_json(ran.stage_dir / "manifest.json")
    assert man["status"] == "done"
    assert man["metrics"]["n_edits"] == 2
    assert man["metrics"]["edit_names"] == "a,b"


# ---- one test per incomplete reason -------------------------------------------------------------------------


@pytest.mark.slow
def test_missing_output_marks_partial(tmp_path: Path, src: Src, monkeypatch: pytest.MonkeyPatch) -> None:
    import world2.common.io as io

    real = io.write_mp4

    def skip_compare(path: Path | str, frames: Any, fps: int = 24) -> Path:
        if Path(path).name == "compare.mp4":
            return Path(path)
        return real(path, frames, fps)

    monkeypatch.setattr(io, "write_mp4", skip_compare)
    index, m, d = _small(tmp_path, src)
    assert not (d / "compare.mp4").exists()
    assert m["complete"] is False and index["complete"] is False
    assert "missing:compare.mp4" in m["incomplete_reason"]
    assert load_json(tmp_path / "artifacts" / "edit" / SCENE / "manifest.json")["status"] == "partial"


@pytest.mark.slow
def test_drive_no_route(tmp_path: Path, src: Src, monkeypatch: pytest.MonkeyPatch) -> None:
    import world2.sim.planner as planner

    monkeypatch.setattr(planner, "plan_path", lambda *a, **k: None)
    _, m, d = _small(tmp_path, src)
    assert "drive_no_route" in m["incomplete_reason"]
    assert not (d / "drive").exists()
    assert m["drive"]["candidate"] is None and m["drive"]["route_found"] is False
    assert m["drive"]["site_id"] is None  # ruling 16b: no pair chosen, the site is listed with its furthest step
    assert m["drive"]["sites_skipped"] == [{"id": 7, "kind": "move", "reason": "no_route"}]
    assert m["gates"]["determinism"] is None and "determinism" in m["gates"]["not_measured"]


@pytest.mark.slow
def test_absent_world_route_goes_through_waypoint(ran: Ran) -> None:
    """Ruling 16a: snapped endpoints free in both grids; the absent (after) route contains the waypoint."""
    from world2.sim.rollout import robot_grid

    d = ran.edit("a")
    m = ran.metrics("a")["drive"]
    before = SceneProgram.load(d / "program_before.json")
    after = SceneProgram.load(d / "program_after.json")
    grids = (robot_grid(before), robot_grid(after))
    assert m["site_id"] == 7 and m["site_kind"] == "move" and m["sites_skipped"] == []
    for p in (m["start"], m["goal"]):
        assert all(g.is_free(np.asarray(p)) for g in grids)
    w = m["waypoint"]
    assert grids[1].is_free(np.asarray(w))
    assert any(np.allclose(p, w) for p in m["routes"]["after"])
    assert np.allclose(m["routes"]["after"][0], m["start"]) and np.allclose(m["routes"]["after"][-1], m["goal"])
    assert np.allclose(m["routes"]["before"][0], m["start"]) and np.allclose(m["routes"]["before"][-1], m["goal"])


ADD_ON_TABLE = {  # its region lies inside the table's inflated footprint in the absent (before) world
    "op": "add",
    "object": {
        "name": "cup",
        "cls": "box",
        "shape": {"type": "box", "size": [0.2, 0.2, 0.2]},
        "pose": {"pos": [0.0, -0.4, 0.55]},
        "mobility": "dynamic",
    },
}


CABINET_REMOVE = {"op": "remove", "id": 3}  # a waypoint, but no candidate snaps (cabinet in the corner)


@pytest.mark.slow
def test_sites_fall_through_with_reasons(tmp_path: Path, src: Src) -> None:
    """Ruling 16b: the drive is the first (site, candidate) pair that passes; passed-over sites carry a reason."""
    program, splats, write = src
    write(tmp_path, program, splats, SCENE)
    _run(tmp_path, program, "r", [CABINET_REMOVE, ADD_ON_TABLE, BOX_MOVE], orbit_views=2, drive_frames=8)
    d = tmp_path / "artifacts" / "edit" / SCENE / "r"
    m = load_json(d / "metrics.json")
    assert (m["site"]["primary_op"]["kind"], m["site"]["primary_op"]["id"]) == ("remove", 3)  # orbit keeps primary
    cup = max(o["id"] for o in load_json(d / "program_after.json")["objects"])
    assert m["drive"]["sites_skipped"] == [
        {"id": 3, "kind": "remove", "reason": "no_route"},
        {"id": cup, "kind": "add", "reason": "unreachable"},
    ]
    assert m["drive"]["site_id"] == 7 and m["drive"]["site_kind"] == "move"
    assert m["drive"]["crosses_edit_site"] is True
    assert not {"drive_site_unreachable", "drive_no_route"} & set(m["incomplete_reason"])


def test_no_reachable_site(tmp_path: Path, src: Src) -> None:
    program, splats, write = src
    write(tmp_path, program, splats, SCENE)
    _run(tmp_path, program, "r", [ADD_ON_TABLE], orbit_views=2, drive_frames=8, compare=False)
    d = tmp_path / "artifacts" / "edit" / SCENE / "r"
    m = load_json(d / "metrics.json")
    assert "drive_site_unreachable" in m["incomplete_reason"] and m["complete"] is False
    assert "drive_no_route" not in m["incomplete_reason"]
    assert not (d / "drive").exists()
    pid = m["site"]["primary_op"]["id"]
    assert m["drive"]["site_id"] is None
    assert m["drive"]["sites_skipped"] == [{"id": pid, "kind": "add", "reason": "unreachable"}]


def test_no_edit_site_needs_only_program_outputs(tmp_path: Path, src: Src) -> None:
    """Spec §5.4 (g), ruling 27: an add removed again leaves no edit site; no clip, complete on the program outputs."""
    program, splats, write = src
    write(tmp_path, program, splats, SCENE)
    transient = max(o.id for o in program.objects) + 1
    _run(tmp_path, program, "r", [ADD_ON_TABLE, {"op": "remove", "id": transient}])
    d = tmp_path / "artifacts" / "edit" / SCENE / "r"
    m = load_json(d / "metrics.json")
    assert m["transient"] == [transient]
    assert m["site"] is None and m["clips"] is None and m["clips_skipped_reason"] == "no_edit_site"
    assert m["complete"] is True and m["incomplete_reason"] == []
    assert not (d / "orbit").exists() and not (d / "drive").exists() and not (d / "compare.mp4").exists()
    assert sorted(p.name for p in d.iterdir()) == sorted([*stages.EDIT_SOURCE_FILES, "scene.xml", "metrics.json"])
    assert m["locality_psnr_db"] is None and m["hole_fraction"] is None and m["order_check_psnr_db"] is None
    gates = m["gates"]
    assert gates["source_unchanged"] is True and gates["locality_psnr_min_db"] is None
    assert "locality_psnr_min_db" in gates["not_measured"]


def test_residue_measurable_reaches_the_gates(tmp_path: Path, src: Src, add_interior: Any) -> None:
    """Ruling 28, measurable branch: interior Gaussians of the moved box make the residue a number in the gates."""
    program, splats, write = src
    write(tmp_path, program, add_interior(splats, program, 7, 200, 0), SCENE)
    _run(tmp_path, program, "r", [BOX_MOVE], _StopAfterFirstCheck(), orbit_views=2, drive_frames=8, compare=False)
    m = load_json(tmp_path / "artifacts" / "edit" / SCENE / "r" / "metrics.json")
    res = m["residue_ratio"]
    assert res["measurable"] is True and isinstance(res["max"], float) and isinstance(res["warn"], bool)
    assert res["per_id"]["7"] == res["max"]
    assert "residue_ratio" not in m["gates"]["not_measured"]


@pytest.mark.slow
def test_drive_no_camera(tmp_path: Path, src: Src, monkeypatch: pytest.MonkeyPatch) -> None:
    import world2.render.edit_clips as ec

    monkeypatch.setattr(ec, "drive_camera", lambda *a, **k: None)
    _, m, d = _small(tmp_path, src)
    assert "drive_no_camera" in m["incomplete_reason"]
    assert not (d / "drive").exists()
    assert m["drive"]["site_id"] is None and m["drive"]["route_found"] is True
    assert m["drive"]["sites_skipped"] == [{"id": 7, "kind": "move", "reason": "no_camera"}]


@pytest.mark.slow
def test_drive_missed_site(tmp_path: Path, src: Src, monkeypatch: pytest.MonkeyPatch) -> None:
    import world2.render.edit_clips as ec

    monkeypatch.setattr(ec, "crosses", lambda *a, **k: np.zeros(0, dtype=np.int64))
    _, m, d = _small(tmp_path, src)
    assert "drive_missed_site" in m["incomplete_reason"]
    assert (d / "drive" / "after" / "rollout.npz").is_file()
    assert m["drive"]["crosses_edit_site"] is False
    assert m["drive"]["site_id"] == 7 and m["drive"]["candidate"] is not None  # the last pair that passed 1-2
    assert m["drive"]["sites_skipped"] == [{"id": 7, "kind": "move", "reason": "missed"}]


@pytest.mark.parametrize(
    ("steps", "reason"),
    [
        (["unreachable"], "drive_site_unreachable"),
        (["unreachable", "no_route"], "drive_no_route"),
        (["no_camera", "no_route", "unreachable"], "drive_no_camera"),
        (["unreachable", "missed", "no_camera"], "drive_missed_site"),
        (["no_route", "no_route"], "drive_no_route"),
    ],
)
def test_drive_failure_reason_is_furthest_step(steps: list[str], reason: str) -> None:
    """Ruling 16b: with no pair chosen, the stage reason is the furthest step any site reached."""
    assert stages.drive_failure_reason(steps) == reason


def _eyes_free(monkeypatch: pytest.MonkeyPatch, keep: int) -> None:
    """``OccupancyGrid.is_free`` answers False for every orbit eye after the first ``keep`` distinct ones."""
    from world2.sim.occupancy import OccupancyGrid

    real = OccupancyGrid.is_free
    seen: list[tuple[float, float]] = []

    def is_free(self: OccupancyGrid, xy: np.ndarray) -> bool:
        if sys._getframe(1).f_code.co_name != "orbit_cameras":
            return real(self, xy)
        key = (round(float(xy[0]), 6), round(float(xy[1]), 6))
        if key not in seen:
            seen.append(key)
        return seen.index(key) < keep and real(self, xy)

    monkeypatch.setattr(OccupancyGrid, "is_free", is_free)


@pytest.mark.slow
def test_orbit_too_few_views(tmp_path: Path, src: Src, monkeypatch: pytest.MonkeyPatch) -> None:
    _eyes_free(monkeypatch, keep=1)
    program, splats, write = src
    write(tmp_path, program, splats, SCENE)
    _run(tmp_path, program, "r", [BOX_MOVE], orbit_views=4, drive_frames=8)
    d = tmp_path / "artifacts" / "edit" / SCENE / "r"
    m = load_json(d / "metrics.json")
    assert m["clips"]["orbit_dropped"] == 3
    assert "orbit_too_few_views" in m["incomplete_reason"]
    assert m["complete"] is False
    assert (d / "orbit" / "after" / "rgb.mp4").exists()


def test_orbit_zero_survivors(tmp_path: Path, src: Src, monkeypatch: pytest.MonkeyPatch) -> None:
    _eyes_free(monkeypatch, keep=0)
    import world2.sim.planner as planner

    monkeypatch.setattr(planner, "plan_path", lambda *a, **k: None)  # skip the drive: only the orbit is under test
    _, m, d = _small(tmp_path, src)
    assert not list(d.glob("orbit/*/rgb.mp4"))
    assert (d / "metrics.json").is_file()
    assert m["complete"] is False
    assert "orbit_too_few_views" in m["incomplete_reason"]
    assert m["locality_psnr_db"] is None and m["hole_fraction"] is None and m["order_check_psnr_db"] is None
    assert m["gates"]["locality_psnr_min_db"] is None
    assert "locality_psnr_min_db" in m["gates"]["not_measured"]


class _StopAfterFirstCheck(TimeBudget):
    def should_stop(self) -> bool:
        return True


def test_time_budget(tmp_path: Path, src: Src) -> None:
    _, m, d = _small(tmp_path, src, _StopAfterFirstCheck())
    assert "time_budget" in m["incomplete_reason"]
    assert m["complete"] is False
    assert (d / "orbit" / "after" / "rgb.mp4").exists()  # step 6 ran
    assert not (d / "drive").exists()  # step 7 did not
    assert (d / "metrics.json").is_file()


# ---- imports and the e2e edit file --------------------------------------------------------------------------


@pytest.mark.slow
def test_stage_imports_no_pycolmap() -> None:
    code = (
        "import world2.stages, world2.proxy.edit, world2.render.edit, world2.eval.edit_metrics, "
        "world2.render.edit_clips, world2.eval.edit_e2e; import sys; assert 'pycolmap' not in sys.modules"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert r.returncode == 0, r.stderr


def test_build_e2e_edits_picks_by_class() -> None:
    from world2.eval.edit_e2e import build_e2e_edits

    program = make_simroom(SimRoomSpec(spacing=0.25, image_w=48, image_h=36, n_ring=4, n_corner=0)).program
    ef = build_e2e_edits(program, SCENE)
    assert ef.name == "simroom-e2e" and ef.scene == SCENE
    assert ef.base_program_sha == program.sha()
    kinds = [(op.op, getattr(op, "id", None)) for op in ef.ops]
    assert kinds == [("move", 7), ("remove", 6), ("add", None)]
    add = ef.ops[2].object  # type: ignore[union-attr]
    assert add.cls == "crate" and add.mobility == "dynamic" and add.shape.size == [0.3, 0.3, 0.3]
    assert add.pose.pos[2] == pytest.approx(0.15)
    after = apply_edits(program, ef)
    crate = [o.id for o in after.objects if o.cls == "crate"]
    assert len(crate) == 1
    assert placement_report(after, crate)["possible"] is True


def test_e2e_crate_at_clearance_maximising_cell() -> None:
    """Ruling 16b: the crate centre is the before robot-grid free cell farthest from any occupied cell centre."""
    from world2.eval.edit_e2e import build_e2e_edits
    from world2.sim.rollout import robot_grid

    program = make_simroom(SimRoomSpec(spacing=0.25, image_w=48, image_h=36, n_ring=4, n_corner=0)).program
    grid = robot_grid(program)
    rows, cols = grid.occupied.shape
    rr, cc = np.meshgrid(np.arange(rows), np.arange(cols), indexing="ij")
    centres = grid.origin[:2] + (np.stack([cc, rr], axis=-1) + 0.5) * grid.resolution  # (rows, cols, xy)
    occ = centres[grid.occupied]
    best: tuple[float, int, int] | None = None
    for r in range(rows):  # row-major scan: a strictly larger clearance wins, so ties keep the lowest row, column
        for c in range(cols):
            if grid.occupied[r, c]:
                continue
            clear = float(np.min(np.linalg.norm(occ - centres[r, c], axis=1)))
            if best is None or clear > best[0]:
                best = (clear, r, c)
    assert best is not None
    add = build_e2e_edits(program, SCENE).ops[2].object  # type: ignore[union-attr]
    assert add.pose.pos[:2] == pytest.approx(centres[best[1], best[2]].tolist())
    assert grid.cell_to_world((best[1], best[2]))[:2] == pytest.approx(centres[best[1], best[2]])


def test_set_only_file_writes_no_clips(tmp_path: Path, src: Src) -> None:
    """S3-R10, ruling 27: a set-only file has no edit site, so no clip; `world2 edit` exits 0."""
    program, splats, write = src
    write(tmp_path, program, splats, SCENE)
    ops = [
        {"op": "set", "id": 7, "name": "crate", "color": [0.9, 0.1, 0.1]},
        {"op": "set", "id": 6, "mobility": "static"},
    ]
    path = tmp_path / "edits" / "r.json"
    _file(program, "r", ops).save(path)
    cli = CliRunner().invoke(app, ["edit", "--scene", SCENE, "--edits", str(path), "--workspace", str(tmp_path)])
    assert cli.exit_code == 0, cli.output
    d = tmp_path / "artifacts" / "edit" / SCENE / "r"
    m = load_json(d / "metrics.json")
    assert m["site"] is None and m["clips"] is None and m["locality_psnr_db"] is None
    assert m["clips_skipped_reason"] == "no_edit_site"
    assert m["complete"] is True and m["incomplete_reason"] == []
    assert m["gates"]["source_unchanged"] is True
    assert {"locality_psnr_min_db", "settle_penetration_m", "determinism"} <= set(m["gates"]["not_measured"])
    assert [(o["kind"], o["appearance"]) for o in m["ops"]] == [("set", None), ("set", None)]
    assert not (d / "orbit").exists() and not (d / "drive").exists() and not (d / "compare.mp4").exists()
    assert sorted(p.name for p in d.iterdir()) == sorted([*stages.EDIT_SOURCE_FILES, "scene.xml", "metrics.json"])
    assert GaussianSet.load_pt(d / "splats_after.pt").means.equal(splats.means)
    after = SceneProgram.load(d / "program_after.json")
    assert (after.object_by_id(7).name, after.object_by_id(6).mobility) == ("crate", "static")
    assert m["placement"]["objects"] == {}


# ---- the stage index across runs (second review of the record history, finding 7) --------------------------------

SET_OPS = [{"op": "set", "id": 7, "name": "crate"}]


def test_the_index_carries_on_across_a_failed_run_from_before_the_record_history(tmp_path: Path, src: Src) -> None:
    """Before the record history, a done edit then a failed one left the done run's index (metrics.json) beside the
    failed manifest. The next edit moves that pair to ``_history`` and carries the index on, because every edit it
    names still holds the metrics its entry copied."""
    from world2.kaggle.artifacts import write_manifest

    program, splats, write = src
    write(tmp_path, program, splats, SCENE)
    d = tmp_path / "artifacts" / "edit" / SCENE
    _run(tmp_path, program, "a", SET_OPS)
    index_a = (d / "metrics.json").read_bytes()
    write_manifest(d, "edit", SCENE, "failed", {}, [], {"error": "RuntimeError('b')"})  # what the failed run left
    _run(tmp_path, program, "c", SET_OPS)
    index = load_json(d / "metrics.json")
    assert sorted(index["edits"]) == ["a", "c"] and index["n_edits"] == 2
    assert index["edits"]["a"] == load_json(d / "_history" / "0001" / "metrics.json")["edits"]["a"]
    assert (d / "_history" / "0001" / "metrics.json").read_bytes() == index_a


def test_an_index_naming_an_edit_whose_folder_no_longer_matches_stops_the_next_run(
    tmp_path: Path, src: Src, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A rerun of edit ``a`` that fails after it cleared ``a/`` leaves the last index naming ``a`` with no metrics
    under it. The next edit stops, naming the index and how to recover, and carries no entry it cannot check; a
    rerun of ``a`` mends it."""
    program, splats, write = src
    write(tmp_path, program, splats, SCENE)
    d = tmp_path / "artifacts" / "edit" / SCENE
    _run(tmp_path, program, "a", SET_OPS)

    def broken(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("broken")

    with monkeypatch.context() as m:
        m.setattr(stages, "_finalise_edit", broken)
        with pytest.raises(RuntimeError, match="broken"):
            _run(tmp_path, program, "a", SET_OPS)
    assert not (d / "a" / "metrics.json").exists()
    with pytest.raises(ValueError, match=r"_history/0001/metrics\.json.*edit 'a'.*run edit 'a' again"):
        _run(tmp_path, program, "c", SET_OPS)
    _run(tmp_path, program, "a", SET_OPS)
    _run(tmp_path, program, "c", SET_OPS)
    assert sorted(load_json(d / "metrics.json")["edits"]) == ["a", "c"]
