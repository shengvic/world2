"""`M2.settle_displacement`: the largest distance a dynamic object's centre moves during the settle (ADR-048 C4 B).

`M2.mjcf_settles` reads `sim_sanity.ok`, which looks at speed, penetration and determinism once the settle ends, so
an object that slides 1.5 m and comes to rest passes it. The new gate is logged (not binding) and reads the largest
value of `sim_sanity.moved` (object id -> distance its centre moved, `World.settle`) with `reduce: max`, against
0.05 m `[estimate]`. It needs no code: the register already reads a `*` key with `reduce: max`, and a scene with no
dynamic object (an empty `moved`) selects no value and reads `pending`. Room and garden nest the proxy metrics under
`stages.proxy` in their committed pages, so their maps override the key; simroom is synthetic, where a `scope: scene`
gate is not in scope.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from world2.eval import acceptance_report as ar
from world2.eval import docs_sync
from world2.eval.gates import EvidenceRef, Gate, load_register

ROOT = Path(__file__).resolve().parents[1]
CLEAN = {"commit": "abc123", "when": "2026-12-11T00:00:00+00:00", "dirty": False}
GATE = "M2.settle_displacement"
KEY = "sim_sanity.moved.*"
NESTED = "stages.proxy.sim_sanity.moved.*"
SCENE = "den"
FILE = f"proxy/{SCENE}/metrics.json"


def _register() -> list[Gate]:
    return load_register(ROOT / "configs" / "gates.yaml")


def _map(scene: str) -> ar.EvidenceMap:
    return ar.load_evidence_map(ROOT / "configs" / "evidence" / f"{scene}.yaml", {g.id for g in _register()})


# --- the register and the maps --------------------------------------------------------------------------------------


def test_the_committed_register_holds_the_gate_logged() -> None:
    by_id = {g.id: g for g in _register()}
    gate = by_id[GATE]
    assert (gate.milestone, gate.scope, gate.requires_stage) == ("M2", "scene", "proxy")
    assert (gate.comparator, gate.threshold, gate.binding, gate.learned_model) == ("<=", 0.05, False, False)
    assert gate.evidence == EvidenceRef(source="proxy_metrics", key=KEY, reduce="max")
    assert (gate.count_key, gate.missing_key, gate.chain_key, gate.control_key) == (None, None, None, None)
    assert by_id["M2.mjcf_settles"].binding is True  # the binding settle gate is unchanged


def test_room_and_garden_override_the_key_and_the_other_maps_do_not() -> None:
    for scene in ("mipnerf360_room", "mipnerf360_garden"):
        emap = _map(scene)
        assert emap.overrides[GATE] == EvidenceRef(source="proxy_metrics", key=NESTED, reduce="max"), scene
        assert emap.overrides["M2.mjcf_settles"].key == "stages.proxy.sim_sanity.ok", scene  # the same file
    for scene in ("living_room", "simroom"):
        assert GATE not in _map(scene).overrides, scene


# --- verdicts on a scene's metrics ----------------------------------------------------------------------------------


def _build(tmp_path: Path, metrics: Any, stages: tuple[str, ...] = ("recon", "proxy", "eval")) -> dict[str, Any]:
    ev = tmp_path / "ev"
    (ev / FILE).parent.mkdir(parents=True, exist_ok=True)
    (ev / FILE).write_text(json.dumps(metrics))
    emap_file = tmp_path / f"{SCENE}.yaml"
    emap_file.write_text(
        yaml.safe_dump(
            {
                "scene": SCENE,
                "kind": "real",
                "stages": list(stages),
                "synthetic": "simroom",
                "sources": {"proxy_metrics": {"path": FILE, "base": "evidence"}},
            },
            sort_keys=False,
        )
    )
    gates = [g for g in _register() if g.id in ("M2.mjcf_settles", GATE)]
    context = ar.Context(evidence_root=ev, repo_root=tmp_path, attestations=[], attestations_path="a.yaml")
    return ar.build_report(gates, [], ar.load_evidence_map(emap_file), context, generated=CLEAN)


def _sanity(moved: Any) -> dict[str, Any]:
    return {"sim_sanity": {"ok": True, "deterministic": True, "max_speed": 0.001, "moved": moved, "n_dynamic": 2}}


def _gate(report: dict[str, Any]) -> dict[str, Any]:
    return next(g for g in report["gates"] if g["id"] == GATE)


@pytest.mark.parametrize(
    ("moved", "value", "status"),
    [
        ({"3": 0.01, "7": 0.04}, 0.04, "pass"),
        ({"3": 0.01, "7": 0.05}, 0.05, "pass"),  # at the limit
        ({"3": 0.2, "7": 0.01}, 0.2, "fail"),  # the largest decides, not the last or the mean
        ({"7": 1.3e-05}, 1.3e-05, "pass"),
    ],
)
def test_the_largest_distance_is_judged(tmp_path: Path, moved: dict[str, float], value: float, status: str) -> None:
    gate = _gate(_build(tmp_path, _sanity(moved)))
    assert (gate["status"], gate["default"]["value"]) == (status, value)
    assert gate["binding"] is False
    assert (gate["default"]["evidence"]["key"], gate["default"]["evidence"]["reduce"]) == (KEY, "max")


@pytest.mark.parametrize(
    ("metrics", "reason"),
    [
        (_sanity({}), f"{FILE}: key {KEY} selects no value"),  # a scene with no dynamic object
        (_sanity({"3": 0.01, "7": None}), f"{FILE}: key {KEY} holds a null value"),
        (_sanity({"3": 0.01, "7": "far"}), f"{FILE}: {KEY}: max needs finite numbers, got [0.01, 'far']"),
        (_sanity(None), f"{FILE}: key {KEY} absent: '*' needs a mapping or a list"),
        ({"n_objects": 4}, f"{FILE}: key {KEY} absent"),  # metrics without sim_sanity
    ],
)
def test_no_number_to_judge_is_pending_with_the_reason(tmp_path: Path, metrics: Any, reason: str) -> None:
    gate = _gate(_build(tmp_path, metrics))
    assert (gate["status"], gate["default"]["value"], gate["default"]["reason"]) == ("pending", None, reason)


def test_a_logged_fail_leaves_the_status_and_the_counts_alone(tmp_path: Path) -> None:
    report = _build(tmp_path, _sanity({"51": 1.4886, "25": 0.1136}))
    assert _gate(report)["status"] == "fail"
    assert report["status"] == "pass"  # the binding M2.mjcf_settles passes; the logged gate counts for nothing
    assert report["counts"] == {"pass": 1, "fail": 0, "pending": 0, "exception": 0}


def test_a_scene_without_a_proxy_stage_puts_it_out_of_scope(tmp_path: Path) -> None:
    report = _build(tmp_path, _sanity({"3": 0.01}), stages=("recon", "eval"))
    assert {"id": GATE, "reason": "scene declares no proxy stage"} in report["not_in_scope"]


def test_simroom_reads_it_not_in_scope(tmp_path: Path) -> None:
    """simroom is a synthetic map: a `scope: scene` gate is measured in real-scene reports only."""
    context = ar.Context(evidence_root=tmp_path, repo_root=ROOT, attestations=[], attestations_path="a.yaml")
    gates = [g for g in _register() if g.id == GATE]
    report = ar.build_report(gates, [], _map("simroom"), context, generated=CLEAN)
    assert report["gates"] == []
    assert report["not_in_scope"] == [{"id": GATE, "reason": "scope scene: measured in real-scene reports"}]


# --- the stored evidence ---------------------------------------------------------------------------------------------


def _stored(scene: str, evidence_root: Path) -> dict[str, Any]:
    context = ar.Context(evidence_root=evidence_root, repo_root=ROOT, attestations=[], attestations_path="a.yaml")
    gates = [g for g in _register() if g.id == GATE]
    (gate,) = ar.build_report(gates, [], _map(scene), context, generated=CLEAN)["gates"]
    return dict(gate)


def test_the_committed_room_and_garden_pages_read_as_adr_048_inferred(tmp_path: Path) -> None:
    """Both maps read the committed `docs/results/<scene>.json` (base `repo`): room fails on object 11, garden
    passes, as the stored acceptance reports made on 2026-12-12 read."""
    room = _stored("mipnerf360_room", tmp_path)
    assert (room["status"], round(room["default"]["value"], 4)) == ("fail", 0.3844)
    assert room["default"]["evidence"]["path"] == "docs/results/mipnerf360_room.json"
    page = json.loads((ROOT / "docs" / "results" / "mipnerf360_room.json").read_text())
    moved = page["stages"]["proxy"]["sim_sanity"]["moved"]
    assert max(moved, key=moved.get) == "11"
    garden = _stored("mipnerf360_garden", tmp_path)
    assert (garden["status"], round(garden["default"]["value"], 7)) == ("pass", 1.33e-05)


def test_the_stored_living_room_evidence_fails_and_its_stored_report_is_unchanged(tmp_path: Path) -> None:
    """`docs/results/living_room.json` holds the proxy v3 metrics under `stages.proxy`. Written as the stage's
    `metrics.json` (where the map reads it), the gate fails on object 51; the stored report has no row for it."""
    proxy = json.loads((ROOT / "docs" / "results" / "living_room.json").read_text())["stages"]["proxy"]
    target = tmp_path / "out" / _map("living_room").sources["proxy_metrics"].path
    target.parent.mkdir(parents=True)
    target.write_text(json.dumps(proxy))
    gate = _stored("living_room", tmp_path / "out")
    assert (gate["status"], round(gate["default"]["value"], 4)) == ("fail", 1.4886)
    moved = proxy["sim_sanity"]["moved"]
    assert max(moved, key=moved.get) == "51" and round(moved["25"], 3) == 0.114
    assert proxy["sim_sanity"]["ok"] is True  # M2.mjcf_settles passes on the same settle


def _committed_report(name: str) -> dict[str, Any]:
    report: dict[str, Any] = json.loads((ROOT / "docs" / "results" / f"{name}.acceptance.json").read_text())
    return report


def test_a_stored_report_that_predates_the_gate_has_no_row_and_renders_without_it() -> None:
    """`living_room` is made again only on the owner's word, so its report has no row and its blocks do not name it."""
    report = _committed_report("living_room")
    assert GATE not in {g["id"] for g in report["gates"]} | {g["id"] for g in report["not_in_scope"]}
    assert GATE not in docs_sync.gate_block(report) and GATE not in ar.to_markdown(report)


def test_the_stored_reports_made_since_carry_the_row() -> None:
    """Room, garden and simroom were made again since 2026-12-12 and read as ADR-048 inferred."""
    room_report = _committed_report("mipnerf360_room")
    room = {g["id"]: g for g in room_report["gates"]}[GATE]
    garden = {g["id"]: g for g in _committed_report("mipnerf360_garden")["gates"]}[GATE]
    assert (room["status"], room["binding"], round(room["default"]["value"], 4)) == ("fail", False, 0.3844)
    assert (garden["status"], garden["binding"]) == ("pass", False) and garden["default"]["value"] < 1e-3
    # A logged fail does not move the scene's status, which may read pass or pending as the binding rows do.
    assert "fail" not in {g["status"] for g in room_report["gates"] if g["binding"]}
    assert room_report["status"] in ("pass", "pending")
    assert GATE in docs_sync.gate_block(room_report)
    simroom = _committed_report("simroom")
    assert GATE in {g["id"] for g in simroom["not_in_scope"]} and GATE not in {g["id"] for g in simroom["gates"]}
