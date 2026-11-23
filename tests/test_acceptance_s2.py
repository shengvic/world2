"""The non-binding `M4.blocked_motion` gate reads the S2 decision file through the acceptance report (S2-R7, A8)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from world2.eval import acceptance_report as ar
from world2.eval.gates import Gate, load_register, sha256_file

ROOT = Path(__file__).resolve().parents[1]
CLEAN = {"commit": "abc123", "when": "2026-11-17T00:00:00+00:00", "dirty": False}
GATE_ID = "M4.blocked_motion"
DECISION_PATH = "s2/decision/blocked-decision.json"


def _committed(*ids: str) -> list[Gate]:
    """The committed register entries named by `ids` (the entry under test is never a copy)."""
    by_id = {g.id: g for g in load_register(ROOT / "configs" / "gates.yaml")}
    return [by_id[i] for i in ids]


def _map(tmp_path: Path, stages: list[str]) -> ar.EvidenceMap:
    """A small real-scene map whose `blocked_decision` source is the file the tests write."""
    data = {
        "scene": "room",
        "kind": "real",
        "stages": stages,
        "synthetic": "simroom",
        "sources": {"blocked_decision": {"path": DECISION_PATH, "base": "evidence"}},
    }
    path = tmp_path / "room.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    return ar.load_evidence_map(path)


def _sim(tmp_path: Path) -> ar.EvidenceMap:
    path = tmp_path / "simroom.yaml"
    path.write_text(yaml.safe_dump({"scene": "simroom", "kind": "synthetic", "stages": ["proxy"],
                                    "synthetic": None, "sources": {}}))  # fmt: skip
    return ar.load_evidence_map(path)


def _context(evidence_root: Path, repo_root: Path) -> ar.Context:
    return ar.Context(evidence_root=evidence_root, repo_root=repo_root, attestations=[], attestations_path="a.yaml")


def _report(tmp_path: Path, closed: Any = "absent", stages: list[str] | None = None) -> dict[str, Any]:
    if closed != "absent":
        target = tmp_path / DECISION_PATH
        target.parent.mkdir(parents=True)
        target.write_text(json.dumps({"schema": "world2.blocked-decision/1", "closed": closed}))
    emap = _map(tmp_path, stages if stages is not None else ["recon", "blocked_motion"])
    return ar.build_report(_committed(GATE_ID), [], emap, _context(tmp_path, tmp_path),
                           reference=_sim(tmp_path), generated=CLEAN)  # fmt: skip


def _gate(report: dict[str, Any]) -> dict[str, Any]:
    (gate,) = [g for g in report["gates"] if g["id"] == GATE_ID]
    return gate


def test_committed_entry_is_non_binding_boolean_on_the_decision_file() -> None:
    (gate,) = _committed(GATE_ID)
    assert (gate.scope, gate.requires_stage, gate.binding) == ("scene", "blocked_motion", False)
    assert (gate.comparator, gate.threshold, gate.learned_model) == ("==", True, False)
    assert (gate.evidence.source, gate.evidence.key) == ("blocked_decision", "closed")


def test_closed_true_passes_and_records_the_file(tmp_path: Path) -> None:
    report = _report(tmp_path, closed=True)
    gate = _gate(report)
    evidence = gate["default"]["evidence"]
    assert gate["status"] == "pass" and gate["binding"] is False
    assert gate["default"]["value"] is True
    assert (evidence["source"], evidence["key"]) == ("blocked_decision", "closed")
    assert evidence["path"] == DECISION_PATH  # relative to its base
    assert evidence["sha256"] == sha256_file(tmp_path / DECISION_PATH)


def test_closed_false_fails_but_does_not_move_the_overall_status(tmp_path: Path) -> None:
    report = _report(tmp_path, closed=False)
    assert _gate(report)["status"] == "fail"
    assert report["counts"] == {"pass": 0, "fail": 0, "pending": 0, "exception": 0}
    alone = ar.build_report([], [], _map(tmp_path, ["recon"]), _context(tmp_path, tmp_path), generated=CLEAN)
    assert report["status"] == alone["status"]  # a logged failure adds nothing to the status or exit code


def test_closed_null_is_pending(tmp_path: Path) -> None:
    assert _gate(_report(tmp_path, closed=None))["status"] == "pending"


def test_missing_decision_file_is_pending_with_the_reason(tmp_path: Path) -> None:
    gate = _gate(_report(tmp_path))
    assert gate["status"] == "pending"
    assert "evidence file missing" in gate["default"]["reason"]


@pytest.mark.parametrize("closed", ["true", 1, "yes", [True]])
def test_non_boolean_closed_never_passes(tmp_path: Path, closed: Any) -> None:
    gate = _gate(_report(tmp_path, closed=closed))
    assert gate["status"] == "pending"
    assert "boolean" in gate["default"]["reason"]


def test_scene_without_the_stage_is_out_of_scope_not_pending(tmp_path: Path) -> None:
    report = _report(tmp_path, closed=True, stages=["recon"])
    assert report["gates"] == []
    assert report["not_in_scope"] == [{"id": GATE_ID, "reason": "scene declares no blocked_motion stage"}]


def test_synthetic_profile_does_not_evaluate_it(tmp_path: Path) -> None:
    sim = _sim(tmp_path)
    report = ar.build_report(_committed(GATE_ID), [], sim, _context(tmp_path, tmp_path), generated=CLEAN)
    assert report["gates"] == [] and [n["id"] for n in report["not_in_scope"]] == [GATE_ID]


def test_committed_maps_room_in_scope_pending_garden_and_simroom_out(tmp_path: Path) -> None:
    gates = _committed(GATE_ID, "M6.report_regenerated")
    maps = {n: ar.load_evidence_map(ROOT / "configs" / "evidence" / f"{n}.yaml")
            for n in ("mipnerf360_room", "mipnerf360_garden", "simroom")}  # fmt: skip
    ctx = _context(tmp_path, ROOT)  # the committed results page (base repo) is read; out/ is an empty tmp
    room = ar.build_report(gates, [], maps["mipnerf360_room"], ctx, reference=maps["simroom"], generated=CLEAN)
    assert _gate(room)["status"] == "pending"
    assert "evidence file missing" in _gate(room)["default"]["reason"]
    # `blocked_motion` is not a stage of the results page: the room's report-regenerated reading is unchanged
    assert {g["id"]: g["status"] for g in room["gates"]}["M6.report_regenerated"] == "pass"
    garden = ar.build_report(gates, [], maps["mipnerf360_garden"], ctx, reference=maps["simroom"], generated=CLEAN)
    assert GATE_ID in {n["id"] for n in garden["not_in_scope"]}
    assert "declares no blocked_motion stage" in next(n for n in garden["not_in_scope"] if n["id"] == GATE_ID)["reason"]
    sim = ar.build_report(gates, [], maps["simroom"], ctx, generated=CLEAN)
    assert GATE_ID in {n["id"] for n in sim["not_in_scope"]}
