"""`S4.gpu_hours` is judged only on a complete sum (ADR-044 B2, accepted and built by ADR-045).

The register field `missing_key` names the eval report's list of declared GPU stages whose manifest was not
found (`gpu_hours.missing`). The gate is judged against its threshold only when that list is empty: a stage named
is `pending` ("incomplete sum"), a null list is `pending` ("no declared chain"). A report written before the
list existed is split by the acceptance step from `gpu_hours.not_found` and the evidence map's stages, so its age
alone does not turn it `pending`. The threshold (6.0) and the definition of the sum are unchanged.

The field `chain_key` (ADR-046, accepted and built by ADR-048) names the chain the list was made against
(`gpu_hours.chain`). When the report holds one, it is compared with the stages of the evidence map the report is
judged with, as sets: a stage in only one of the two is `pending` ("declared chain changed since the report"), before
the list's own reason. A null or an absent chain compares nothing.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import yaml

from world2.eval import acceptance_report as ar
from world2.eval import docs_sync
from world2.eval.gates import (
    EvidenceRef,
    Gate,
    GateException,
    GateRegisterError,
    Measurement,
    evaluate_gate,
    load_register,
    overall_status,
)

ROOT = Path(__file__).resolve().parents[1]
CLEAN = {"commit": "abc123", "when": "2026-12-09T00:00:00+00:00", "dirty": False}
SCENE = "den"
KEY = "gpu_hours.missing"
CHAIN = "gpu_hours.chain"
CHANGED = "declared chain changed since the report"
OLD = "gpu_hours.not_found, split by the declared stages"
SHORT = "incomplete sum: no manifest with metrics.seconds for"  # no manifest, or one without numeric seconds
REPORT = f"eval/{SCENE}/report.json"

ENTRY: dict[str, Any] = {
    "id": "S4.gpu_hours",
    "milestone": "S4",
    "text": "summed T4 hours of the chain, from stage manifests <= 6 [estimate] (logged until an ADR)",
    "scope": "scene",
    "requires_stage": "capture",
    "comparator": "<=",
    "threshold": 6.0,
    "binding": False,
    "evidence": {"source": "eval_report", "key": "gpu_hours.total"},
    "missing_key": KEY,
}


# --- the register -----------------------------------------------------------------------------------------------


def _register(tmp_path: Path, entry: dict[str, Any]) -> list[Gate]:
    path = tmp_path / "gates.yaml"
    path.write_text(yaml.safe_dump([entry], sort_keys=False))
    return load_register(path)


def test_the_missing_key_parses(tmp_path: Path) -> None:
    (gate,) = _register(tmp_path, ENTRY)
    assert gate.missing_key == KEY
    (gate,) = _register(tmp_path, {k: v for k, v in ENTRY.items() if k != "missing_key"})
    assert gate.missing_key is None


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"missing_key": ""}, "missing_key"),
        ({"missing_key": 7}, "missing_key"),
        ({"missing_key": "gpu_hours.*"}, "missing_key"),
        ({"missing_key": ["gpu_hours.missing"]}, "missing_key"),
        ({"comparator": "==", "threshold": True}, "numeric comparator"),
        ({"comparator": "subset", "threshold": ["done"]}, "numeric comparator"),
    ],
)
def test_a_malformed_missing_key_raises(tmp_path: Path, change: dict[str, Any], match: str) -> None:
    with pytest.raises(GateRegisterError, match=match):
        _register(tmp_path, {**ENTRY, **change})


def test_the_committed_register_judges_gpu_hours_on_a_complete_sum() -> None:
    register = load_register(ROOT / "configs" / "gates.yaml")
    gate = next(g for g in register if g.id == "S4.gpu_hours")
    assert gate.missing_key == KEY
    # the threshold, the comparator, the key of the sum and the logged status did not change with the rule
    assert (gate.comparator, gate.threshold, gate.binding) == ("<=", 6.0, False)
    assert (gate.evidence.source, gate.evidence.key) == ("eval_report", "gpu_hours.total")
    assert gate.requires_stage == "capture"
    assert [g.id for g in register if g.missing_key is not None] == ["S4.gpu_hours"]
    assert gate.chain_key == CHAIN  # ADR-046
    assert [g.id for g in register if g.chain_key is not None] == ["S4.gpu_hours"]


# --- the verdict ------------------------------------------------------------------------------------------------


def _gate(**kw: Any) -> Gate:
    fields: dict[str, Any] = {
        "id": "S4.gpu_hours",
        "milestone": "S4",
        "text": "gpu hours",
        "scope": "scene",
        "comparator": "<=",
        "threshold": 6.0,
        "binding": False,
        "evidence": EvidenceRef("eval_report", "gpu_hours.total"),
        "missing_key": KEY,
    }
    return Gate(**{**fields, **kw})


def _m(value: Any, gaps: tuple[str, ...] | None, **kw: Any) -> Measurement:
    read = {} if gaps is None else {"gaps_from": KEY}
    return Measurement(value=value, path="p/report.json", sha256="0" * 64, key="gpu_hours.total", gaps=gaps,
                       **{**read, **kw})  # fmt: skip


@pytest.mark.parametrize(("hours", "status"), [(2.2538, "pass"), (6.0, "pass"), (6.0001, "fail"), (9.5, "fail")])
def test_a_complete_sum_is_judged_on_the_threshold(hours: float, status: str) -> None:
    result = evaluate_gate(_gate(), _m(hours, ()))
    assert result["status"] == status
    assert result["default"]["value"] == hours and "reason" not in result["default"]
    assert result["default"]["missing"] == {"key": KEY, "value": [], "read_from": KEY}


@pytest.mark.parametrize("hours", [0.5, 2.2538, 9.5])
def test_a_missing_declared_stage_is_pending_whatever_the_sum(hours: float) -> None:
    """A sum that leaves a declared stage out is a lower bound: neither a pass under 6 nor a fail over it."""
    result = evaluate_gate(_gate(), _m(hours, ("proxy", "jepa_train")))
    block = result["default"]
    assert result["status"] == "pending" and block["passes"] is None
    assert block["value"] == hours  # the partial sum stays visible
    assert block["reason"] == f"{SHORT} proxy, jepa_train ({KEY})"
    assert block["missing"] == {"key": KEY, "value": ["proxy", "jepa_train"], "read_from": KEY}


def test_no_declared_chain_is_pending() -> None:
    result = evaluate_gate(_gate(), _m(1.25, None, gaps_reason=f"no declared chain ({KEY} is null)"))
    block = result["default"]
    assert result["status"] == "pending" and block["passes"] is None and block["value"] == 1.25
    assert block["reason"] == f"no declared chain ({KEY} is null)"
    assert block["missing"] == {"key": KEY, "value": None}


def test_a_list_that_was_not_read_is_pending_with_its_reason() -> None:
    why = f"p/report.json: {KEY}: expected a list of stage names, got 'proxy'"
    result = evaluate_gate(_gate(), _m(1.25, None, gaps_reason=why))
    assert result["status"] == "pending" and result["default"]["reason"] == why


def test_a_missing_file_keeps_its_own_reason() -> None:
    result = evaluate_gate(_gate(), Measurement.missing("evidence file missing: p/report.json"))
    assert result["status"] == "pending"
    assert result["default"]["reason"] == "evidence file missing: p/report.json"
    assert result["default"]["missing"] == {"key": KEY, "value": None}


def test_a_gate_without_the_key_has_no_missing_block() -> None:
    result = evaluate_gate(_gate(missing_key=None), _m(2.0, ("proxy",)))
    assert result["status"] == "pass" and "missing" not in result["default"]


EXCEPTION = GateException(
    gate="S4.gpu_hours",
    adr="ADR-999",
    protocol="another way to sum the hours",
    evidence=EvidenceRef("other_report", "gpu_hours.total"),
    comparator="<=",
    threshold=6.0,
)


def test_an_exception_is_judged_on_a_complete_sum_too() -> None:
    """An exception changes the protocol, never the completeness condition: its value needs an empty list as well.

    No exception is registered for the gate today; this keeps a later one from reading `exception` on a partial sum.
    """
    over = _m(9.5, ())  # the default protocol is complete and over the limit, so the exception decides
    passed = evaluate_gate(_gate(), over, EXCEPTION, _m(2.0, ()))
    assert passed["status"] == "exception"
    assert passed["exception"]["missing"] == {"key": KEY, "value": [], "read_from": KEY}
    failed = evaluate_gate(_gate(), over, EXCEPTION, _m(7.0, ()))
    assert failed["status"] == "fail"

    for hours in (2.0, 7.0):  # a lower bound: neither `exception` under the limit nor `fail` over it
        partial = evaluate_gate(_gate(), over, EXCEPTION, _m(hours, ("proxy",)))
        assert partial["status"] == "pending" and partial["exception"]["passes"] is None
        assert partial["exception"]["value"] == hours
        assert partial["exception"]["reason"] == f"{SHORT} proxy ({KEY})"
    unknown = evaluate_gate(_gate(), over, EXCEPTION, _m(2.0, None, gaps_reason=f"no declared chain ({KEY} is null)"))
    assert unknown["status"] == "pending" and unknown["exception"]["missing"] == {"key": KEY, "value": None}
    unread = evaluate_gate(_gate(), over, EXCEPTION, _m(2.0, None))  # a measurement made without reading the list
    assert unread["status"] == "pending" and unread["exception"]["reason"] == f"{KEY} not read"


def test_an_exception_does_not_lift_an_incomplete_default() -> None:
    result = evaluate_gate(_gate(), _m(9.5, ("proxy",)), EXCEPTION, _m(2.0, ()))
    assert result["status"] == "pending" and result["default"]["passes"] is None


def test_an_exception_carries_the_count_condition_beside_the_list() -> None:
    """Every condition of the gate reaches the exception: the list (ADR-045) and the count (ADR-043); either one
    holds its value back. No gate has both today; the count's own cases are in test_planning_validity.py."""
    gate = _gate(count_key="gpu_hours.n_stages", min_count=6)
    over = _m(9.5, (), count=6)
    complete = evaluate_gate(gate, over, EXCEPTION, _m(2.0, (), count=6))
    assert complete["status"] == "exception" and "reason" not in complete["exception"]
    assert complete["exception"]["count"] == {"key": "gpu_hours.n_stages", "value": 6, "required": 6}
    assert complete["exception"]["missing"] == {"key": KEY, "value": [], "read_from": KEY}

    few = evaluate_gate(gate, over, EXCEPTION, _m(2.0, (), count=3))
    assert few["status"] == "pending" and few["exception"]["passes"] is None
    assert few["exception"]["reason"] == "insufficient measurement: 3 of the 6 required stages completed " + (
        "(gpu_hours.n_stages)"
    )
    none = evaluate_gate(gate, over, EXCEPTION, _m(2.0, (), count=0))
    assert none["status"] == "pending" and none["exception"]["value"] is None
    partial = evaluate_gate(gate, over, EXCEPTION, _m(2.0, ("proxy",), count=6))
    assert partial["status"] == "pending" and partial["exception"]["reason"] == f"{SHORT} proxy ({KEY})"


# --- the acceptance step: the list is read from the report, or made for an older one -------------------------------

STAGES = ["capture", "recon", "proxy", "rollouts", "reloc_real", "eval"]
OUTSIDE = ["refiner_probe", "refiner_train", "refiner_eval", "edit", "blocked_motion"]


def _hours(total: float = 2.2538, **gh: Any) -> dict[str, Any]:
    return {"scene": SCENE, "gpu_hours": {"per_stage": {"recon": total}, "total": total, **gh}}


def _build(tmp_path: Path, data: Any, stages: list[str] | None = None) -> dict[str, Any]:
    ev = tmp_path / "ev"
    (ev / REPORT).parent.mkdir(parents=True, exist_ok=True)
    (ev / REPORT).write_text(json.dumps(data))
    emap_file = tmp_path / f"{SCENE}.yaml"
    emap_file.write_text(yaml.safe_dump({
        "scene": SCENE, "kind": "real", "stages": stages or STAGES, "synthetic": "simroom",
        "sources": {"eval_report": {"path": REPORT, "base": "evidence"}},
    }, sort_keys=False))  # fmt: skip
    gates = [g for g in load_register(ROOT / "configs" / "gates.yaml") if g.id == "S4.gpu_hours"]
    context = ar.Context(evidence_root=ev, repo_root=tmp_path, attestations=[], attestations_path="a.yaml")
    return ar.build_report(gates, [], ar.load_evidence_map(emap_file), context, generated=CLEAN)


def _only(report: dict[str, Any]) -> dict[str, Any]:
    (gate,) = report["gates"]
    return dict(gate)


def test_a_report_with_an_empty_list_is_judged(tmp_path: Path) -> None:
    data = _hours(not_found=OUTSIDE, chain=STAGES, outside_chain=OUTSIDE, missing=[])
    gate = _only(_build(tmp_path, data))
    assert gate["status"] == "pass" and gate["default"]["value"] == 2.2538
    assert gate["default"]["missing"] == {
        "key": KEY, "value": [], "read_from": KEY, "chain": {"key": CHAIN, "value": STAGES}
    }  # fmt: skip
    assert "reason" not in gate["default"]
    over = _only(_build(tmp_path, _hours(6.5, not_found=[], chain=STAGES, outside_chain=[], missing=[])))
    assert over["status"] == "fail" and over["default"]["value"] == 6.5


def test_a_report_naming_a_missing_stage_is_pending(tmp_path: Path) -> None:
    data = _hours(not_found=["proxy", "reloc_real", *OUTSIDE], chain=STAGES, outside_chain=OUTSIDE,
                  missing=["proxy", "reloc_real"])  # fmt: skip
    report = _build(tmp_path, data)
    gate = _only(report)
    assert gate["status"] == "pending" and gate["default"]["passes"] is None
    assert gate["default"]["reason"] == f"{SHORT} proxy, reloc_real ({KEY})"
    assert gate["default"]["value"] == 2.2538
    assert overall_status(report["gates"])[0] == "pending"  # a logged gate: it never counts as a pass


def test_a_report_made_without_a_declared_chain_is_pending(tmp_path: Path) -> None:
    data = _hours(not_found=OUTSIDE, chain=None, chain_source=None, outside_chain=None, missing=None)
    gate = _only(_build(tmp_path, data))
    assert gate["status"] == "pending"
    assert gate["default"]["reason"] == f"no declared chain ({KEY} is null)"
    assert gate["default"]["missing"] == {"key": KEY, "value": None}


def test_an_older_report_is_split_from_not_found_and_the_declared_stages(tmp_path: Path) -> None:
    """A report from before the `missing` key: every stage of `not_found` lies outside the map's stages, so the
    sum is complete and is judged. Its age alone does not make it pending."""
    gate = _only(_build(tmp_path, _hours(not_found=OUTSIDE)))
    assert gate["status"] == "pass" and gate["default"]["value"] == 2.2538
    assert gate["default"]["missing"] == {"key": KEY, "value": [], "read_from": OLD}
    assert "reason" not in gate["default"]


def test_an_older_report_missing_a_declared_stage_is_pending(tmp_path: Path) -> None:
    gate = _only(_build(tmp_path, _hours(not_found=["proxy", *OUTSIDE, "reloc_real"])))
    assert gate["status"] == "pending"
    assert gate["default"]["reason"] == f"{SHORT} proxy, reloc_real ({OLD})"
    assert gate["default"]["missing"] == {"key": KEY, "value": ["proxy", "reloc_real"], "read_from": OLD}


@pytest.mark.parametrize(
    ("gh", "fragment"),
    [
        ({}, "gpu_hours.not_found"),  # neither list: nothing says which stages the sum covers
        ({"missing": "proxy"}, "expected a list of stage names"),
        ({"missing": ["proxy", 3]}, "expected a list of stage names"),
        ({"missing": {"proxy": True}}, "expected a list of stage names"),
        ({"not_found": "proxy"}, "expected a list of stage names"),
        ({"not_found": None}, "gpu_hours.not_found"),
    ],
)
def test_a_report_whose_lists_cannot_be_read_is_pending(tmp_path: Path, gh: dict[str, Any], fragment: str) -> None:
    gate = _only(_build(tmp_path, _hours(**gh)))
    assert gate["status"] == "pending" and gate["default"]["passes"] is None
    assert fragment in gate["default"]["reason"] and REPORT in gate["default"]["reason"]
    assert gate["default"]["missing"]["value"] is None


def _build_with_exception(tmp_path: Path, default: Any, other: Any) -> dict[str, Any]:
    ev = tmp_path / "ev"
    other_path = f"eval/{SCENE}/other.json"
    (ev / REPORT).parent.mkdir(parents=True, exist_ok=True)
    (ev / REPORT).write_text(json.dumps(default))
    (ev / other_path).write_text(json.dumps(other))
    emap_file = tmp_path / f"{SCENE}.yaml"
    emap_file.write_text(yaml.safe_dump({
        "scene": SCENE, "kind": "real", "stages": STAGES, "synthetic": "simroom",
        "sources": {
            "eval_report": {"path": REPORT, "base": "evidence"},
            "other_report": {"path": other_path, "base": "evidence"},
        },
    }, sort_keys=False))  # fmt: skip
    gates = [g for g in load_register(ROOT / "configs" / "gates.yaml") if g.id == "S4.gpu_hours"]
    context = ar.Context(evidence_root=ev, repo_root=tmp_path, attestations=[], attestations_path="a.yaml")
    return ar.build_report(gates, [EXCEPTION], ar.load_evidence_map(emap_file), context, generated=CLEAN)


def test_the_acceptance_step_reads_the_list_of_the_exception_evidence(tmp_path: Path) -> None:
    """The exception's own file must show a complete sum: the list is read from it, not from the default's file."""
    over = _hours(6.5, not_found=[], missing=[])
    complete = _only(_build_with_exception(tmp_path / "a", over, _hours(2.0, not_found=OUTSIDE, missing=[])))
    assert complete["status"] == "exception" and complete["exception"]["value"] == 2.0
    assert complete["exception"]["missing"] == {"key": KEY, "value": [], "read_from": KEY}

    partial = _only(_build_with_exception(tmp_path / "b", over, _hours(2.0, not_found=["proxy"], missing=["proxy"])))
    assert partial["status"] == "pending" and partial["exception"]["passes"] is None
    assert partial["exception"]["reason"] == f"{SHORT} proxy ({KEY})"

    older = _only(_build_with_exception(tmp_path / "c", over, _hours(2.0, not_found=["reloc_real", *OUTSIDE])))
    assert older["status"] == "pending" and older["exception"]["reason"] == f"{SHORT} reloc_real ({OLD})"

    no_list = _only(_build_with_exception(tmp_path / "d", over, _hours(2.0)))
    assert no_list["status"] == "pending" and "gpu_hours.not_found" in no_list["exception"]["reason"]


def test_a_key_without_a_parent_is_read_at_the_top_of_the_file() -> None:
    assert ar._read_gaps({"missing": []}, "missing", STAGES, "r.json") == {"gaps": (), "gaps_from": "missing"}
    assert ar._read_gaps({"missing": None}, "missing", STAGES, "r.json") == {
        "gaps_reason": "no declared chain (missing is null)"
    }
    older = ar._read_gaps({"not_found": ["proxy", "edit"]}, "missing", STAGES, "r.json")
    assert older == {"gaps": ("proxy",), "gaps_from": "not_found, split by the declared stages"}
    assert "not_found" in ar._read_gaps({}, "missing", STAGES, "r.json")["gaps_reason"]


def test_an_older_report_cannot_be_split_without_declared_stages() -> None:
    """With no stages in the evidence map nothing says which stages of `not_found` are declared: no verdict."""
    data = _hours(not_found=["proxy", *OUTSIDE])
    assert ar._read_gaps(data, KEY, [], REPORT) == {
        "gaps_reason": "no declared chain (the evidence map names no stages to split gpu_hours.not_found by)"
    }
    # the report's own list needs no map: it is read as written
    assert ar._read_gaps(_hours(missing=[]), KEY, [], REPORT) == {"gaps": (), "gaps_from": KEY}


def test_a_report_without_the_sum_keeps_the_missing_key_reason(tmp_path: Path) -> None:
    gate = _only(_build(tmp_path, {"scene": SCENE}))
    assert gate["status"] == "pending" and "gpu_hours.total" in gate["default"]["reason"]


def test_the_scope_rule_is_unchanged(tmp_path: Path) -> None:
    report = _build(tmp_path, _hours(missing=[]), stages=["recon", "eval"])
    assert report["gates"] == []
    assert report["not_in_scope"] == [{"id": "S4.gpu_hours", "reason": "scene declares no capture stage"}]


# --- the stored living_room evidence keeps its verdict -------------------------------------------------------------


def test_the_stored_living_room_report_is_still_judged_and_passes(tmp_path: Path) -> None:
    """`docs/results/living_room.json` predates the `missing` key. Against the committed living_room map its five
    stages of `not_found` all lie outside the declared chain, so the rule reads the same verdict the stored
    acceptance report holds: pass at 2.2538."""
    stored = json.loads((ROOT / "docs" / "results" / "living_room.json").read_text())
    assert "missing" not in stored["gpu_hours"] and stored["gpu_hours"]["total"] == 2.2538
    register = load_register(ROOT / "configs" / "gates.yaml")
    emap = ar.load_evidence_map(ROOT / "configs" / "evidence" / "living_room.yaml", {g.id for g in register})
    assert not set(stored["gpu_hours"]["not_found"]) & set(emap.stages)
    evidence = tmp_path / "out"
    target = evidence / emap.sources["eval_report"].path
    target.parent.mkdir(parents=True)
    target.write_text(json.dumps(stored))
    context = ar.Context(evidence_root=evidence, repo_root=ROOT, attestations=[], attestations_path="a.yaml")
    gates = [g for g in register if g.id == "S4.gpu_hours"]
    gate = _only(ar.build_report(gates, [], emap, context, generated=CLEAN))
    assert gate["status"] == "pass" and gate["default"]["value"] == 2.2538
    assert gate["default"]["missing"] == {"key": KEY, "value": [], "read_from": OLD}
    recorded = json.loads((ROOT / "docs" / "results" / "living_room.acceptance.json").read_text())
    (was,) = [g for g in recorded["gates"] if g["id"] == "S4.gpu_hours"]
    assert (was["status"], was["default"]["value"], was["default"]["passes"]) == ("pass", 2.2538, True)
    assert "missing" not in was["default"]  # the stored report is of before the rule and is not rewritten


def test_stored_acceptance_reports_render_without_the_missing_text() -> None:
    """The committed reports predate the block: their generated blocks render as before (docs-check)."""
    for name in ("living_room", "mipnerf360_room", "mipnerf360_garden", "simroom"):
        report = json.loads((ROOT / "docs" / "results" / f"{name}.acceptance.json").read_text())
        assert KEY not in docs_sync.gate_block(report), name
        assert KEY not in ar.to_markdown(report), name
        assert CHAIN not in docs_sync.gate_block(report) and CHAIN not in ar.to_markdown(report), name  # ADR-046


# --- what the pages show -----------------------------------------------------------------------------------------


def test_the_pages_show_the_list_the_gate_was_judged_on(tmp_path: Path) -> None:
    pending = _build(tmp_path / "a", _hours(not_found=["proxy"], chain=STAGES, outside_chain=[], missing=["proxy"]))
    row = docs_sync._gate_row(_only(pending))
    assert f"on `{KEY}` empty ([proxy])" in row[2] and f"{SHORT} proxy" in row[6]
    assert "pending (logged)" in row[3]
    assert f"on {KEY} empty ([proxy])" in ar.to_markdown(pending)
    assert f"{SHORT} proxy" in docs_sync._score_cell(_only(pending))
    judged = _build(tmp_path / "b", _hours(not_found=[], chain=STAGES, outside_chain=[], missing=[]))
    assert f"on `{KEY}` empty ([])" in docs_sync._gate_row(_only(judged))[2]
    assert f"on {KEY} empty ([])" in ar.to_markdown(judged)
    assert docs_sync._score_cell(_only(judged)) == "2.254 · pass · logged"
    unchained = _build(tmp_path / "c", _hours(not_found=[], missing=None))
    assert f"on `{KEY}` empty (—)" in docs_sync._gate_row(_only(unchained))[2]
    assert "no declared chain" in docs_sync._score_cell(_only(unchained))


# --- the declared chain (ADR-046, accepted and built by ADR-048) ------------------------------------------------


def test_the_chain_key_parses_beside_the_missing_key(tmp_path: Path) -> None:
    (gate,) = _register(tmp_path, {**ENTRY, "chain_key": CHAIN})
    assert (gate.missing_key, gate.chain_key) == (KEY, CHAIN)
    (gate,) = _register(tmp_path, ENTRY)
    assert gate.chain_key is None


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"missing_key": None, "chain_key": CHAIN}, "chain_key needs missing_key"),
        ({"chain_key": "gpu_hours.*"}, "chain_key"),
        ({"chain_key": ""}, "chain_key"),
        ({"chain_key": ["gpu_hours.chain"]}, "chain_key"),
    ],
)
def test_a_malformed_chain_key_raises(tmp_path: Path, change: dict[str, Any], match: str) -> None:
    entry = {k: v for k, v in {**ENTRY, **change}.items() if v is not None}
    with pytest.raises(GateRegisterError, match=match):
        _register(tmp_path, entry)


def _chained(chain: Any, missing: Any = (), total: float = 2.2538, **gh: Any) -> dict[str, Any]:
    """A report written against `chain`, as `gpu_hours()` writes one since ADR-043."""
    listed = list(missing) if isinstance(missing, tuple) else missing
    return _hours(total, not_found=[], chain=chain, chain_source=f"configs/evidence/{SCENE}.yaml", missing=listed, **gh)


def test_an_equal_chain_is_judged_on_the_list(tmp_path: Path) -> None:
    passed = _only(_build(tmp_path / "a", _chained(STAGES)))
    assert passed["status"] == "pass" and "reason" not in passed["default"]
    over = _only(_build(tmp_path / "b", _chained(STAGES, total=6.5)))
    assert over["status"] == "fail" and over["default"]["passes"] is False
    short = _only(_build(tmp_path / "c", _chained(STAGES, ("proxy",))))
    assert short["status"] == "pending" and short["default"]["reason"] == f"{SHORT} proxy ({KEY})"


def test_a_reordered_chain_with_repeats_is_judged(tmp_path: Path) -> None:
    """The chain is compared as a set: the order of `stages` has no bearing on the sum."""
    gate = _only(_build(tmp_path, _chained([*reversed(STAGES), "recon"])))
    assert gate["status"] == "pass" and "reason" not in gate["default"]


@pytest.mark.parametrize(
    ("chain", "map_only", "report_only"),
    [
        ([s for s in STAGES if s != "reloc_real"], "reloc_real", "none"),  # the map gained a stage after the report
        ([*STAGES, "jepa_train"], "none", "jepa_train"),  # the map lost one
        (["capture", "recon", "proxy", "jepa_train", "jepa_train", "eval"], "rollouts, reloc_real", "jepa_train"),
    ],
)
@pytest.mark.parametrize("total", [2.2538, 6.5])
def test_a_changed_chain_is_pending_naming_the_stages(
    tmp_path: Path, chain: list[str], map_only: str, report_only: str, total: float
) -> None:
    """A list made against another chain says nothing about this one: neither pass under the limit nor fail over."""
    report = _build(tmp_path, _chained(chain, total=total))
    gate = _only(report)
    assert gate["status"] == "pending" and gate["default"]["passes"] is None
    assert gate["default"]["value"] == total  # the partial sum stays visible beside the reason
    assert gate["default"]["reason"] == (
        f"{CHANGED}: in the map only: {map_only}; in the report only: {report_only} "
        f"({CHAIN}, from configs/evidence/{SCENE}.yaml)"
    )
    assert gate["default"]["missing"] == {"key": KEY, "value": [], "read_from": KEY,
                                          "chain": {"key": CHAIN, "value": chain}}  # fmt: skip
    assert overall_status(report["gates"])[0] == "pending"


def test_a_changed_chain_goes_before_the_lists_own_reason(tmp_path: Path) -> None:
    named = _only(_build(tmp_path / "a", _chained([*STAGES, "jepa_train"], ("proxy",))))
    assert named["status"] == "pending" and named["default"]["reason"].startswith(f"{CHANGED}: in the map only: none")
    unread = _only(_build(tmp_path / "b", _chained([*STAGES, "jepa_train"], "proxy")))
    assert unread["status"] == "pending" and unread["default"]["reason"].startswith(CHANGED)


def test_a_chain_without_its_source_is_named_by_its_key(tmp_path: Path) -> None:
    data = _hours(not_found=[], chain=["capture"], missing=[])
    gate = _only(_build(tmp_path, data))
    assert gate["default"]["reason"].endswith(f"in the report only: none ({CHAIN})")


@pytest.mark.parametrize("chain", ["proxy", ["proxy", 3], {"proxy": True}, [["proxy"]]])
def test_a_chain_that_is_not_a_list_of_names_is_pending(tmp_path: Path, chain: Any) -> None:
    gate = _only(_build(tmp_path, _chained(chain)))
    assert gate["status"] == "pending" and gate["default"]["passes"] is None
    assert gate["default"]["reason"].startswith(f"{REPORT}: {CHAIN}: expected a list of stage names")
    assert "chain" not in gate["default"]["missing"]


def test_a_null_chain_compares_nothing(tmp_path: Path) -> None:
    """`chain` and `missing` are null together when the scene had no map: "no declared chain", as ADR-045 rules."""
    gate = _only(_build(tmp_path, _hours(not_found=[], chain=None, chain_source=None, missing=None)))
    assert gate["status"] == "pending" and gate["default"]["reason"] == f"no declared chain ({KEY} is null)"
    assert gate["default"]["missing"] == {"key": KEY, "value": None}
    listed = _only(_build(tmp_path / "b", _hours(not_found=[], chain=None, missing=[])))
    assert listed["status"] == "pass" and "chain" not in listed["default"]["missing"]


def test_an_absent_chain_is_judged_and_rendered_as_before(tmp_path: Path) -> None:
    """A report from before ADR-043 has no chain: its `not_found` is split by the map, as ADR-045 rules. The report
    and both pages are those of a gate without `chain_key`, byte for byte (D6 of ADR-048's build)."""
    gates = [g for g in load_register(ROOT / "configs" / "gates.yaml") if g.id == "S4.gpu_hours"]
    plain = [replace(g, chain_key=None) for g in gates]
    cases = (_hours(not_found=OUTSIDE), _hours(not_found=["proxy", *OUTSIDE]), _hours(missing=[]), _hours(missing=None))
    for i, data in enumerate(cases):
        with_key = _build(tmp_path / f"r{i}", data)
        emap = ar.load_evidence_map(tmp_path / f"r{i}" / f"{SCENE}.yaml")
        context = ar.Context(evidence_root=tmp_path / f"r{i}" / "ev", repo_root=tmp_path, attestations=[],
                             attestations_path="a.yaml")  # fmt: skip
        without = ar.build_report(plain, [], emap, context, generated=CLEAN)
        assert with_key["gates"] == without["gates"], data
        assert "chain" not in _only(with_key)["default"]["missing"]
        assert docs_sync.gate_block(with_key) == docs_sync.gate_block(without)
        assert ar.to_markdown(with_key) == ar.to_markdown(without)


def test_the_chain_of_the_exception_evidence_is_compared(tmp_path: Path) -> None:
    """The exception's own file must show the chain the scene declares: its value is held back on its own chain."""
    over = _chained(STAGES, total=6.5)  # the default is judged and fails, so the exception decides
    equal = _only(_build_with_exception(tmp_path / "a", over, _chained(STAGES, total=2.0)))
    assert equal["status"] == "exception" and "reason" not in equal["exception"]
    assert equal["exception"]["missing"]["chain"] == {"key": CHAIN, "value": STAGES}

    changed = _only(_build_with_exception(tmp_path / "b", over, _chained([*STAGES, "jepa_train"], total=2.0)))
    assert changed["status"] == "pending" and changed["exception"]["passes"] is None
    why = changed["exception"]["reason"]
    assert why.startswith(f"{CHANGED}: in the map only: none; in the report only: jepa_train")
    assert "reason" not in changed["default"] and changed["default"]["passes"] is False  # the default's own chain

    # the default's chain changed and the exception's did not: the default is held back on its own file
    moved = _only(_build_with_exception(tmp_path / "c", _chained(["capture"], total=6.5), _chained(STAGES, total=2.0)))
    assert moved["default"]["reason"].startswith(CHANGED) and "reason" not in moved["exception"]
    assert moved["status"] == "pending"


def test_another_reason_keeps_its_place_before_the_chain() -> None:
    """A value not judged for another reason (no file, no value, a short count) keeps that reason (ADR-046 §3)."""
    changed = f"{CHANGED}: in the map only: none; in the report only: jepa_train ({CHAIN})"
    gate = _gate(chain_key=CHAIN, count_key="gpu_hours.n_stages", min_count=6)
    short = evaluate_gate(gate, _m(2.0, (), count=3, gaps_reason=changed, chain=("jepa_train",)))
    assert short["status"] == "pending"
    assert short["default"]["reason"].startswith("insufficient measurement: 3 of the 6")
    no_value = evaluate_gate(gate, _m(None, (), count=6, gaps_reason=changed, reason="gpu_hours.total absent"))
    assert no_value["default"]["reason"] == "gpu_hours.total absent"
    judged = evaluate_gate(gate, _m(2.0, (), count=6, gaps_reason=changed, chain=("jepa_train",)))
    assert judged["status"] == "pending" and judged["default"]["reason"] == changed


def test_a_chain_key_at_the_top_of_the_file() -> None:
    assert ar._read_gaps({"missing": [], "chain": ["a"]}, "missing", ["a"], "r.json", "chain") == {
        "gaps": (), "gaps_from": "missing", "chain": ("a",)
    }  # fmt: skip
    assert ar._read_gaps({"missing": [], "chain": ["a"]}, "missing", ["a", "b"], "r.json", "chain") == {
        "gaps": (), "gaps_from": "missing", "chain": ("a",),
        "gaps_reason": f"{CHANGED}: in the map only: b; in the report only: none (chain)",
    }  # fmt: skip


def test_the_pages_show_why_a_changed_chain_is_held_back(tmp_path: Path) -> None:
    report = _build(tmp_path, _chained([*STAGES, "jepa_train"]))
    gate = _only(report)
    assert CHANGED in docs_sync._score_cell(gate) and "pending" in docs_sync._score_cell(gate)
    assert CHANGED in docs_sync._gate_row(gate)[6]
    assert CHANGED in ar.to_markdown(report)


# --- keys that index a list ------------------------------------------------------------------------------------


def _build_indexed(tmp_path: Path, data: Any, **keys: str) -> dict[str, Any]:
    """A gate whose `missing_key` or `chain_key` takes a numeric segment into a list, judged with map stages
    `[recon, proxy]`."""
    entry = {k: v for k, v in ENTRY.items() if k != "requires_stage"}
    entry.update({"evidence": {"source": "eval_report", "key": "total"}, "missing_key": "missing", **keys})
    ev = tmp_path / "ev"
    (ev / REPORT).parent.mkdir(parents=True, exist_ok=True)
    (ev / REPORT).write_text(json.dumps(data))
    emap_file = tmp_path / f"{SCENE}.yaml"
    emap_file.write_text(yaml.safe_dump({
        "scene": SCENE, "kind": "real", "stages": ["recon", "proxy"], "synthetic": "simroom",
        "sources": {"eval_report": {"path": REPORT, "base": "evidence"}},
    }, sort_keys=False))  # fmt: skip
    context = ar.Context(evidence_root=ev, repo_root=tmp_path, attestations=[], attestations_path="a.yaml")
    return ar.build_report(_register(tmp_path, entry), [], ar.load_evidence_map(emap_file), context, generated=CLEAN)


def test_a_chain_key_into_a_list_is_compared(tmp_path: Path) -> None:
    behind = {"total": 2, "missing": [], "chains": [["recon"]]}
    short = _only(_build_indexed(tmp_path / "a", behind, chain_key="chains.0"))
    assert short["status"] == "pending" and short["default"]["passes"] is None
    assert short["default"]["reason"] == f"{CHANGED}: in the map only: proxy; in the report only: none (chains.0)"
    bad = _only(_build_indexed(tmp_path / "b", {"total": 2, "missing": [], "chains": ["bad"]}, chain_key="chains.0"))
    assert bad["status"] == "pending"
    assert bad["default"]["reason"] == f"{REPORT}: chains.0: expected a list of stage names, got 'bad'"
    equal = {"total": 2, "missing": [], "chains": [["proxy", "recon"]]}
    assert _only(_build_indexed(tmp_path / "c", equal, chain_key="chains.0"))["status"] == "pass"


def test_a_missing_key_into_a_list_is_read(tmp_path: Path) -> None:
    listed = _only(_build_indexed(tmp_path / "a", {"total": 2, "lists": [["proxy"]]}, missing_key="lists.0"))
    assert listed["status"] == "pending" and listed["default"]["reason"] == f"{SHORT} proxy (lists.0)"
    empty = _only(_build_indexed(tmp_path / "b", {"total": 2, "lists": [[]]}, missing_key="lists.0"))
    assert empty["status"] == "pass" and "reason" not in empty["default"]
    null = _only(_build_indexed(tmp_path / "c", {"total": 2, "lists": [None]}, missing_key="lists.0"))
    assert null["status"] == "pending" and null["default"]["reason"] == "no declared chain (lists.0 is null)"
