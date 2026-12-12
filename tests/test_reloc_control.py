"""`S4.real_reloc_position` is judged only when the rendered control meets the limit (ADR-047 C2 B, built by ADR-048).

The register field `control_key` names a control the same stage measured beside the value: for the position gate the
median of the same method on views rendered at the photos' poses (`arms.control_rendered.median_position_m`), where
the answer is known. The value is judged against the gate's comparator and threshold only when the control meets the
same comparator and threshold. A control that misses reads `pending` ("control misses the limit"); a control that is
absent, null or not a number reads `pending` with the reason. The threshold (0.10 m) and the logged status are
unchanged, and `S4.real_reloc_rotation` carries no control (ADR-048 decision 6).
"""

from __future__ import annotations

import json
import math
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
)

ROOT = Path(__file__).resolve().parents[1]
CLEAN = {"commit": "abc123", "when": "2026-12-11T00:00:00+00:00", "dirty": False}
SCENE = "den"
CONTROL = "arms.control_rendered.median_position_m"
MISSES = "control misses the limit"
FILE = f"reloc_real/{SCENE}/real-reloc.json"

ENTRY: dict[str, Any] = {
    "id": "S4.real_reloc_position",
    "milestone": "S4",
    "text": "real-photo re-localisation, median planar position error <= 0.10 m [estimate] (logged until an ADR)",
    "scope": "scene",
    "requires_stage": "reloc_real",
    "comparator": "<=",
    "threshold": 0.10,
    "binding": False,
    "evidence": {"source": "real_reloc", "key": "median_position_m"},
    "control_key": CONTROL,
}


# --- the register -----------------------------------------------------------------------------------------------


def _register(tmp_path: Path, entry: dict[str, Any]) -> list[Gate]:
    path = tmp_path / "gates.yaml"
    path.write_text(yaml.safe_dump([entry], sort_keys=False))
    return load_register(path)


def test_the_control_key_parses(tmp_path: Path) -> None:
    (gate,) = _register(tmp_path, ENTRY)
    assert gate.control_key == CONTROL
    (gate,) = _register(tmp_path, {k: v for k, v in ENTRY.items() if k != "control_key"})
    assert gate.control_key is None
    (gate,) = _register(tmp_path, {**ENTRY, "threshold_key": "limit", "threshold": None})
    assert (gate.control_key, gate.threshold_key) == (CONTROL, "limit")  # the limit may be read from the file


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"control_key": ""}, "control_key"),
        ({"control_key": 7}, "control_key"),
        ({"control_key": "arms.*.median_position_m"}, "control_key"),
        ({"control_key": [CONTROL]}, "control_key"),
        ({"comparator": "==", "threshold": True}, "control_key needs a numeric comparator"),
        ({"comparator": "subset", "threshold": ["done"]}, "control_key needs a numeric comparator"),
    ],
)
def test_a_malformed_control_key_raises(tmp_path: Path, change: dict[str, Any], match: str) -> None:
    with pytest.raises(GateRegisterError, match=match):
        _register(tmp_path, {**ENTRY, **change})


def test_the_committed_register_holds_the_position_gate_to_its_control() -> None:
    register = load_register(ROOT / "configs" / "gates.yaml")
    gate = next(g for g in register if g.id == "S4.real_reloc_position")
    assert gate.control_key == CONTROL
    # the threshold, the comparator, the key of the value and the logged status did not change with the rule
    assert (gate.comparator, gate.threshold, gate.binding) == ("<=", 0.10, False)
    assert (gate.evidence.source, gate.evidence.key, gate.requires_stage) == (
        "real_reloc",
        "median_position_m",
        "reloc_real",
    )
    assert [g.id for g in register if g.control_key is not None] == ["S4.real_reloc_position"]  # rotation: none


# --- the verdict ------------------------------------------------------------------------------------------------


def _gate(**kw: Any) -> Gate:
    fields: dict[str, Any] = {
        "id": "S4.real_reloc_position",
        "milestone": "S4",
        "text": "position",
        "scope": "scene",
        "comparator": "<=",
        "threshold": 0.10,
        "binding": False,
        "evidence": EvidenceRef("real_reloc", "median_position_m"),
        "control_key": CONTROL,
    }
    return Gate(**{**fields, **kw})


def _m(value: Any, control: Any, **kw: Any) -> Measurement:
    return Measurement(
        value=value, path="p/real-reloc.json", sha256="0" * 64, key="median_position_m", control=control, **kw
    )


@pytest.mark.parametrize(
    ("value", "control", "status"),
    [(0.05, 0.08, "pass"), (0.10, 0.10, "pass"), (0.2242, 0.04, "fail"), (0.1001, 0.0, "fail")],
)
def test_a_control_that_meets_the_limit_leaves_the_value_judged(value: float, control: float, status: str) -> None:
    result = evaluate_gate(_gate(), _m(value, control))
    assert result["status"] == status
    assert result["default"]["value"] == value and "reason" not in result["default"]
    assert result["default"]["control"] == {"key": CONTROL, "value": control}


@pytest.mark.parametrize("value", [0.05, 0.2242])
def test_a_control_that_misses_the_limit_is_pending_whatever_the_value(value: float) -> None:
    result = evaluate_gate(_gate(), _m(value, 0.2316363459764773))
    assert result["status"] == "pending" and result["default"]["passes"] is None
    assert result["default"]["value"] == value  # the value stays shown beside the reason
    assert result["default"]["reason"] == f"{MISSES}: {CONTROL} is 0.2316, not <= 0.1"
    assert result["default"]["control"] == {"key": CONTROL, "value": 0.2316363459764773}


def test_the_control_is_compared_with_the_gates_own_comparator() -> None:
    gate = _gate(comparator=">=", threshold=0.9)
    assert evaluate_gate(gate, _m(0.95, 0.91))["status"] == "pass"
    missed = evaluate_gate(gate, _m(0.95, 0.5))
    assert missed["status"] == "pending" and missed["default"]["reason"] == f"{MISSES}: {CONTROL} is 0.5, not >= 0.9"


def test_a_limit_read_from_the_file_holds_the_control_too() -> None:
    gate = _gate(threshold=None, threshold_key="limit")
    assert evaluate_gate(gate, _m(0.15, 0.18, threshold=0.2))["status"] == "pass"
    missed = evaluate_gate(gate, _m(0.15, 0.25, threshold=0.2))
    assert missed["default"]["reason"] == f"{MISSES}: {CONTROL} is 0.25, not <= 0.2"


@pytest.mark.parametrize(
    ("control", "reason"),
    [
        (None, f"p/real-reloc.json: control key {CONTROL} absent"),
        ("0.08", f"control {CONTROL}: expected a finite number, got '0.08'"),
        (True, f"control {CONTROL}: expected a finite number, got True"),
        (math.nan, f"control {CONTROL}: expected a finite number, got nan"),
        ([0.08], f"control {CONTROL}: expected a finite number, got [0.08]"),
    ],
)
def test_a_control_that_cannot_be_compared_is_pending(control: Any, reason: str) -> None:
    why = f"p/real-reloc.json: control key {CONTROL} absent" if control is None else None
    result = evaluate_gate(_gate(), _m(0.05, control, control_reason=why))
    assert result["status"] == "pending" and result["default"]["reason"] == reason
    assert result["default"]["control"] == {"key": CONTROL, "value": None}


def test_a_control_with_no_reason_names_its_key() -> None:
    result = evaluate_gate(_gate(), _m(0.05, None))
    assert result["status"] == "pending" and result["default"]["reason"] == f"control {CONTROL} not read"


def test_a_value_not_judged_keeps_its_own_reason() -> None:
    """ADR-048 decision 7: no file, a short count, no value or no threshold go before the control."""
    missing = evaluate_gate(_gate(), Measurement.missing("evidence file missing: x.json"))
    assert missing["default"]["reason"] == "evidence file missing: x.json"
    assert missing["default"]["control"] == {"key": CONTROL, "value": None}
    unread = evaluate_gate(_gate(), _m(None, 0.5, reason="p/real-reloc.json: key median_position_m absent"))
    assert unread["default"]["reason"] == "p/real-reloc.json: key median_position_m absent"
    text = evaluate_gate(_gate(), _m("far", 0.5))
    assert text["default"]["reason"] == "expected a finite number, got 'far'"
    counted = _gate(count_key="n_frames", min_count=20)
    short = evaluate_gate(counted, _m(0.05, 0.5, count=12))
    assert short["default"]["reason"] == "insufficient measurement: 12 of the 20 required frames completed (n_frames)"
    enough = evaluate_gate(counted, _m(0.05, 0.5, count=40))
    assert enough["default"]["reason"].startswith(MISSES)


def test_the_control_goes_before_the_list_and_the_chain() -> None:
    """ADR-048 decision 7: the control says whether the method could measure; the list whether the value is whole."""
    gate = _gate(missing_key="missing", chain_key="chain")
    both = evaluate_gate(gate, _m(0.05, 0.5, gaps=("proxy",), gaps_reason="declared chain changed since the report"))
    assert both["default"]["reason"].startswith(MISSES)
    listed = evaluate_gate(gate, _m(0.05, 0.08, gaps=("proxy",)))
    assert listed["default"]["reason"].startswith("incomplete sum")


EXCEPTION = GateException(
    gate="S4.real_reloc_position",
    adr="ADR-999",
    protocol="another frame set",
    evidence=EvidenceRef("other_reloc", "median_position_m"),
    comparator="<=",
    threshold=0.10,
)


def test_an_exception_is_held_to_its_own_control() -> None:
    """ADR-048 decision 8: an exception changes the protocol, not the condition; its own file gives its control."""
    over = _m(0.2242, 0.04)  # the default is judged and fails, so the exception decides
    met = evaluate_gate(_gate(), over, EXCEPTION, _m(0.05, 0.06))
    assert met["status"] == "exception" and met["exception"]["control"] == {"key": CONTROL, "value": 0.06}
    missed = evaluate_gate(_gate(), over, EXCEPTION, _m(0.05, 0.3))
    assert missed["status"] == "pending" and missed["exception"]["reason"] == f"{MISSES}: {CONTROL} is 0.3, not <= 0.1"
    held = evaluate_gate(_gate(), _m(0.2242, 0.3), EXCEPTION, _m(0.05, 0.06))
    assert held["status"] == "pending" and held["default"]["reason"].startswith(MISSES)  # no exception over it


def test_a_gate_without_the_key_has_no_control_block() -> None:
    plain = _gate(control_key=None)
    result = evaluate_gate(plain, _m(0.2242, 0.2316))  # a control in the measurement is never compared
    assert result["status"] == "fail" and "control" not in result["default"] and "reason" not in result["default"]


# --- the acceptance step: the control is read from the same file ---------------------------------------------------

STAGES = ["capture", "recon", "proxy", "rollouts", "reloc_real", "eval"]


def _reloc(position: Any = 0.05, control: Any = 0.08, rotation: float = 3.3, **top: Any) -> dict[str, Any]:
    rendered = {} if control == "absent" else {"median_position_m": control, "median_rotation_deg": 3.2}
    return {
        "schema": "world2.real-reloc/1",
        "median_position_m": position,
        "median_rotation_deg": rotation,
        "arms": {"real": {"median_position_m": position}, "control_rendered": rendered},
        **top,
    }


def _build(
    tmp_path: Path,
    data: Any,
    other: Any = None,
    ids: tuple[str, ...] = ("S4.real_reloc_position",),
    plain: bool = False,
) -> dict[str, Any]:
    ev = tmp_path / "ev"
    (ev / FILE).parent.mkdir(parents=True, exist_ok=True)
    (ev / FILE).write_text(json.dumps(data))
    sources = {"real_reloc": {"path": FILE, "base": "evidence"}}
    if other is not None:
        (ev / "other.json").write_text(json.dumps(other))
        sources["other_reloc"] = {"path": "other.json", "base": "evidence"}
    emap_file = tmp_path / f"{SCENE}.yaml"
    emap_file.write_text(
        yaml.safe_dump(
            {
                "scene": SCENE,
                "kind": "real",
                "stages": STAGES,
                "synthetic": "simroom",
                "sources": sources,
            },
            sort_keys=False,
        )
    )
    gates = [g for g in load_register(ROOT / "configs" / "gates.yaml") if g.id in ids]
    if plain:
        gates = [replace(g, control_key=None) for g in gates]
    context = ar.Context(evidence_root=ev, repo_root=tmp_path, attestations=[], attestations_path="a.yaml")
    exceptions = [EXCEPTION] if other is not None else []
    return ar.build_report(gates, exceptions, ar.load_evidence_map(emap_file), context, generated=CLEAN)


def _only(report: dict[str, Any]) -> dict[str, Any]:
    (gate,) = report["gates"]
    return dict(gate)


def test_a_report_whose_control_meets_the_limit_is_judged(tmp_path: Path) -> None:
    passed = _only(_build(tmp_path / "a", _reloc(0.05, 0.08)))
    assert passed["status"] == "pass" and "reason" not in passed["default"]
    assert passed["default"]["control"] == {"key": CONTROL, "value": 0.08}
    failed = _only(_build(tmp_path / "b", _reloc(0.2242, 0.09)))
    assert failed["status"] == "fail" and failed["default"]["passes"] is False


def test_a_report_whose_control_misses_is_pending(tmp_path: Path) -> None:
    gate = _only(_build(tmp_path, _reloc(0.2242, 0.2316)))
    assert gate["status"] == "pending" and gate["default"]["value"] == 0.2242
    assert gate["default"]["reason"] == f"{MISSES}: {CONTROL} is 0.2316, not <= 0.1"


@pytest.mark.parametrize(
    ("control", "fragment"),
    [
        ("absent", f"{FILE}: control key {CONTROL} absent"),
        (None, f"{FILE}: control key {CONTROL} holds a null value"),
        ("0.08", f"control {CONTROL}: expected a finite number, got '0.08'"),
        (False, f"control {CONTROL}: expected a finite number, got False"),
    ],
)
def test_a_report_whose_control_cannot_be_compared_is_pending(tmp_path: Path, control: Any, fragment: str) -> None:
    gate = _only(_build(tmp_path, _reloc(0.05, control)))
    assert gate["status"] == "pending" and gate["default"]["reason"] == fragment
    assert gate["default"]["control"] == {"key": CONTROL, "value": None}


def test_a_report_without_the_arms_is_pending_naming_the_key(tmp_path: Path) -> None:
    gate = _only(_build(tmp_path, {"median_position_m": 0.05, "median_rotation_deg": 3.3}))
    assert gate["status"] == "pending" and gate["default"]["reason"] == f"{FILE}: control key {CONTROL} absent"


def test_a_file_without_the_value_keeps_its_own_reason(tmp_path: Path) -> None:
    gate = _only(_build(tmp_path, {"arms": {"control_rendered": {"median_position_m": 0.5}}}))
    assert gate["default"]["reason"] == f"{FILE}: key median_position_m absent"
    assert gate["default"]["control"] == {"key": CONTROL, "value": 0.5}  # read, shown, not the reason


def test_the_acceptance_step_reads_the_control_of_the_exception_evidence(tmp_path: Path) -> None:
    over = _reloc(0.2242, 0.04)
    met = _only(_build(tmp_path / "a", over, other=_reloc(0.05, 0.06)))
    assert met["status"] == "exception" and met["exception"]["control"] == {"key": CONTROL, "value": 0.06}
    missed = _only(_build(tmp_path / "b", over, other=_reloc(0.05, 0.3)))
    assert missed["status"] == "pending" and missed["exception"]["reason"].startswith(MISSES)
    unread = _only(_build(tmp_path / "c", over, other=_reloc(0.05, "absent")))
    assert unread["exception"]["reason"] == f"other.json: control key {CONTROL} absent"


def test_the_rotation_gate_reads_as_before(tmp_path: Path) -> None:
    """ADR-048 decision 6: the rotation gate has no control; a rendered control that misses does not touch it."""
    report = _build(tmp_path, _reloc(0.2242, 0.2316, rotation=3.2992), ids=("S4.real_reloc_rotation",))
    gate = _only(report)
    assert gate["status"] == "pass" and gate["default"]["value"] == 3.2992
    assert "control" not in gate["default"] and "reason" not in gate["default"]
    assert CONTROL not in docs_sync.gate_block(report) and "control" not in ar.to_markdown(report)


def test_a_gate_without_the_key_is_judged_and_rendered_as_before(tmp_path: Path) -> None:
    """The committed gate without `control_key` reads only its value: a file with a missing control, a file with
    none, and the same file without the arms give one verdict, and its block and pages carry no control (D6)."""
    reports = [
        _build(tmp_path / "a", _reloc(0.2242, 0.2316), plain=True),
        _build(tmp_path / "b", _reloc(0.2242, "absent"), plain=True),
        _build(tmp_path / "c", {"median_position_m": 0.2242, "median_rotation_deg": 3.3}, plain=True),
    ]
    blocks = [_only(r)["default"] for r in reports]
    for block in blocks:
        assert (block["value"], block["passes"]) == (0.2242, False)
        assert "control" not in block and "reason" not in block
    for report in reports:
        assert "control" not in docs_sync.gate_block(report) and "control" not in ar.to_markdown(report)
        assert docs_sync._score_cell(_only(report)) == "0.2242 · fail · logged"
    strip = [{k: v for k, v in b.items() if k != "evidence"} for b in blocks]
    assert strip[0] == strip[1] == strip[2]


# --- what the pages show -----------------------------------------------------------------------------------------


def test_the_pages_show_the_control_and_why_it_holds_the_value_back(tmp_path: Path) -> None:
    pending = _build(tmp_path / "a", _reloc(0.2242, 0.2316))
    row = docs_sync._gate_row(_only(pending))
    assert row[2] == f"<= 0.1, control `{CONTROL}` <= 0.1 (0.2316)"
    assert f"{MISSES}: {CONTROL} is 0.2316, not <= 0.1" in row[6] and "pending (logged)" in row[3]
    assert f"<= 0.1 control {CONTROL} <= 0.1 (0.2316)" in ar.to_markdown(pending)
    assert docs_sync._score_cell(_only(pending)) == (
        f"0.2242 · pending · {MISSES}: {CONTROL} is 0.2316, not <= 0.1 · logged"
    )
    judged = _build(tmp_path / "b", _reloc(0.05, 0.08))
    assert docs_sync._gate_row(_only(judged))[2] == f"<= 0.1, control `{CONTROL}` <= 0.1 (0.08)"
    assert docs_sync._score_cell(_only(judged)) == "0.05 · pass · logged"
    unread = _build(tmp_path / "c", _reloc(0.05, "absent"))
    assert f"control `{CONTROL}` <= 0.1 (—)" in docs_sync._gate_row(_only(unread))[2]
    assert f"control key {CONTROL} absent" in docs_sync._score_cell(_only(unread))


# --- the stored evidence ---------------------------------------------------------------------------------------------


def test_the_stored_living_room_evidence_reads_pending_and_its_stored_report_is_unchanged(tmp_path: Path) -> None:
    """`docs/results/living_room.json` holds the stage's two medians under `real_reloc.arms`. Written as the stage's
    file (the value at the top, as `real-reloc.json` writes it), the committed register and map read `pending`: the
    rendered control misses (0.2316 m > 0.10 m). The stored acceptance report keeps `fail` at 0.2242."""
    stored = json.loads((ROOT / "docs" / "results" / "living_room.json").read_text())["real_reloc"]
    real = stored["arms"]["real"]
    position, rotation = real["median_position_m"], real["median_rotation_deg"]
    data = {**stored, "median_position_m": position, "median_rotation_deg": rotation}
    control = stored["arms"]["control_rendered"]["median_position_m"]
    assert (round(position, 4), round(control, 4)) == (0.2242, 0.2316)
    register = load_register(ROOT / "configs" / "gates.yaml")
    emap = ar.load_evidence_map(ROOT / "configs" / "evidence" / "living_room.yaml", {g.id for g in register})
    evidence = tmp_path / "out"
    target = evidence / emap.sources["real_reloc"].path
    target.parent.mkdir(parents=True)
    target.write_text(json.dumps(data))
    context = ar.Context(evidence_root=evidence, repo_root=ROOT, attestations=[], attestations_path="a.yaml")
    gates = [g for g in register if g.id in ("S4.real_reloc_position", "S4.real_reloc_rotation")]
    held, turned = ar.build_report(gates, [], emap, context, generated=CLEAN)["gates"]
    assert held["status"] == "pending" and held["default"]["value"] == position
    assert held["default"]["reason"] == f"{MISSES}: {CONTROL} is 0.2316, not <= 0.1"
    assert turned["status"] == "pass" and turned["default"]["value"] == rotation  # 3.299 deg, as stored
    assert "control" not in turned["default"]
    recorded = json.loads((ROOT / "docs" / "results" / "living_room.acceptance.json").read_text())
    was = {g["id"]: g for g in recorded["gates"]}
    old = was["S4.real_reloc_position"]
    assert (old["status"], old["default"]["value"], old["default"]["passes"]) == ("fail", position, False)
    assert "control" not in old["default"]  # the stored report is of before the rule and is not rewritten
    assert was["S4.real_reloc_rotation"]["status"] == "pass"


def test_stored_acceptance_reports_render_without_the_control_text() -> None:
    """The committed reports predate the block: their generated blocks render as before (docs-check)."""
    for name in ("living_room", "mipnerf360_room", "mipnerf360_garden", "simroom"):
        report = json.loads((ROOT / "docs" / "results" / f"{name}.acceptance.json").read_text())
        assert all("control" not in g["default"] for g in report["gates"]), name
        assert CONTROL not in docs_sync.gate_block(report) and CONTROL not in ar.to_markdown(report), name
        assert MISSES not in docs_sync.gate_block(report), name


def test_the_score_cell_shows_the_control_reason_beside_the_count() -> None:
    """A gate with both a count and a control, held back by the control: the cell gives the count and the reason."""
    gate = _gate(count_key="n_frames", min_count=20)
    cell = docs_sync._score_cell(evaluate_gate(gate, _m(0.05, 0.3, count=20)))
    reason = f"{MISSES}: {CONTROL} is 0.3, not <= 0.1"
    assert cell == f"0.05 · pending · 20 of 20 `n_frames` · {reason} · logged"


def test_the_score_cell_takes_the_reason_from_the_exception_that_decides() -> None:
    """The default is judged and fails, so the exception decides: the cell gives the exception's reason, once."""
    held = evaluate_gate(_gate(), _m(0.2, 0.05), EXCEPTION, _m(0.05, 0.3))
    assert held["status"] == "pending"
    reason = f"{MISSES}: {CONTROL} is 0.3, not <= 0.1"
    cell = docs_sync._score_cell(held)
    assert cell == f"0.05 (ADR-999 another frame set; default 0.2) · pending · {reason} · logged"
    # the default holds the verdict back on its own control: its reason, not the exception's
    default_held = docs_sync._score_cell(evaluate_gate(_gate(), _m(0.2, 0.3), EXCEPTION, _m(0.05, 0.4)))
    assert default_held.count(MISSES) == 1 and f"{CONTROL} is 0.3," in default_held
