"""Gate register, exceptions and status logic (S1-A2; the logic behind S1-A3, S1-A4, S1-A5)."""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

import pytest
import yaml

from world2.eval.gates import (
    Condition,
    EvidenceRef,
    Gate,
    GateException,
    GateRegisterError,
    Measurement,
    accepted_adrs,
    check_exceptions,
    evaluate_gate,
    load_exceptions,
    load_register,
    overall_status,
    parse_evidence_ref,
    sha256_file,
    verify_hashes,
)

ROOT = Path(__file__).resolve().parents[1]

ENTRY: dict[str, Any] = {
    "id": "M1.resume_psnr",
    "milestone": "M1",
    "text": "PSNR within 0.1 dB after a resume",
    "scope": "scene",
    "requires_stage": "recon",
    "comparator": "<=",
    "threshold": 0.1,
    "binding": True,
    "evidence": {"source": "resume_independent", "key": "psnr_difference_db"},
}


def _gate(**overrides: Any) -> Gate:
    fields: dict[str, Any] = {
        "id": "M1.resume_psnr",
        "milestone": "M1",
        "text": "PSNR within 0.1 dB after a resume",
        "scope": "scene",
        "comparator": "<=",
        "threshold": 0.1,
        "binding": True,
        "evidence": EvidenceRef("resume_independent", "psnr_difference_db"),
    }
    fields.update(overrides)
    return Gate(**fields)


def _exception(**overrides: Any) -> GateException:
    fields: dict[str, Any] = {
        "gate": "M1.resume_psnr",
        "adr": "ADR-023",
        "protocol": "shared-prefix",
        "evidence": EvidenceRef("gpu_diagnostic_audit", "max_restart_difference_db"),
        "comparator": "<=",
        "threshold": 0.1,
    }
    fields.update(overrides)
    return GateException(**fields)


def _measured(value: float | bool, path: str = "validation/a.json", key: str = "k") -> Measurement:
    return Measurement(value=value, path=path, sha256="0" * 64, key=key)


def _write_yaml(path: Path, data: Any) -> Path:
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    return path


# --- status rules ---------------------------------------------------------------------------------


def test_missing_default_measurement_is_pending() -> None:
    result = evaluate_gate(_gate(), None)
    assert result["status"] == "pending"
    assert result["default"]["passes"] is None
    missing = Measurement.missing("file not found", path="validation/a.json", key="k")
    result = evaluate_gate(_gate(), missing)
    assert result["status"] == "pending"
    assert result["default"]["reason"] == "file not found"
    assert result["default"]["evidence"] == {"path": "validation/a.json", "sha256": None, "key": "k"}


def test_unreadable_values_are_pending_never_pass() -> None:
    assert evaluate_gate(_gate(), _measured(float("nan")))["status"] == "pending"
    assert evaluate_gate(_gate(), _measured(True))["status"] == "pending"  # a bool is not a number
    boolean = _gate(id="M3.determinism", milestone="M3", comparator="==", threshold=True)
    assert evaluate_gate(boolean, _measured(1.0))["status"] == "pending"  # a number is not a bool


_NO_RECORD = [
    pytest.param({"path": None, "sha256": "0" * 64}, id="no-path"),
    pytest.param({"path": "validation/a.json", "sha256": None}, id="no-sha256"),
    pytest.param({"path": None, "sha256": None}, id="neither"),
]


@pytest.mark.parametrize("record", _NO_RECORD)
@pytest.mark.parametrize("value", [0.05, 0.2], ids=["would-pass", "would-fail"])
def test_default_value_without_evidence_record_is_pending(record: dict[str, Any], value: float) -> None:
    result = evaluate_gate(_gate(), Measurement(value=value, key="k", **record))
    assert result["status"] == "pending"
    assert result["default"]["passes"] is None
    assert result["default"]["reason"] == "no evidence record"


@pytest.mark.parametrize("record", _NO_RECORD)
@pytest.mark.parametrize("value", [0.07, 0.2], ids=["would-pass", "would-fail"])
def test_exception_value_without_evidence_record_is_pending(record: dict[str, Any], value: float) -> None:
    result = evaluate_gate(
        _gate(),
        _measured(0.1535),
        exception=_exception(),
        exception_measurement=Measurement(value=value, key="k", **record),
    )
    assert result["status"] == "pending"
    assert result["exception"]["passes"] is None
    assert result["exception"]["reason"] == "no evidence record"


def test_passing_default_is_pass_with_evidence_record() -> None:
    result = evaluate_gate(_gate(), _measured(0.05, path="validation/r.json", key="psnr_difference_db"))
    assert result["status"] == "pass"
    assert result["id"] == "M1.resume_psnr"
    assert result["binding"] is True
    assert result["default"] == {
        "value": 0.05,
        "comparator": "<=",
        "threshold": 0.1,
        "passes": True,
        "evidence": {"path": "validation/r.json", "sha256": "0" * 64, "key": "psnr_difference_db"},
    }
    assert result["exception"] is None
    assert result["split"] is None


def test_failing_default_without_exception_is_fail() -> None:
    result = evaluate_gate(_gate(), _measured(0.1535))
    assert result["status"] == "fail"
    assert result["default"]["passes"] is False


@pytest.mark.parametrize(
    ("comparator", "threshold", "value", "passes"),
    [
        (">=", 24.0, 24.0, True),
        (">=", 24.0, 23.9, False),
        (">", 0.0, 0.0, False),
        ("<", 0.02, 0.0199, True),
        ("<", 0.02, 0.02, False),
        ("<=", 0.1, 0.1, True),
        ("==", True, True, True),
        ("==", True, False, False),
    ],
)
def test_comparators(comparator: str, threshold: float | bool, value: float | bool, passes: bool) -> None:
    gate = _gate(comparator=comparator, threshold=threshold)
    assert evaluate_gate(gate, _measured(value))["status"] == ("pass" if passes else "fail")


def test_failing_default_with_passing_exception_is_exception_and_shows_both() -> None:
    result = evaluate_gate(
        _gate(),
        _measured(0.1535, path="validation/independent.json"),
        exception=_exception(),
        exception_measurement=_measured(0.0746, path="validation/gpu-diagnostic-audit.json"),
    )
    assert result["status"] == "exception"
    assert result["default"]["value"] == 0.1535
    assert result["default"]["passes"] is False
    assert result["exception"]["adr"] == "ADR-023"
    assert result["exception"]["protocol"] == "shared-prefix"
    assert result["exception"]["value"] == 0.0746
    assert result["exception"]["passes"] is True
    assert result["exception"]["evidence"]["path"] == "validation/gpu-diagnostic-audit.json"


def test_exception_with_missing_measurement_is_pending() -> None:
    result = evaluate_gate(_gate(), _measured(0.1535), exception=_exception())
    assert result["status"] == "pending"
    assert result["exception"]["passes"] is None
    missing = Measurement.missing("no record that the committed profile was read")
    result = evaluate_gate(_gate(), _measured(0.1535), exception=_exception(), exception_measurement=missing)
    assert result["status"] == "pending"
    assert result["exception"]["reason"] == "no record that the committed profile was read"


def test_exception_with_failing_measurement_is_fail() -> None:
    result = evaluate_gate(_gate(), _measured(0.1535), exception=_exception(), exception_measurement=_measured(0.2))
    assert result["status"] == "fail"
    assert result["exception"]["passes"] is False


def test_passing_default_stays_pass_when_an_exception_exists() -> None:
    result = evaluate_gate(_gate(), _measured(0.05), exception=_exception(), exception_measurement=_measured(0.07))
    assert result["status"] == "pass"


def test_missing_default_stays_pending_even_with_a_passing_exception() -> None:
    result = evaluate_gate(_gate(), None, exception=_exception(), exception_measurement=_measured(0.07))
    assert result["status"] == "pending"


def test_exception_for_another_gate_is_rejected() -> None:
    with pytest.raises(ValueError, match=r"M3\.depth_alignment"):
        evaluate_gate(_gate(), _measured(0.2), exception=_exception(gate="M3.depth_alignment"))


def test_learned_model_gate_records_split_and_window_is_legacy() -> None:
    learned = _gate(id="M4.critic_auroc", milestone="M4", comparator=">=", threshold=0.8, learned_model=True)
    assert evaluate_gate(learned, _measured(0.86), split="rollout")["split"] == "rollout"
    assert evaluate_gate(learned, _measured(0.86), split="window")["split"] == "legacy"
    assert evaluate_gate(learned, _measured(0.86))["split"] == "unknown"
    with pytest.raises(ValueError, match="split"):
        evaluate_gate(learned, _measured(0.86), split="random")
    assert evaluate_gate(_gate(), _measured(0.05), split="window")["split"] is None


# --- overall status and exit codes ----------------------------------------------------------------


def _result(status: str, binding: bool = True) -> dict[str, Any]:
    return {"id": "x", "status": status, "binding": binding}


def test_overall_status_and_exit_codes() -> None:
    assert overall_status([_result("pass"), _result("exception")]) == ("pass", 0)
    assert overall_status([_result("pass"), _result("pending")]) == ("pending", 2)
    assert overall_status([_result("pending"), _result("fail"), _result("pass")]) == ("fail", 1)


def test_logged_gates_never_change_the_exit_code() -> None:
    assert overall_status([_result("pass"), _result("fail", binding=False)]) == ("pass", 0)
    assert overall_status([_result("pass"), _result("pending", binding=False)]) == ("pass", 0)


def test_no_binding_gate_is_not_a_pass() -> None:
    assert overall_status([]) == ("pending", 2)
    assert overall_status([_result("pass", binding=False)]) == ("pending", 2)


def test_unknown_status_is_rejected() -> None:
    with pytest.raises(ValueError, match="skipped"):
        overall_status([_result("skipped")])


# --- register and exceptions loaders --------------------------------------------------------------


def test_load_register_reads_entries(tmp_path: Path) -> None:
    learned = {**ENTRY, "id": "M4.critic_auroc", "milestone": "M4", "learned_model": True}
    gates = load_register(_write_yaml(tmp_path / "gates.yaml", [ENTRY, learned]))
    assert [g.id for g in gates] == ["M1.resume_psnr", "M4.critic_auroc"]
    assert gates[0].evidence == EvidenceRef("resume_independent", "psnr_difference_db")
    assert gates[0].requires_stage == "recon"
    assert gates[0].learned_model is False
    assert gates[1].learned_model is True


def test_register_accepts_s3_ids(tmp_path: Path) -> None:
    """S3 gates use milestone S3; the id prefix must match the milestone, and only M or S ids load."""
    s3 = {**ENTRY, "id": "S3.x", "milestone": "S3", "binding": False}
    assert [g.id for g in load_register(_write_yaml(tmp_path / "s3.yaml", [s3]))] == ["S3.x"]
    with pytest.raises(GateRegisterError, match=r"S3\.x"):
        load_register(_write_yaml(tmp_path / "wrong.yaml", [{**s3, "milestone": "M3"}]))
    with pytest.raises(GateRegisterError, match=re.escape("id must look like 'M1.psnr' or 'S3.locality_psnr'")):
        load_register(_write_yaml(tmp_path / "x3.yaml", [{**s3, "id": "X3.x", "milestone": "X3"}]))


# --- subset: every measured string is one the gate accepts (M6.report_regenerated) -------------------

STATUSES_OK = ("done", "partial")


def _list_measured(value: Any) -> Measurement:
    return Measurement(value=value, path="docs/results/room.json", sha256="0" * 64, key="sources.*.status")


@pytest.mark.parametrize(
    ("value", "status"),
    [(["done"], "pass"), (["done", "partial"], "pass"), (["partial", "done"], "pass"), (["done", "failed"], "fail")],
)
def test_subset_passes_when_every_value_is_accepted(value: list[str], status: str) -> None:
    gate = _gate(comparator="subset", threshold=STATUSES_OK)
    assert evaluate_gate(gate, _list_measured(value))["status"] == status


@pytest.mark.parametrize("value", [[], "done", ["done", 1], 1.0, True])
def test_subset_on_an_empty_or_wrong_typed_value_does_not_pass(value: Any) -> None:
    result = evaluate_gate(_gate(comparator="subset", threshold=STATUSES_OK), _list_measured(value))
    assert result["status"] == "pending"
    assert result["default"]["passes"] is None and result["default"]["reason"]


def _without(entry: dict[str, Any], field: str) -> dict[str, Any]:
    return {k: v for k, v in entry.items() if k != field}


@pytest.mark.parametrize(
    ("entries", "match"),
    [
        ([_without(ENTRY, "threshold")], "M1.resume_psnr"),
        ([_without(ENTRY, "evidence")], "M1.resume_psnr"),
        ([{**ENTRY, "evidence": {"source": "x"}}], "M1.resume_psnr"),
        ([{**ENTRY, "comparator": "~="}], "M1.resume_psnr"),
        ([{**ENTRY, "scope": "planet"}], "M1.resume_psnr"),
        ([ENTRY, ENTRY], "duplicate.*M1.resume_psnr"),
        ([{**ENTRY, "milestone": "M2"}], "M1.resume_psnr"),
        ([{**ENTRY, "threshold": "0.1"}], "M1.resume_psnr"),
        ([{**ENTRY, "comparator": "==", "threshold": 1.0}], "M1.resume_psnr"),
        ([{**ENTRY, "comparator": "subset", "threshold": "done"}], "subset"),
        ([{**ENTRY, "comparator": "subset", "threshold": []}], "subset"),
        ([{**ENTRY, "comparator": "subset", "threshold": True}], "subset"),
        ([{**ENTRY, "comparator": "subset", "threshold": ["done", 1]}], "subset"),
        ([{**_without(ENTRY, "threshold"), "comparator": "subset", "threshold_key": "k"}], "subset"),
        ([{**ENTRY, "binding": "yes"}], "M1.resume_psnr"),
        ([{**ENTRY, "thresold": 0.2}], "M1.resume_psnr"),
        ([_without(ENTRY, "id")], "entry 0"),
        ([], "empty"),
        ({"gates": []}, "list"),
    ],
)
def test_malformed_register_raises(tmp_path: Path, entries: Any, match: str) -> None:
    with pytest.raises(GateRegisterError, match=match):
        load_register(_write_yaml(tmp_path / "gates.yaml", entries))


EXCEPTION_ENTRY: dict[str, Any] = {
    "gate": "M1.resume_psnr",
    "adr": "ADR-023",
    "protocol": "shared-prefix",
    "evidence": {"source": "gpu_diagnostic_audit", "key": "max_restart_difference_db"},
    "comparator": "<=",
    "threshold": 0.1,
}


def test_load_exceptions_reads_entries_against_the_register_beside_it(tmp_path: Path) -> None:
    _write_yaml(tmp_path / "gates.yaml", [ENTRY])
    dense = {**EXCEPTION_ENTRY, "profile": "configs/validation/synthetic-dense.yaml"}
    exceptions = load_exceptions(_write_yaml(tmp_path / "gate_exceptions.yaml", [dense]))
    assert exceptions == [
        GateException(
            gate="M1.resume_psnr",
            adr="ADR-023",
            protocol="shared-prefix",
            evidence=EvidenceRef("gpu_diagnostic_audit", "max_restart_difference_db"),
            comparator="<=",
            threshold=0.1,
            profile="configs/validation/synthetic-dense.yaml",
        )
    ]


def test_empty_exceptions_file_is_an_empty_list(tmp_path: Path) -> None:
    _write_yaml(tmp_path / "gates.yaml", [ENTRY])
    (tmp_path / "gate_exceptions.yaml").write_text("# no exceptions yet\n[]\n")
    assert load_exceptions(tmp_path / "gate_exceptions.yaml") == []


@pytest.mark.parametrize(
    ("entries", "match"),
    [
        ([{**EXCEPTION_ENTRY, "gate": "M9.unknown"}], "M9.unknown"),
        ([EXCEPTION_ENTRY, EXCEPTION_ENTRY], "duplicate.*M1.resume_psnr"),
        ([_without(EXCEPTION_ENTRY, "adr")], "M1.resume_psnr"),
        ([{**EXCEPTION_ENTRY, "comparator": "!="}], "M1.resume_psnr"),
        ([{**EXCEPTION_ENTRY, "adr": "023"}], "M1.resume_psnr"),
    ],
)
def test_malformed_exceptions_raise(tmp_path: Path, entries: Any, match: str) -> None:
    gates = [load_register(_write_yaml(tmp_path / "gates.yaml", [ENTRY]))[0]]
    path = _write_yaml(tmp_path / "gate_exceptions.yaml", entries)
    with pytest.raises(GateRegisterError, match=match):
        load_exceptions(path, gates)


# --- ADR check (S1-A4 logic) ----------------------------------------------------------------------

DECISIONS = """# Architecture Decision Records

## ADR-001 — Something old (accepted, 2026-11-02)
**Decision.** Text that mentions (accepted, 2026-11-02) in prose.

## ADR-021 — Product requirements (proposed, 2026-11-13)
**Decision.** Reports use four statuses; this ADR is accepted once the owner says so.

## ADR-023 — M1 resume gate (accepted, 2026-11-14)
"""


def test_accepted_adrs_reads_the_status_in_each_heading(tmp_path: Path) -> None:
    path = tmp_path / "DECISIONS.md"
    path.write_text(DECISIONS)
    assert accepted_adrs(path) == {"ADR-001", "ADR-023"}


def test_accepted_adrs_on_the_committed_decisions_file() -> None:
    accepted = accepted_adrs(ROOT / "memory" / "DECISIONS.md")
    assert {"ADR-023", "ADR-024"} <= accepted
    assert not {"ADR-021", "ADR-022"} & accepted


def test_check_exceptions_accepts_an_accepted_adr() -> None:
    check_exceptions([_exception()], {"ADR-023"})


def test_exception_citing_a_missing_adr_raises() -> None:
    with pytest.raises(GateRegisterError, match="ADR-099"):
        check_exceptions([_exception(adr="ADR-099")], {"ADR-023"})


def test_exception_citing_a_proposed_adr_raises(tmp_path: Path) -> None:
    path = tmp_path / "DECISIONS.md"
    path.write_text(DECISIONS)
    with pytest.raises(GateRegisterError, match="ADR-021"):
        check_exceptions([_exception(adr="ADR-021")], accepted_adrs(path))


# --- hashing (S1-A5 logic) ------------------------------------------------------------------------


def test_sha256_file(tmp_path: Path) -> None:
    path = tmp_path / "a.json"
    path.write_bytes(b"abc")
    assert sha256_file(path) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_verify_hashes_reports_changed_and_deleted_files(tmp_path: Path) -> None:
    (tmp_path / "validation").mkdir()
    for name in ("same.json", "changed.json", "deleted.json", "exc.json"):
        (tmp_path / "validation" / name).write_text('{"v": 1}')

    def entry(gate_id: str, name: str, exception: str | None = None) -> dict[str, Any]:
        rel = f"validation/{name}"
        result: dict[str, Any] = {
            "id": gate_id,
            "status": "pass",
            "default": {"evidence": {"path": rel, "sha256": sha256_file(tmp_path / rel), "key": "v"}},
            "exception": None,
        }
        if exception is not None:
            erel = f"validation/{exception}"
            result["exception"] = {"evidence": {"path": erel, "sha256": sha256_file(tmp_path / erel), "key": "v"}}
        return result

    pending = {"id": "M5.lpips", "status": "pending", "default": {"evidence": {"path": None, "sha256": None}}}
    report = {
        "gates": [
            entry("M1.psnr", "same.json"),
            entry("M1.ssim", "changed.json"),
            entry("M2.mask_iou", "deleted.json"),
            entry("M1.resume_psnr", "same.json", exception="exc.json"),
            pending,
        ]
    }
    (tmp_path / "validation" / "changed.json").write_text('{"v": 2}')
    (tmp_path / "validation" / "deleted.json").unlink()
    (tmp_path / "validation" / "exc.json").write_text('{"v": 3}')
    problems = verify_hashes(report, tmp_path)
    assert {(p["id"], p["part"], p["problem"]) for p in problems} == {
        ("M1.ssim", "default", "changed"),
        ("M2.mask_iou", "default", "missing"),
        ("M1.resume_psnr", "exception", "changed"),
    }
    assert verify_hashes({"gates": [entry("M1.psnr", "same.json")]}, tmp_path) == []


def test_verify_hashes_does_not_read_paths_outside_the_evidence_root(tmp_path: Path) -> None:
    root = tmp_path / "evidence"
    root.mkdir()
    (tmp_path / "secret.json").write_text("{}")

    def entry(gate_id: str, rel: str) -> dict[str, Any]:
        return {"id": gate_id, "default": {"evidence": {"path": rel, "sha256": "0" * 64, "key": "v"}}}

    report = {"gates": [entry("M1.psnr", "../secret.json"), entry("M1.ssim", str(tmp_path / "secret.json"))]}
    problems = verify_hashes(report, root)
    assert {(p["id"], p["problem"]) for p in problems} == {
        ("M1.psnr", "outside the evidence root"),
        ("M1.ssim", "outside the evidence root"),
    }
    assert all(p["actual"] is None for p in problems)


# --- evidence reference vocabulary (Task 2) -------------------------------------------------------


def test_measurement_without_a_key_is_pending() -> None:
    result = evaluate_gate(_gate(), Measurement(value=0.05, path="validation/a.json", sha256="0" * 64))
    assert result["status"] == "pending"
    assert result["default"]["reason"] == "no evidence record"


def test_measurement_with_keys_and_reduce_is_an_evidence_record() -> None:
    gate = _gate(id="M1.resume_steps", comparator="==", threshold=True)
    keys = ("full.steps", "resumed.steps")
    measured = Measurement(value=True, path="v/a.json", sha256="0" * 64, keys=keys, reduce="all_equal")
    result = evaluate_gate(gate, measured)
    assert result["status"] == "pass"
    assert result["default"]["evidence"] == {
        "path": "v/a.json",
        "sha256": "0" * 64,
        "keys": ["full.steps", "resumed.steps"],
        "reduce": "all_equal",
    }


def test_threshold_key_reads_the_threshold_from_the_measurement() -> None:
    gate = _gate(id="M5.lpips", milestone="M5", comparator="<", threshold=None, threshold_key="lpips_proxy")
    result = evaluate_gate(gate, Measurement(value=0.36, path="a.json", sha256="0" * 64, key="k", threshold=0.79))
    assert result["status"] == "pass"
    assert result["default"]["threshold"] == 0.79
    assert result["default"]["threshold_key"] == "lpips_proxy"
    assert evaluate_gate(gate, _measured(0.9))["status"] == "pending"  # no threshold value read
    missing = Measurement(value=0.36, path="a.json", sha256="0" * 64, key="k", reason="threshold key absent")
    result = evaluate_gate(gate, missing)
    assert result["status"] == "pending"
    assert result["default"]["reason"] == "threshold key absent"


def test_equality_with_a_list_of_strings() -> None:
    gate = _gate(id="M6.report_regenerated", milestone="M6", comparator="==", threshold=("done",))
    assert evaluate_gate(gate, _measured(["done"]))["status"] == "pass"  # type: ignore[arg-type]
    assert evaluate_gate(gate, _measured(["done", "partial"]))["status"] == "fail"  # type: ignore[arg-type]
    assert evaluate_gate(gate, _measured(True))["status"] == "pending"
    assert evaluate_gate(gate, _measured(["done"]))["default"]["threshold"] == ["done"]  # type: ignore[arg-type]


def test_load_register_reads_the_new_evidence_vocabulary(tmp_path: Path) -> None:
    entries = [
        {**ENTRY, "id": "M1.resume_steps", "comparator": "==", "threshold": True,
         "evidence": {"source": "audit", "keys": ["full.steps", "resumed.steps"], "reduce": "all_equal"}},
        {**ENTRY, "id": "M5.lpips", "milestone": "M5", "comparator": "<", "threshold": None,
         "threshold_key": "lpips_proxy", "evidence": {"source": "refiner_eval", "key": "lpips_refined"}},
        {**ENTRY, "id": "M6.report_regenerated", "milestone": "M6", "comparator": "==", "threshold": ["done"],
         "evidence": {"source": "eval_report", "key": "sources.*.status", "reduce": "distinct"}},
    ]  # fmt: skip
    entries[1].pop("threshold")
    gates = load_register(_write_yaml(tmp_path / "gates.yaml", entries))
    assert gates[0].evidence == EvidenceRef("audit", keys=("full.steps", "resumed.steps"), reduce="all_equal")
    assert gates[1].threshold is None and gates[1].threshold_key == "lpips_proxy"
    assert gates[2].threshold == ("done",)
    assert gates[2].evidence == EvidenceRef("eval_report", "sources.*.status", reduce="distinct")


@pytest.mark.parametrize(
    ("evidence", "match"),
    [
        ({"source": "a", "key": "x.*.y"}, "reduce"),
        ({"source": "a", "keys": ["x", "y"]}, "reduce"),
        ({"source": "a", "key": "x.*.*", "reduce": "max"}, r"\*"),
        ({"source": "a", "key": "x", "keys": ["y"], "reduce": "max"}, "key"),
        ({"source": "a", "key": "x.*", "reduce": "mean"}, "reduce"),
        ({"source": "a", "keys": [], "reduce": "max"}, "keys"),
        ({"source": "a", "keys": "x", "reduce": "max"}, "keys"),
        ({"source": "a", "key": "x..y"}, "key"),
    ],
)
def test_malformed_evidence_reference_raises(tmp_path: Path, evidence: dict[str, Any], match: str) -> None:
    with pytest.raises(GateRegisterError, match=match):
        load_register(_write_yaml(tmp_path / "gates.yaml", [{**ENTRY, "evidence": evidence}]))


@pytest.mark.parametrize(
    "changes",
    [
        pytest.param({"threshold_key": "x"}, id="threshold-and-threshold_key"),
        pytest.param({"threshold": None}, id="neither"),
        pytest.param({"comparator": "==", "threshold": ["done", 1]}, id="list-with-a-number"),
        pytest.param({"comparator": ">=", "threshold": ["done"]}, id="list-with-a-numeric-comparator"),
    ],
)
def test_malformed_thresholds_raise(tmp_path: Path, changes: dict[str, Any]) -> None:
    entry = {**ENTRY, **changes}
    if entry.get("threshold") is None:
        entry.pop("threshold")
    with pytest.raises(GateRegisterError, match=r"M1.resume_psnr"):
        load_register(_write_yaml(tmp_path / "gates.yaml", [entry]))


# --- loader hardening (Task 1 review) -------------------------------------------------------------


@pytest.mark.parametrize(
    "field",
    ["id", "milestone", "text", "scope", "comparator", "requires_stage", "binding", "evidence", "threshold_key"],
)
def test_list_in_any_register_field_raises_a_register_error(tmp_path: Path, field: str) -> None:
    entry = {**ENTRY, field: ["x"]}
    if field == "threshold_key":
        entry.pop("threshold")
    with pytest.raises(GateRegisterError):
        load_register(_write_yaml(tmp_path / "gates.yaml", [entry]))


@pytest.mark.parametrize("field", ["gate", "adr", "protocol", "comparator", "profile", "evidence"])
def test_list_in_any_exception_field_raises_a_register_error(tmp_path: Path, field: str) -> None:
    gates = load_register(_write_yaml(tmp_path / "gates.yaml", [ENTRY]))
    path = _write_yaml(tmp_path / "gate_exceptions.yaml", [{**EXCEPTION_ENTRY, field: ["x"]}])
    with pytest.raises(GateRegisterError):
        load_exceptions(path, gates)


def test_non_string_field_names_raise_a_register_error(tmp_path: Path) -> None:
    (tmp_path / "gates.yaml").write_text(yaml.safe_dump([{**ENTRY, 1: "x"}]))
    with pytest.raises(GateRegisterError, match="unknown field"):
        load_register(tmp_path / "gates.yaml")


@pytest.mark.parametrize(
    "changes",
    [{"threshold": 0.2}, {"comparator": "<"}, {"threshold": None, "threshold_key": "x"}],
    ids=["threshold", "comparator", "threshold_key"],
)
def test_exception_must_keep_the_gates_comparison(tmp_path: Path, changes: dict[str, Any]) -> None:
    gates = load_register(_write_yaml(tmp_path / "gates.yaml", [ENTRY]))
    entry = {**EXCEPTION_ENTRY, **changes}
    if entry.get("threshold") is None:
        entry.pop("threshold")
    with pytest.raises(GateRegisterError, match=r"M1.resume_psnr.*(comparator|threshold)"):
        load_exceptions(_write_yaml(tmp_path / "gate_exceptions.yaml", [entry]), gates)


def test_missing_register_or_exceptions_file_names_the_path(tmp_path: Path) -> None:
    with pytest.raises(GateRegisterError, match=re.escape(str(tmp_path / "nope.yaml"))):
        load_register(tmp_path / "nope.yaml")
    gates = load_register(_write_yaml(tmp_path / "gates.yaml", [ENTRY]))
    with pytest.raises(GateRegisterError, match=re.escape(str(tmp_path / "none.yaml"))):
        load_exceptions(tmp_path / "none.yaml", gates)


# --- the committed register against docs/03 §2 (S1-A2) --------------------------------------------


def _doc_gate_ids() -> list[str]:
    text = (ROOT / "docs" / "03-eval-plan.md").read_text()
    section = text.split("## 2. Gates per milestone", 1)[1].splitlines()
    first = next(i for i, line in enumerate(section) if line.startswith("|"))
    rows: list[str] = []
    for line in section[first:]:
        if not line.startswith("|"):
            break  # the gates table is the first contiguous table of the section
        rows.append(line)
    header = [cell.strip() for cell in rows[0].strip("|").split("|")]
    column = header.index("ID")
    ids: list[str] = []
    for row in rows[2:]:
        cell = row.strip("|").split("|")[column].strip()
        for part in cell.split("<br>"):
            gate_id = part.strip().strip("`")
            assert re.fullmatch(r"[MS]\d\.[a-z0-9_]+", gate_id), f"malformed gate ID {part!r} in docs/03 §2"
            ids.append(gate_id)
    return ids


def test_docs03_table_and_committed_register_list_the_same_gates() -> None:
    doc_ids = _doc_gate_ids()
    register = load_register(ROOT / "configs" / "gates.yaml")
    register_ids = [g.id for g in register]
    assert len(doc_ids) == len(set(doc_ids)), "a gate ID appears twice in docs/03 §2"
    assert sorted(set(doc_ids) - set(register_ids)) == [], "gates in docs/03 §2 without a register entry"
    assert sorted(set(register_ids) - set(doc_ids)) == [], "register entries without a row in docs/03 §2"


def test_committed_register_and_exceptions_load() -> None:
    register = load_register(ROOT / "configs" / "gates.yaml")
    by_id = {g.id: g for g in register}
    assert by_id["M4.blocked_auroc"].binding is False
    milestone_gates = [g for g in register if g.id.startswith("M")]
    assert {g.id for g in milestone_gates if not g.binding} == {
        "M2.settle_displacement", "M4.blocked_auroc", "M4.blocked_motion",
    }  # fmt: skip
    s3_gates = [g for g in register if g.id.startswith("S3.")]
    assert sorted(g.id for g in s3_gates) == [
        "S3.determinism", "S3.locality_psnr", "S3.settle_penetration", "S3.source_unchanged",
    ]  # fmt: skip
    assert not any(g.binding for g in s3_gates)
    s4_gates = [g for g in register if g.id.startswith("S4.")]
    assert sorted(g.id for g in s4_gates) == [
        "S4.gpu_hours", "S4.real_reloc_position", "S4.real_reloc_rotation", "S4.registered_frac", "S4.scale_error",
    ]  # fmt: skip
    assert not any(g.binding for g in s4_gates)
    assert {g.id for g in register} == (
        {g.id for g in milestone_gates} | {g.id for g in s3_gates} | {g.id for g in s4_gates}
    )
    assert by_id["M1.psnr"].threshold == 24.0
    exceptions = load_exceptions(ROOT / "configs" / "gate_exceptions.yaml", register)
    check_exceptions(exceptions, accepted_adrs(ROOT / "memory" / "DECISIONS.md"))


# --- list-index segments in dotted keys (fix round 1: probe gates read the primary attempt) ----------


@pytest.mark.parametrize("key", ["attempts.0.peak_gb", "views.12.m", "attempts.0"])
def test_numeric_list_index_segment_is_a_valid_key(key: str) -> None:
    assert parse_evidence_ref({"source": "s", "key": key}, "g") == EvidenceRef("s", key)


def test_committed_probe_gates_read_the_primary_attempt() -> None:
    gates = {g.id: g for g in load_register(ROOT / "configs" / "gates.yaml")}
    assert gates["M5.probe_memory"].evidence == EvidenceRef("refiner_probe", "attempts.0.peak_gb")
    assert gates["M5.probe_step_time"].evidence == EvidenceRef("refiner_probe", "attempts.0.s_per_step")


# --- final-review fix wave (A5, A6, A9, A10, A15, A16) ------------------------------------------------


def test_list_threshold_equality_ignores_order() -> None:
    """A16 (progress.md:84): `==` over a list of strings compares the sorted lists."""
    gate = _gate(comparator="==", threshold=("a", "b"))
    measured = Measurement(value=["b", "a"], path="validation/a.json", sha256="0" * 64, key="k")
    assert evaluate_gate(gate, measured)["status"] == "pass"


def test_exception_with_a_subset_comparator_loads(tmp_path: Path) -> None:
    """A16 (progress.md:106): an exception may keep a gate's `subset` comparison."""
    entry = {**ENTRY, "comparator": "subset", "threshold": ["done", "partial"],
             "evidence": {"source": "eval_report", "key": "sources.*.status", "reduce": "distinct"}}  # fmt: skip
    gates = load_register(_write_yaml(tmp_path / "gates.yaml", [entry]))
    exception = {**EXCEPTION_ENTRY, "comparator": "subset", "threshold": ["done", "partial"],
                 "evidence": {"source": "eval_report", "key": "sources.*.status", "reduce": "distinct"}}  # fmt: skip
    [loaded] = load_exceptions(_write_yaml(tmp_path / "gate_exceptions.yaml", [exception]), gates)
    assert loaded.comparator == "subset" and loaded.threshold == ("done", "partial")


def test_is_sha256_reduce_applies_to_a_plain_key_only() -> None:
    assert parse_evidence_ref({"source": "s", "key": "a.b", "reduce": "is_sha256"}, "g") == EvidenceRef(
        "s", "a.b", reduce="is_sha256"
    )
    with pytest.raises(GateRegisterError, match="is_sha256"):
        parse_evidence_ref({"source": "s", "key": "a.*", "reduce": "is_sha256"}, "g")
    with pytest.raises(GateRegisterError, match="is_sha256"):
        parse_evidence_ref({"source": "s", "keys": ["a", "b"], "reduce": "is_sha256"}, "g")


CONDITIONS = [
    {"text": "resume-a restored exactly", "evidence": {"source": "gpu_diagnostic_audit",
                                                      "key": "restore_state_reports.resume-a.exact"},
     "comparator": "==", "threshold": True},
    {"text": "more than 2,000 steps", "evidence": {"source": "gpu_diagnostic_audit", "key": "steps_all"},
     "comparator": ">", "threshold": 2000},
]  # fmt: skip


def test_exception_conditions_load(tmp_path: Path) -> None:
    """A5: an exception lists the conditions its ADR states; each is read from evidence."""
    _write_yaml(tmp_path / "gates.yaml", [ENTRY])
    [loaded] = load_exceptions(
        _write_yaml(tmp_path / "gate_exceptions.yaml", [{**EXCEPTION_ENTRY, "conditions": CONDITIONS}])
    )
    assert loaded.conditions == (
        Condition("resume-a restored exactly",
                  EvidenceRef("gpu_diagnostic_audit", "restore_state_reports.resume-a.exact"), "==", True),
        Condition("more than 2,000 steps", EvidenceRef("gpu_diagnostic_audit", "steps_all"), ">", 2000.0),
    )  # fmt: skip


@pytest.mark.parametrize(
    ("conditions", "match"),
    [
        ("not a list", "conditions"),
        ([{**CONDITIONS[0], "text": ""}], "text"),
        ([_without(CONDITIONS[0], "evidence")], "evidence"),
        ([{**CONDITIONS[0], "comparator": "~"}], "comparator"),
        ([{**_without(CONDITIONS[1], "threshold"), "threshold_key": "x"}], "threshold_key"),
        ([{**CONDITIONS[0], "extra": 1}], "unknown field"),
    ],
)
def test_malformed_exception_conditions_raise(tmp_path: Path, conditions: Any, match: str) -> None:
    gates = load_register(_write_yaml(tmp_path / "gates.yaml", [ENTRY]))
    path = _write_yaml(tmp_path / "gate_exceptions.yaml", [{**EXCEPTION_ENTRY, "conditions": conditions}])
    with pytest.raises(GateRegisterError, match=match):
        load_exceptions(path, gates)


def test_register_note_commit_key_and_stages_key_load(tmp_path: Path) -> None:
    """A9 note, A7 commit_key, A10 stages_key."""
    m6 = {**ENTRY, "id": "M6.report_regenerated", "milestone": "M6", "comparator": "subset",
          "threshold": ["done", "partial"], "stages_key": "sources",
          "evidence": {"source": "eval_report", "key": "sources.*.status", "reduce": "distinct"}}  # fmt: skip
    check = {**ENTRY, "id": "M0.check_green", "milestone": "M0", "comparator": "==", "threshold": True,
             "commit_key": "commit", "note": "a note"}  # fmt: skip
    gates = {g.id: g for g in load_register(_write_yaml(tmp_path / "gates.yaml", [m6, check]))}
    assert gates["M6.report_regenerated"].stages_key == "sources"
    assert gates["M0.check_green"].commit_key == "commit" and gates["M0.check_green"].note == "a note"
    assert gates["M0.check_green"].stages_key is None and gates["M6.report_regenerated"].note is None


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"stages_key": "sources"}, "stages_key"),  # only with comparator subset
        ({"stages_key": "a.*"}, "stages_key"),
        ({"commit_key": "a.*"}, "commit_key"),
        ({"note": ""}, "note"),
    ],
)
def test_malformed_note_commit_key_and_stages_key_raise(tmp_path: Path, changes: dict[str, Any], match: str) -> None:
    with pytest.raises(GateRegisterError, match=match):
        load_register(_write_yaml(tmp_path / "gates.yaml", [{**ENTRY, **changes}]))


def test_note_is_part_of_the_gate_result() -> None:
    """A9: a register note travels into the report entry; the status rule does not change."""
    result = evaluate_gate(_gate(note="proxy: a note"), _measured(0.05))
    assert result["note"] == "proxy: a note" and result["status"] == "pass"
    assert "note" not in evaluate_gate(_gate(), _measured(0.05))


def test_reason_of_a_judged_measurement_is_kept() -> None:
    """A10: a measurement that was judged may still say why (the stages missing from the report)."""
    gate = _gate(comparator="subset", threshold=STATUSES_OK)
    measured = Measurement(value=["done", "missing"], path="r.json", sha256="0" * 64, key="k", reason="why")
    result = evaluate_gate(gate, measured)
    assert result["status"] == "fail" and result["default"]["reason"] == "why"


def test_verify_hashes_flags_a_judged_block_without_path_or_hash(tmp_path: Path) -> None:
    """A6: a verdict whose evidence names no file cannot be re-checked, so verify does not succeed."""
    report = {"gates": [
        {"id": "M1.psnr", "default": {"passes": True, "evidence": {"sha256": "0" * 64, "key": "psnr"}}},
        {"id": "M1.ssim", "default": {"passes": None, "evidence": {"path": None, "sha256": None}}},
    ]}  # fmt: skip
    problems = verify_hashes(report, tmp_path)
    assert [(p["id"], p["part"], p["problem"]) for p in problems] == [("M1.psnr", "default", "not verifiable")]


def test_verify_hashes_checks_profile_attested_file_and_condition_evidence(tmp_path: Path) -> None:
    """A6: the profile hash of an exception, the attested file and each condition's file are re-hashed."""
    repo, evidence = tmp_path / "repo", tmp_path / "out"
    for root, name in ((repo, "profile.yaml"), (evidence, "attested.json"), (evidence, "audit.json")):
        root.mkdir(exist_ok=True)
        (root / name).write_text("{}")
    sha = sha256_file(repo / "profile.yaml")
    report = {"gates": [
        {"id": "M3.depth_alignment", "default": {"evidence": {}},
         "exception": {"evidence": {}, "profile": "profile.yaml", "profile_sha256": sha,
                       "conditions": [{"text": "c", "evidence": {"path": "audit.json", "sha256": sha}}]}},
        {"id": "M1.ply_opens", "default": {"evidence": {"attested_path": "attested.json", "attested_base": "evidence",
                                                         "attested_sha256": sha}}},
    ]}  # fmt: skip
    assert verify_hashes(report, evidence, repo) == []
    (repo / "profile.yaml").write_text("changed")
    (evidence / "attested.json").write_text("changed")
    (evidence / "audit.json").write_text("changed")
    problems = {(p["id"], p["part"], p["problem"]) for p in verify_hashes(report, evidence, repo)}
    assert problems == {
        ("M3.depth_alignment", "exception profile", "changed"),
        ("M3.depth_alignment", "exception condition 0", "changed"),
        ("M1.ply_opens", "default attested file", "changed"),
    }


def test_committed_register_notes_and_keys() -> None:
    """A7, A9, A10, A14 on the committed register."""
    gates = {g.id: g for g in load_register(ROOT / "configs" / "gates.yaml")}
    assert gates["M3.determinism"].note == "proxy: two settles end in the same MuJoCo state hash; no rollout replay"
    assert gates["M0.check_green"].commit_key == "commit"
    assert gates["M6.report_regenerated"].stages_key == "sources"
    assert gates["M5.lpips"].learned_model is True


def test_committed_resume_exception_states_every_condition_of_adr_023() -> None:
    """A5: exact restoration of both restarts, the verified shared prefix, the step count, the same evaluation."""
    register = load_register(ROOT / "configs" / "gates.yaml")
    [resume] = [e for e in load_exceptions(ROOT / "configs" / "gate_exceptions.yaml", register)
                if e.gate == "M1.resume_psnr"]  # fmt: skip
    keys = {c.evidence.key for c in resume.conditions}
    assert keys == {
        "restore_state_reports.resume-a.exact",
        "restore_state_reports.resume-b.exact",
        "shared_prefix_sha256_verified",
        "steps_all",
        "same_eval_cameras_and_configs",
    }
    assert resume.evidence.keys is not None and len(resume.evidence.keys) == 3 and resume.evidence.reduce == "max"


# --- thresholds of docs/03 §2 against the register (A15) ----------------------------------------------

_OPERATORS = {"≥": ">=", "≤": "<=", "<": "<", ">": ">"}
_PAIR = re.compile(r"(≥|≤|<|>)\s*(\d+(?:\.\d+)?)\s*(%|cm|min|°|GB|GPU-h|s/step|dB|m)?")
_NUMBER = re.compile(r"(\d+(?:\.\d+)?)\s*(%|cm|min|°|GB|GPU-h|s/step|dB|m)?")
_SCALE = {"%": 0.01, "cm": 0.01, "min": 60.0}
# Rows whose condition names the number without an operator; only the number is compared.
NUMBER_ONLY = {"M1.colmap_rotation": "1°", "M1.resume_psnr": "within 0.1 dB", "M3.throughput": "within the 4 GPU-h"}


def _doc_gate_cells() -> dict[str, str]:
    """Gate id -> the Gate cell of its docs/03 §2 row, without the bold result notes (`**...**`)."""
    text = (ROOT / "docs" / "03-eval-plan.md").read_text()
    section = text.split("## 2. Gates per milestone", 1)[1].splitlines()
    first = next(i for i, line in enumerate(section) if line.startswith("|"))
    rest = section[first:]
    rows = rest[: next((i for i, line in enumerate(rest) if not line.startswith("|")), len(rest))]
    header = [cell.strip() for cell in rows[0].strip("|").split("|")]
    id_col, gate_col = header.index("ID"), header.index("Gate")
    cells: dict[str, str] = {}
    for row in rows[2:]:
        parts = row.strip("|").split("|")
        cell = re.sub(r"\*\*.*?\*\*", "", parts[gate_col])
        for part in parts[id_col].split("<br>"):
            cells[part.strip().strip("`")] = cell
    return cells


def _scaled(number: str, unit: str | None) -> float:
    return float(number) * _SCALE.get(unit or "", 1.0)


def test_docs03_thresholds_match_the_register() -> None:
    """Every numeric register threshold appears in its docs/03 §2 row with the same comparator."""
    cells = _doc_gate_cells()
    not_comparable: list[str] = []
    for gate in load_register(ROOT / "configs" / "gates.yaml"):
        if isinstance(gate.threshold, bool) or not isinstance(gate.threshold, float):
            not_comparable.append(gate.id)  # boolean, list or threshold_key: no number in the register
            continue
        cell = cells[gate.id]
        if gate.id in NUMBER_ONLY:
            assert NUMBER_ONLY[gate.id] in cell, gate.id
            numbers = [_scaled(n, u) for n, u in _NUMBER.findall(cell)]
            assert any(math.isclose(n, gate.threshold) for n in numbers), (gate.id, gate.threshold, numbers)
            continue
        pairs = [(_OPERATORS[op], _scaled(n, u)) for op, n, u in _PAIR.findall(cell)]
        assert any(op == gate.comparator and math.isclose(n, gate.threshold) for op, n in pairs), (
            gate.id, gate.comparator, gate.threshold, pairs
        )  # fmt: skip
    assert sorted(not_comparable) == [
        "M0.check_green", "M0.smoke_ok", "M1.ply_opens", "M1.resume_steps", "M2.mjcf_settles",
        "M3.determinism", "M3.silhouette_alignment", "M4.blocked_motion", "M5.lpips",
        "M6.report_regenerated", "S3.determinism", "S3.source_unchanged",
    ]  # fmt: skip
