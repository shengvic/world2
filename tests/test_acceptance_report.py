"""Evidence maps, the acceptance report and the `world2 acceptance` command (S1-A1, A3, A4, A5)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml
from typer.testing import CliRunner

from world2.cli import app
from world2.eval import acceptance_report as ar
from world2.eval.gates import (
    EvidenceRef,
    GateRegisterError,
    accepted_adrs,
    check_exceptions,
    load_exceptions,
    load_register,
    sha256_file,
)

ROOT = Path(__file__).resolve().parents[1]
_REAL_GIT_STATE = ar.git_state  # captured before the autouse fixture replaces it
CLEAN = {"commit": "abc123", "when": "2026-11-16T00:00:00+00:00", "dirty": False}
DIRTY = {**CLEAN, "dirty": True}

DECISIONS = """# Decisions

## ADR-023 — Shared-prefix resume protocol (accepted, 2026-11-14)
## ADR-021 — PRD (proposed, 2026-11-13)
"""


def _gate(gate_id: str, scope: str, source: str, key: str, **extra: Any) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "id": gate_id,
        "milestone": gate_id.split(".")[0],
        "text": gate_id,
        "scope": scope,
        "comparator": ">=",
        "threshold": 0.8,
        "binding": True,
        "evidence": {"source": source, "key": key},
    }
    entry.update(extra)
    return entry


REGISTER: list[dict[str, Any]] = [
    _gate("M2.simroom_recovery", "synthetic", "synthetic_acceptance", "gates.object_recovery.value",
          requires_stage="proxy"),
    _gate("M1.colmap_position", "synthetic", "synthetic_acceptance", "gates.camera_pose.details.translation_m",
          requires_stage="synthetic_pose", comparator="<", threshold=0.02),
    _gate("M1.psnr", "scene", "recon_metrics", "psnr", requires_stage="recon", threshold=24.0),
    _gate("M5.lpips", "scene", "refiner_eval", "lpips_refined", requires_stage="refiner_eval", comparator="<"),
    _gate("M0.check_green", "repo", "check_results", "all_green", comparator="==", threshold=True),
    _gate("M4.latent_gain", "scene", "jepa_metrics", "improvement_at_h4", requires_stage="jepa_train",
          threshold=0.3, learned_model=True),
    _gate("M4.blocked_auroc", "scene", "jepa_metrics", "blocked_auroc", requires_stage="jepa_train",
          binding=False, learned_model=True),
    _gate("M1.ply_opens", "scene", "attestations", "M1.ply_opens", requires_stage="recon", comparator="==",
          threshold=True),
]  # fmt: skip
REGISTER[3].pop("threshold")
REGISTER[3]["threshold_key"] = "lpips_proxy"


def _write(path: Path, data: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".json":
        path.write_text(json.dumps(data))
    else:
        path.write_text(yaml.safe_dump(data, sort_keys=False))
    return path


def _source(path: str, **extra: Any) -> dict[str, Any]:
    return {"path": path, "base": "evidence", "kernel": None, "split_key": None, "split": None, **extra}


SIM_MAP: dict[str, Any] = {
    "scene": "simroom",
    "kind": "synthetic",
    "stages": ["proxy"],
    "synthetic": None,
    "sources": {"synthetic_acceptance": _source("validation/synthetic-acceptance.json")},
}
ROOM_MAP: dict[str, Any] = {
    "scene": "room",
    "kind": "real",
    "stages": ["recon", "jepa_train"],
    "synthetic": "simroom",
    "sources": {
        "recon_metrics": _source("kaggle/recon/room/metrics.json", kernel="owner/recon v3"),
        "jepa_metrics": _source("kaggle/jepa_train/room/metrics.json", split_key="split"),
        "check_results": _source("validation/check.json"),
    },
}


@pytest.fixture
def setup(tmp_path: Path) -> dict[str, Path]:
    """A register, exceptions, decisions, attestations, two maps and an evidence root that passes."""
    configs = tmp_path / "configs"
    paths = {
        "register": _write(configs / "gates.yaml", REGISTER),
        "exceptions": _write(configs / "gate_exceptions.yaml", []),
        "attestations": _write(configs / "attestations.yaml", []),
        "simroom": _write(configs / "evidence" / "simroom.yaml", SIM_MAP),
        "room": _write(configs / "evidence" / "room.yaml", ROOM_MAP),
        "evidence": tmp_path / "out",
        "out": tmp_path / "out" / "acceptance",
        "docs": tmp_path / "docs" / "results",
        "repo": tmp_path,
    }
    paths["decisions"] = tmp_path / "memory" / "DECISIONS.md"
    paths["decisions"].parent.mkdir()
    paths["decisions"].write_text(DECISIONS)
    ev = paths["evidence"]
    _write(ev / "validation" / "synthetic-acceptance.json", {"gates": {"object_recovery": {"value": 0.875}}})
    _write(ev / "kaggle" / "recon" / "room" / "metrics.json", {"psnr": 31.9})
    _write(ev / "kaggle" / "jepa_train" / "room" / "metrics.json",
           {"improvement_at_h4": 0.35, "blocked_auroc": 0.24, "split": "rollout"})  # fmt: skip
    _write(ev / "validation" / "check.json", {"all_green": True})
    return paths


def _context(setup: dict[str, Path]) -> ar.Context:
    return ar.Context(
        evidence_root=setup["evidence"],
        repo_root=setup["repo"],
        attestations=ar.load_attestations(setup["attestations"]),
        attestations_path="configs/attestations.yaml",
    )


def _report(setup: dict[str, Path], scene: str = "room", **ctx: Any) -> dict[str, Any]:
    gates = load_register(setup["register"])
    emap = ar.load_evidence_map(setup[scene])
    reference = ar.load_evidence_map(setup["simroom"]) if emap.kind == "real" else None
    context = _context(setup)
    if ctx:
        context = ar.Context(**{**context.__dict__, **ctx})
    return ar.build_report(gates, [], emap, context, reference=reference, generated=CLEAN)


def _by_id(report: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {g["id"]: g for g in report["gates"]}


def _invoke(setup: dict[str, Path], scene: str, *extra: str) -> Any:
    args = [
        "acceptance", "--scene", scene,
        "--evidence-root", str(setup["evidence"]),
        "--out", str(setup["out"]),
        "--evidence-map", str(setup[scene]),
        "--docs-out", str(setup["docs"]),
        "--register", str(setup["register"]),
        "--exceptions", str(setup["exceptions"]),
        "--decisions", str(setup["decisions"]),
        "--attestations", str(setup["attestations"]),
        "--repo-root", str(setup["repo"]),
        *extra,
    ]  # fmt: skip
    return CliRunner().invoke(app, args)


@pytest.fixture(autouse=True)
def _clean_tree(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ar, "git_state", lambda repo_root: dict(CLEAN))


# --- value selection and reducers -----------------------------------------------------------------

DATA = {
    "a": {"b": 1.5},
    "runs": {"full": {"steps": 7000, "status": "done"}, "resumed": {"steps": 7000, "status": "done"}},
    "views": [{"m": 0.01}, {"m": 0.03}, {"m": 0.02}],
    "flags": {"x": "done", "y": "partial", "z": "done"},
}


def test_plain_dotted_key() -> None:
    assert ar.read_value(DATA, EvidenceRef("s", "a.b")) == 1.5
    with pytest.raises(LookupError, match=r"a.c"):
        ar.read_value(DATA, EvidenceRef("s", "a.c"))


def test_star_key_with_max_over_a_list() -> None:
    assert ar.read_value(DATA, EvidenceRef("s", "views.*.m", reduce="max")) == 0.03
    with pytest.raises(LookupError):
        ar.read_value({"views": [{"m": 0.01}, {}]}, EvidenceRef("s", "views.*.m", reduce="max"))
    with pytest.raises(LookupError, match="number"):
        ar.read_value({"views": [{"m": "x"}]}, EvidenceRef("s", "views.*.m", reduce="max"))
    with pytest.raises(LookupError):
        ar.read_value({"views": []}, EvidenceRef("s", "views.*.m", reduce="max"))


def test_keys_with_all_equal() -> None:
    ref = EvidenceRef("s", keys=("runs.full.steps", "runs.resumed.steps"), reduce="all_equal")
    assert ar.read_value(DATA, ref) is True
    data = {"runs": {"full": {"steps": 7000}, "resumed": {"steps": 6999}}}
    assert ar.read_value(data, ref) is False
    with pytest.raises(LookupError, match=r"runs.resumed.steps"):
        ar.read_value({"runs": {"full": {"steps": 7000}}}, ref)


def test_star_key_over_a_mapping_with_distinct() -> None:
    assert ar.read_value(DATA, EvidenceRef("s", "flags.*", reduce="distinct")) == ["done", "partial"]
    assert ar.read_value(DATA, EvidenceRef("s", "runs.*.status", reduce="distinct")) == ["done"]
    with pytest.raises(LookupError):
        ar.read_value({"flags": {"x": None}}, EvidenceRef("s", "flags.*", reduce="distinct"))


def test_numeric_segment_indexes_a_list() -> None:
    data = {"attempts": [{"tag": "primary", "peak_gb": 3.3}, {"tag": "fallback", "peak_gb": 2.0}], "n": 5}
    assert ar.read_value(data, EvidenceRef("s", "attempts.0.peak_gb")) == 3.3
    assert ar.read_value(data, EvidenceRef("s", "attempts.1.tag")) == "fallback"
    for key in ("attempts.2.peak_gb", "n.0", "attempts.x.peak_gb"):  # out of range, not a list, not an index
        with pytest.raises(LookupError, match="absent"):
            ar.read_value(data, EvidenceRef("s", key))
    with pytest.raises(LookupError, match="absent"):
        ar.read_value({"attempts": []}, EvidenceRef("s", "attempts.0.peak_gb"))
    assert ar.read_value(data, EvidenceRef("s", "attempts.*.peak_gb", reduce="max")) == 3.3  # '*' unchanged


def test_threshold_key_is_read_from_the_same_source(setup: dict[str, Path]) -> None:
    room = {**ROOM_MAP, "stages": ["refiner_eval"],
            "sources": {"refiner_eval": _source("kaggle/refiner_eval/room/metrics.json")}}  # fmt: skip
    _write(setup["room"], room)
    metrics = setup["evidence"] / "kaggle" / "refiner_eval" / "room" / "metrics.json"
    _write(metrics, {"lpips_refined": 0.36, "lpips_proxy": 0.79})
    lpips = _by_id(_report(setup))["M5.lpips"]
    assert lpips["status"] == "pass"
    assert lpips["default"]["threshold"] == 0.79
    assert lpips["default"]["threshold_key"] == "lpips_proxy"
    _write(metrics, {"lpips_refined": 0.36})
    lpips = _by_id(_report(setup))["M5.lpips"]
    assert lpips["status"] == "pending"
    assert "lpips_proxy" in lpips["default"]["reason"]


# --- evidence maps --------------------------------------------------------------------------------


def test_missing_source_file_or_key_is_pending_with_the_reason(setup: dict[str, Path]) -> None:
    _write(
        setup["room"], {**ROOM_MAP, "sources": {k: v for k, v in ROOM_MAP["sources"].items() if k != "recon_metrics"}}
    )
    assert "recon_metrics" in _by_id(_report(setup))["M1.psnr"]["default"]["reason"]
    _write(setup["room"], ROOM_MAP)
    _write(setup["evidence"] / "kaggle" / "recon" / "room" / "metrics.json", {"ssim": 0.9})
    psnr = _by_id(_report(setup))["M1.psnr"]
    assert psnr["status"] == "pending" and "psnr" in psnr["default"]["reason"]
    assert psnr["default"]["evidence"]["sha256"] is not None
    (setup["evidence"] / "kaggle" / "recon" / "room" / "metrics.json").write_text("{not json")
    assert "unreadable" in _by_id(_report(setup))["M1.psnr"]["default"]["reason"]
    (setup["evidence"] / "kaggle" / "recon" / "room" / "metrics.json").unlink()
    psnr = _by_id(_report(setup))["M1.psnr"]
    assert psnr["status"] == "pending" and "missing" in psnr["default"]["reason"]


def test_evidence_record_keeps_source_and_kernel(setup: dict[str, Path]) -> None:
    psnr = _by_id(_report(setup))["M1.psnr"]
    metrics = setup["evidence"] / "kaggle" / "recon" / "room" / "metrics.json"
    assert psnr["status"] == "pass"
    assert psnr["default"]["evidence"] == {
        "path": "kaggle/recon/room/metrics.json",
        "sha256": sha256_file(metrics),
        "key": "psnr",
        "source": "recon_metrics",
        "kernel": "owner/recon v3",
    }


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"kind": "other"}, "kind"),
        ({"stages": "proxy"}, "stages"),
        ({"sources": {"s": _source("../outside.json")}}, r"\.\."),
        ({"sources": {"s": _source("/abs/file.json")}}, "relative"),
        ({"sources": {"s": _source("a.json", base="home")}}, "base"),
        ({"sources": {"s": _source("a.json", split="random")}}, "split"),
        ({"sources": {"s": {"path": "a.json", "extra": 1}}}, "unknown field"),
        ({"sources": {"attestations": _source("a.json")}}, "attestations"),
        ({"overrides": {"M1.psnr": {"source": "s"}}}, "key"),
        ({"synthetic": None}, "synthetic"),
        ({"surprise": 1}, "unknown field"),
    ],
)
def test_malformed_evidence_map_is_a_configuration_error(tmp_path: Path, change: dict[str, Any], match: str) -> None:
    path = _write(tmp_path / "room.yaml", {**ROOM_MAP, **change})
    with pytest.raises(GateRegisterError, match=match):
        ar.load_evidence_map(path)


def test_missing_evidence_map_names_the_path(tmp_path: Path) -> None:
    with pytest.raises(GateRegisterError, match=r"nope.yaml"):
        ar.load_evidence_map(tmp_path / "nope.yaml")


def test_override_replaces_the_register_reference(setup: dict[str, Path]) -> None:
    room = {**ROOM_MAP, "overrides": {"M4.latent_gain": {"source": "clean_eval", "key": "held_out.gain"}}}
    room["sources"] = {**ROOM_MAP["sources"], "clean_eval": _source("kaggle/clean/metrics.json")}
    _write(setup["room"], room)
    _write(setup["evidence"] / "kaggle" / "clean" / "metrics.json", {"held_out": {"gain": 0.25}})
    gain = _by_id(_report(setup))["M4.latent_gain"]
    assert gain["status"] == "fail"
    assert gain["default"]["evidence"]["key"] == "held_out.gain"
    assert gain["default"]["evidence"]["source"] == "clean_eval"


def test_override_may_move_the_threshold_key(setup: dict[str, Path]) -> None:
    """A repo results file nests each stage's metrics, so the threshold key moves with the evidence key."""
    room = json.loads(json.dumps(ROOM_MAP))
    room["stages"].append("refiner_eval")
    room["sources"]["results"] = _source("results/room.json", base="repo")
    room["overrides"] = {"M5.lpips": {"source": "results", "key": "stages.refiner_eval.lpips_refined",
                                      "threshold_key": "stages.refiner_eval.lpips_proxy"}}  # fmt: skip
    _write(setup["room"], room)
    _write(setup["repo"] / "results" / "room.json",
           {"lpips_proxy": 0.1, "stages": {"refiner_eval": {"lpips_refined": 0.36, "lpips_proxy": 0.79}}})  # fmt: skip
    lpips = _by_id(_report(setup))["M5.lpips"]
    assert lpips["status"] == "pass", lpips
    assert lpips["default"]["value"] == 0.36 and lpips["default"]["threshold"] == 0.79
    assert lpips["default"]["threshold_key"] == "stages.refiner_eval.lpips_proxy"
    assert ar.load_evidence_map(setup["room"]).threshold_keys == {"M5.lpips": "stages.refiner_eval.lpips_proxy"}


def test_threshold_key_override_on_a_gate_with_a_fixed_threshold_is_a_configuration_error(
    setup: dict[str, Path],
) -> None:
    room = {**ROOM_MAP, "overrides": {"M1.psnr": {"source": "recon_metrics", "key": "psnr", "threshold_key": "x"}}}
    _write(setup["room"], room)
    with pytest.raises(GateRegisterError, match=r"M1.psnr.*threshold_key"):
        _report(setup)
    room["overrides"]["M1.psnr"]["threshold_key"] = "a.*"
    _write(setup["room"], room)
    with pytest.raises(GateRegisterError, match="threshold_key"):
        ar.load_evidence_map(setup["room"])


# --- split -----------------------------------------------------------------------------------------


def test_split_from_split_key_declared_and_unknown(setup: dict[str, Path]) -> None:
    gain = _by_id(_report(setup))["M4.latent_gain"]
    assert gain["split"] == "rollout" and "split_declared" not in gain

    room = json.loads(json.dumps(ROOM_MAP))
    room["sources"]["jepa_metrics"].update(split_key=None, split="window")
    _write(setup["room"], room)
    gain = _by_id(_report(setup))["M4.latent_gain"]
    assert gain["split"] == "legacy" and gain["split_declared"] is True

    room["sources"]["jepa_metrics"].update(split=None)
    _write(setup["room"], room)
    assert _by_id(_report(setup))["M4.latent_gain"]["split"] == "unknown"

    room["sources"]["jepa_metrics"].update(split_key="split", split="window")
    _write(setup["room"], room)
    _write(setup["evidence"] / "kaggle" / "jepa_train" / "room" / "metrics.json",
           {"improvement_at_h4": 0.35, "blocked_auroc": 0.24})  # fmt: skip
    gain = _by_id(_report(setup))["M4.latent_gain"]
    assert gain["split"] == "legacy" and gain["split_declared"] is True  # file predates the split record


# --- scope rules -----------------------------------------------------------------------------------


def test_synthetic_profile_evaluates_only_synthetic_gates_of_its_stages(setup: dict[str, Path]) -> None:
    report = _report(setup, scene="simroom")
    assert [g["id"] for g in report["gates"]] == ["M2.simroom_recovery"]
    assert report["status"] == "pass"
    reasons = {n["id"]: n["reason"] for n in report["not_in_scope"]}
    assert "synthetic_pose" in reasons["M1.colmap_position"]
    assert "real-scene" in reasons["M1.psnr"]
    assert "real-scene" in reasons["M0.check_green"]
    assert report["counts"] == {"pass": 1, "fail": 0, "pending": 0, "exception": 0}


def test_real_scene_report_scope_and_reference(setup: dict[str, Path]) -> None:
    report = _report(setup)
    gates = _by_id(report)
    reasons = {n["id"]: n["reason"] for n in report["not_in_scope"]}
    assert reasons["M5.lpips"] == "scene declares no refiner_eval stage"
    assert "simroom" in reasons["M1.colmap_position"] and "synthetic_pose" in reasons["M1.colmap_position"]
    assert gates["M2.simroom_recovery"]["reference"] == "simroom"
    assert gates["M2.simroom_recovery"]["status"] == "pass"
    assert "reference" not in gates["M1.psnr"]
    assert gates["M0.check_green"]["status"] == "pass"  # repo gate from this map's sources
    assert gates["M4.blocked_auroc"]["binding"] is False and gates["M4.blocked_auroc"]["status"] == "fail"
    assert gates["M1.ply_opens"]["status"] == "pending"
    # binding gates only: psnr, recovery, check, latent_gain pass; ply_opens pending
    assert report["counts"] == {"pass": 4, "fail": 0, "pending": 1, "exception": 0}
    assert report["status"] == "pending"


def test_by_reference_synthetic_gate_counts_toward_the_status(setup: dict[str, Path]) -> None:
    _write(
        setup["evidence"] / "validation" / "synthetic-acceptance.json", {"gates": {"object_recovery": {"value": 0.5}}}
    )
    report = _report(setup)
    assert _by_id(report)["M2.simroom_recovery"]["status"] == "fail"
    assert report["status"] == "fail"


# --- attestations ----------------------------------------------------------------------------------


def _attest(setup: dict[str, Path], **entry: Any) -> None:
    base = {"gate": "M1.ply_opens", "scene": "room", "who": "owner", "when": "2026-11-16",
            "source": None, "sha256": None, "note": "opened in SuperSplat"}  # fmt: skip
    _write(setup["attestations"], [{**base, **entry}])


def test_attestation_without_an_entry_is_pending(setup: dict[str, Path]) -> None:
    _attest(setup, scene="garden")
    ply = _by_id(_report(setup))["M1.ply_opens"]
    assert ply["status"] == "pending" and "attestation" in ply["default"]["reason"]


def test_matching_attestation_passes_with_its_record(setup: dict[str, Path]) -> None:
    metrics = setup["evidence"] / "kaggle" / "recon" / "room" / "metrics.json"
    _attest(setup, source="recon_metrics", sha256=sha256_file(metrics))
    ply = _by_id(_report(setup))["M1.ply_opens"]
    assert ply["status"] == "pass"
    evidence = ply["default"]["evidence"]
    assert evidence["path"] == "configs/attestations.yaml" and evidence["base"] == "repo"
    assert evidence["sha256"] == sha256_file(setup["attestations"])
    assert evidence["who"] == "owner" and evidence["when"] == "2026-11-16"
    assert evidence["attested_sha256"] == sha256_file(metrics)


def test_attested_file_changed_is_pending(setup: dict[str, Path]) -> None:
    _attest(setup, source="recon_metrics", sha256="0" * 64)
    ply = _by_id(_report(setup))["M1.ply_opens"]
    assert ply["status"] == "pending" and ply["default"]["reason"] == "attested file changed"


def test_attestation_naming_a_source_outside_the_map_is_pending(setup: dict[str, Path]) -> None:
    _attest(setup, source="recon_ply", sha256="0" * 64)
    ply = _by_id(_report(setup))["M1.ply_opens"]
    assert ply["status"] == "pending"
    assert "recon_ply" in ply["default"]["reason"] and "evidence map" in ply["default"]["reason"]


def test_attestation_whose_file_is_absent_is_pending(setup: dict[str, Path]) -> None:
    metrics = setup["evidence"] / "kaggle" / "recon" / "room" / "metrics.json"
    _attest(setup, source="recon_metrics", sha256=sha256_file(metrics))
    metrics.unlink()
    ply = _by_id(_report(setup))["M1.ply_opens"]
    assert ply["status"] == "pending"
    assert "kaggle/recon/room/metrics.json" in ply["default"]["reason"] and "missing" in ply["default"]["reason"]


def test_malformed_attestation_is_a_configuration_error(tmp_path: Path) -> None:
    path = _write(tmp_path / "attestations.yaml", [{"gate": "M1.ply_opens", "scene": "room"}])
    with pytest.raises(GateRegisterError, match="who"):
        ar.load_attestations(path)


# --- the command (S1-A3, S1-A4, S1-A5) ---------------------------------------------------------------


def test_command_writes_report_markdown_and_docs_copy(setup: dict[str, Path]) -> None:
    result = _invoke(setup, "room")
    assert result.exit_code == 2, result.output  # M1.ply_opens has no attestation
    report = json.loads((setup["out"] / "room.json").read_text())
    assert report["schema"] == "world2.acceptance/1"
    assert report["generated"] == CLEAN
    assert (setup["out"] / "room.md").is_file()
    docs_text = (setup["docs"] / "room.acceptance.json").read_text()
    for text in (docs_text, (setup["out"] / "room.json").read_text(), (setup["out"] / "room.md").read_text()):
        assert str(setup["repo"]) not in text
    docs = json.loads(docs_text)
    for gate in docs["gates"]:
        evidence = gate["default"]["evidence"]
        assert "path" not in evidence
        assert {"sha256", "source"} <= evidence.keys()
    assert _by_id(docs)["M1.psnr"]["default"]["evidence"]["kernel"] == "owner/recon v3"


def test_s1_a3_deleted_evidence_is_pending_and_failing_value_fails(setup: dict[str, Path]) -> None:
    _write(
        setup["evidence"] / "validation" / "synthetic-acceptance.json", {"gates": {"object_recovery": {"value": 0.9}}}
    )
    assert _invoke(setup, "simroom", "--no-docs").exit_code == 0
    (setup["evidence"] / "validation" / "synthetic-acceptance.json").unlink()
    result = _invoke(setup, "simroom", "--no-docs")
    assert result.exit_code == 2, result.output
    report = json.loads((setup["out"] / "simroom.json").read_text())
    assert report["status"] == "pending" and _by_id(report)["M2.simroom_recovery"]["status"] == "pending"
    _write(
        setup["evidence"] / "validation" / "synthetic-acceptance.json", {"gates": {"object_recovery": {"value": 0.5}}}
    )
    result = _invoke(setup, "simroom", "--no-docs")
    assert result.exit_code == 1, result.output
    assert json.loads((setup["out"] / "simroom.json").read_text())["status"] == "fail"
    assert not setup["docs"].exists()


def _no_output(setup: dict[str, Path]) -> bool:
    return not setup["out"].exists() and not setup["docs"].exists()


@pytest.mark.parametrize("adr", ["ADR-021", "ADR-099"], ids=["not-accepted", "missing"])
def test_s1_a4_exception_without_an_accepted_adr_exits_3_and_writes_nothing(setup: dict[str, Path], adr: str) -> None:
    exception = {"gate": "M1.psnr", "adr": adr, "protocol": "p", "comparator": ">=", "threshold": 24.0,
                 "evidence": {"source": "recon_metrics", "key": "psnr"}}  # fmt: skip
    _write(setup["exceptions"], [exception])
    result = _invoke(setup, "room")
    assert result.exit_code == 3
    assert adr in result.output
    assert _no_output(setup)


@pytest.mark.parametrize("target", ["register", "exceptions", "room"])
def test_malformed_configuration_exits_3_and_writes_nothing(setup: dict[str, Path], target: str) -> None:
    setup[target].write_text("- [unbalanced")
    result = _invoke(setup, "room")
    assert result.exit_code == 3, result.output
    assert _no_output(setup)


def test_map_for_another_scene_exits_3(setup: dict[str, Path]) -> None:
    result = CliRunner().invoke(app, [
        "acceptance", "--scene", "garden", "--evidence-map", str(setup["room"]),
        "--evidence-root", str(setup["evidence"]), "--out", str(setup["out"]), "--no-docs",
        "--register", str(setup["register"]), "--exceptions", str(setup["exceptions"]),
        "--decisions", str(setup["decisions"]), "--attestations", str(setup["attestations"]),
    ])  # fmt: skip
    assert result.exit_code == 3 and "room" in result.output
    assert _no_output(setup)


def test_synthetic_reference_that_is_not_synthetic_exits_3(setup: dict[str, Path]) -> None:
    _write(setup["simroom"], {**ROOM_MAP, "scene": "simroom"})
    result = _invoke(setup, "room")
    assert result.exit_code == 3, result.output
    assert "simroom" in result.output and "synthetic" in result.output
    assert _no_output(setup)


@pytest.mark.parametrize("target", ["build_report", "to_markdown", "docs_copy"])
def test_unexpected_error_exits_3_and_leaves_no_report(
    setup: dict[str, Path], monkeypatch: pytest.MonkeyPatch, target: str
) -> None:
    def boom(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("boom in " + target)

    monkeypatch.setattr(ar, target, boom)
    result = _invoke(setup, "room")
    assert result.exit_code == 3, result.output
    assert "boom in " + target in result.output
    assert not (setup["out"] / "room.json").exists() and not (setup["out"] / "room.md").exists()
    assert not (setup["docs"] / "room.acceptance.json").exists()


def test_require_clean(setup: dict[str, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    assert _invoke(setup, "simroom", "--require-clean", "--no-docs").exit_code == 0
    import shutil

    shutil.rmtree(setup["out"])
    monkeypatch.setattr(ar, "git_state", lambda repo_root: dict(DIRTY))
    result = _invoke(setup, "simroom", "--require-clean")
    assert result.exit_code == 3 and "dirty" in result.output
    assert _no_output(setup)
    assert _invoke(setup, "simroom", "--no-docs").exit_code == 0
    assert json.loads((setup["out"] / "simroom.json").read_text())["generated"]["dirty"] is True


def test_s1_a5_verify_names_the_gate_whose_file_changed(setup: dict[str, Path]) -> None:
    assert _invoke(setup, "room", "--no-docs").exit_code == 2
    before = (setup["out"] / "room.json").read_text()
    result = _invoke(setup, "room", "--verify")
    assert result.exit_code == 0, result.output
    _write(setup["evidence"] / "kaggle" / "recon" / "room" / "metrics.json", {"psnr": 20.0})
    (setup["evidence"] / "validation" / "check.json").unlink()
    result = _invoke(setup, "room", "--verify")
    assert result.exit_code == 1
    assert "M1.psnr" in result.output and "changed" in result.output
    assert "M0.check_green" in result.output and "missing" in result.output
    assert "M2.simroom_recovery" not in result.output
    assert (setup["out"] / "room.json").read_text() == before  # --verify writes nothing
    assert not setup["docs"].exists()


def test_verify_without_a_report_exits_3(setup: dict[str, Path]) -> None:
    result = _invoke(setup, "room", "--verify")
    assert result.exit_code == 3 and "room.json" in result.output


# --- SimRoom e2e (S1-A1) and the committed maps ----------------------------------------------------


def test_committed_maps_and_attestations_load() -> None:
    gates = load_register(ROOT / "configs" / "gates.yaml")
    ids = {g.id for g in gates}
    load_exceptions(ROOT / "configs" / "gate_exceptions.yaml", gates)
    maps = ROOT / "configs" / "evidence"
    for attestation in ar.load_attestations(ROOT / "configs" / "attestations.yaml"):
        assert isinstance(attestation, ar.Attestation)
        assert attestation.gate in ids and (maps / f"{attestation.scene}.yaml").is_file(), attestation
    full = ar.load_evidence_map(ROOT / "configs" / "evidence" / "simroom.yaml", ids)
    e2e = ar.load_evidence_map(ROOT / "configs" / "evidence" / "simroom.e2e.yaml", ids)
    assert full.scene == e2e.scene == "simroom"
    assert full.kind == e2e.kind == "synthetic"
    assert set(full.stages) == {"proxy", "synthetic_pose", "synthetic_dense_alignment"}
    assert e2e.stages == ("proxy",)
    assert full.sources["synthetic_acceptance"].path == "validation/synthetic-acceptance.json"
    dense = full.sources["synthetic_dense_alignment"]  # the run of the committed dense profile (ADR-024)
    assert dense.base == "evidence" and dense.kernel == "shengruan/world2-synthetic-dense-alignment-simroom"
    assert dense.path.endswith("artifacts/synthetic_dense_alignment/simroom/metrics.json")


@pytest.mark.parametrize("scene", ["mipnerf360_room", "mipnerf360_garden"])
def test_committed_real_maps_name_only_known_gates_and_sources(scene: str) -> None:
    gates = load_register(ROOT / "configs" / "gates.yaml")
    ids = {g.id for g in gates}
    emap = ar.load_evidence_map(ROOT / "configs" / "evidence" / f"{scene}.yaml", ids)
    assert emap.scene == scene and emap.kind == "real" and emap.synthetic == "simroom"
    assert set(emap.overrides) <= ids
    for gate_id, ref in emap.overrides.items():
        assert ref.source in emap.sources, gate_id
    for source in emap.sources.values():
        assert not Path(source.path).is_absolute() and source.base in {"evidence", "repo"}
        if source.base == "repo":
            assert (ROOT / source.path).is_file(), source.path
    room = {"M5.lpips": "stages.refiner_eval.lpips_proxy"}
    assert emap.threshold_keys == (room if scene == "mipnerf360_room" else {})
    # build_report checks the threshold_key overrides against the register; it raises on a fixed threshold
    context = ar.Context(evidence_root=Path("/nonexistent"), repo_root=ROOT, attestations=[], attestations_path="a")
    ar.build_report(gates, [], emap, context, generated=CLEAN)


def test_committed_exceptions_rest_on_accepted_adrs() -> None:
    gates = load_register(ROOT / "configs" / "gates.yaml")
    exceptions = load_exceptions(ROOT / "configs" / "gate_exceptions.yaml", gates)
    check_exceptions(exceptions, accepted_adrs(ROOT / "memory" / "DECISIONS.md"))
    assert [(e.gate, e.adr, e.protocol, e.profile) for e in exceptions] == [
        ("M1.resume_psnr", "ADR-023", "shared-prefix", None),
        ("M3.depth_alignment", "ADR-024", "dense-profile", "configs/validation/synthetic-dense.yaml"),
    ]


def _committed_report(tmp_path: Path, scene: str, files: dict[str, Any], prefix: str) -> dict[str, dict[str, Any]]:
    """The committed map of `scene` and the committed exceptions over fixture evidence, for gates `prefix*`."""
    evidence = tmp_path / "out"
    for rel, data in files.items():
        _write(evidence / rel, data)
    register = load_register(ROOT / "configs" / "gates.yaml")
    gates = [g for g in register if g.id.startswith(prefix)]
    exceptions = load_exceptions(ROOT / "configs" / "gate_exceptions.yaml", register)
    emap = ar.load_evidence_map(ROOT / "configs" / "evidence" / f"{scene}.yaml", {g.id for g in register})
    context = ar.Context(evidence_root=evidence, repo_root=ROOT, attestations=[], attestations_path="a.yaml")
    return _by_id(ar.build_report(gates, exceptions, emap, context, generated=CLEAN))


# Shaped like out/validation/gpu-diagnostic-audit.json; fixture numbers, not the evidence of any run.
AUDIT: dict[str, Any] = {
    "shared_prefix_sha256_verified": "c" * 64,
    "same_eval_cameras_and_configs": True,
    "steps_all": 7000,
    "restore_state_reports": {"resume-a": {"exact": True}, "resume-b": {"exact": True}},
    "paired_psnr_differences_db": {"full_vs_resume-a": 0.0108, "full_vs_resume-b": 0.0746,
                                   "resume-a_vs_resume-b": 0.0639},
}  # fmt: skip
RESUME_METRICS = {
    "validation/remaining-gpu-results/artifacts/validation/mipnerf360_room/metrics.json":
        {"resume": {"full_steps": 7000, "resumed_steps": 7000, "noop_steps": 7000, "psnr_delta_db": 0.1535}},
}  # fmt: skip


def test_room_resume_psnr_is_an_exception_that_keeps_the_default(tmp_path: Path) -> None:
    gates = _committed_report(tmp_path, "mipnerf360_room", {
        **RESUME_METRICS, "validation/gpu-diagnostic-audit.json": AUDIT,
    }, "M1.resume_")  # fmt: skip
    resume = gates["M1.resume_psnr"]
    assert resume["status"] == "exception"
    assert resume["default"]["value"] == 0.1535 and resume["default"]["passes"] is False
    assert resume["default"]["threshold"] == 0.1
    assert resume["exception"]["value"] == 0.0746 and resume["exception"]["adr"] == "ADR-023"
    conditions = resume["exception"]["conditions"]
    assert len(conditions) == 5 and all(c["passes"] is True for c in conditions)
    assert all(c["evidence"]["path"] == "validation/gpu-diagnostic-audit.json" for c in conditions)
    assert gates["M1.resume_steps"]["status"] == "pass"


def _audit_with(path: str, value: Any) -> dict[str, Any]:
    audit = json.loads(json.dumps(AUDIT))
    *parents, last = path.split(".")
    node = audit
    for part in parents:
        node = node[part]
    if value is None:
        del node[last]
    else:
        node[last] = value
    return audit


@pytest.mark.parametrize(
    ("path", "value"),
    [
        ("restore_state_reports.resume-a.exact", False),
        ("restore_state_reports.resume-b.exact", None),
        ("shared_prefix_sha256_verified", "yes"),
        ("steps_all", 1500),
        ("same_eval_cameras_and_configs", False),
        ("paired_psnr_differences_db.full_vs_resume-b", None),
    ],
)
def test_resume_exception_needs_every_condition_of_adr_023(tmp_path: Path, path: str, value: Any) -> None:
    """A5: a condition of the protocol not shown in the evidence leaves the gate pending, never exception."""
    gates = _committed_report(tmp_path, "mipnerf360_room", {
        **RESUME_METRICS, "validation/gpu-diagnostic-audit.json": _audit_with(path, value),
    }, "M1.resume_psnr")  # fmt: skip
    resume = gates["M1.resume_psnr"]
    assert resume["status"] == "pending", resume
    assert resume["exception"]["passes"] is None
    if path.startswith("paired"):
        assert "full_vs_resume-b" in resume["exception"]["reason"]
    else:
        assert resume["exception"]["reason"].startswith("condition not shown")


@pytest.mark.parametrize(("trained_split", "label"), [("window", "legacy"), ("rollout", "rollout")])
def test_garden_learned_gates_read_their_split_from_the_evidence_file(
    tmp_path: Path, trained_split: str, label: str
) -> None:
    plan = (
        "reliability/results/garden/artifacts/reliability/garden/artifacts/jepa_plan_eval/"
        "mipnerf360_garden/metrics.json"
    )
    metrics = {"pose_err_m": 0.028, "success_rate": 1.0, "held_out": {"trained_split": trained_split}}
    files = {plan: {**metrics, "planning": {"n_goals": 20}}}  # M4.planning is judged on 20 completed goals
    gates = _committed_report(tmp_path, "mipnerf360_garden", files, "M4.p")
    assert set(gates) == {"M4.pose_error", "M4.planning"}
    for gate in gates.values():
        assert gate["status"] == "pass" and gate["split"] == label, gate["id"]
        assert not gate.get("split_declared"), gate["id"]  # read from the file, not declared by the map


def test_simroom_e2e_report_on_a_fixture_evidence_root_passes(tmp_path: Path) -> None:
    evidence = tmp_path / "e2e"
    _write(evidence / "validation" / "synthetic-acceptance.json",
           {"status": "pending", "gates": {"object_recovery": {"status": "pass", "value": 0.875},
                                           "camera_pose": {"status": "pending"}}})  # fmt: skip
    out = tmp_path / "e2e" / "acceptance"
    result = CliRunner().invoke(app, [
        "acceptance", "--scene", "simroom", "--evidence-map", str(ROOT / "configs" / "evidence" / "simroom.e2e.yaml"),
        "--evidence-root", str(evidence), "--out", str(out), "--no-docs",
    ])  # fmt: skip
    assert result.exit_code == 0, result.output
    report = json.loads((out / "simroom.json").read_text())
    assert report["status"] == "pass"
    assert [g["id"] for g in report["gates"]] == ["M2.simroom_recovery"]
    assert {n["id"] for n in report["not_in_scope"]} >= {"M1.colmap_position", "M3.depth_alignment", "M1.psnr"}


def test_full_simroom_map_leaves_depth_alignment_pending(tmp_path: Path) -> None:
    evidence = tmp_path / "out"
    _write(evidence / "validation" / "synthetic-acceptance.json",
           {"gates": {"object_recovery": {"value": 0.875},
                      "camera_pose": {"details": {"translation_m": 0.01, "rotation_deg": 0.2}}}})  # fmt: skip
    gates = load_register(ROOT / "configs" / "gates.yaml")
    emap = ar.load_evidence_map(ROOT / "configs" / "evidence" / "simroom.yaml")
    context = ar.Context(
        evidence_root=evidence, repo_root=ROOT, attestations=[], attestations_path="configs/attestations.yaml"
    )
    report = ar.build_report(gates, [], emap, context, generated=CLEAN)
    statuses = {g["id"]: g["status"] for g in report["gates"]}
    assert statuses == {
        "M1.colmap_position": "pass",
        "M1.colmap_rotation": "pass",
        "M2.simroom_recovery": "pass",
        "M3.silhouette_alignment": "pending",
        "M3.depth_alignment": "pending",
    }
    assert report["status"] == "pending"


def test_markdown_lists_every_gate_and_the_out_of_scope_ones(setup: dict[str, Path]) -> None:
    report = _report(setup)
    text = ar.to_markdown(report)
    for gate in report["gates"]:
        assert gate["id"] in text
    for entry in report["not_in_scope"]:
        assert entry["id"] in text
    assert "pending" in text and "abc123" in text


# --- refiner probe gates rest on the primary configuration (fix round 1) --------------------------

# Shaped like src/world2/refiner/probe.py: attempts[0] is the primary configuration; a completed attempt
# carries tag, frames, size, peak_gb and s_per_step; an attempt that ran out of memory carries tag, frames,
# size, status "oom: ..." and peak_gb_at_oom / reserved_gb_at_oom; the top level copies the final attempt.
PROBE_PRIMARY = {
    "frames": 16, "size": 256, "max_gb": 14.0, "max_s_per_step": 8.0, "go": True, "status": "ok",
    "peak_gb": 3.3, "s_per_step": 1.07,
    "attempts": [{"tag": "primary", "frames": 16, "size": 256, "status": "ok", "peak_gb": 3.3, "s_per_step": 1.07}],
}  # fmt: skip
PROBE_FALLBACK = {
    "frames": 16, "size": 256, "max_gb": 14.0, "max_s_per_step": 8.0, "go": False, "status": "ok(fallback)",
    "peak_gb": 9.5, "s_per_step": 4.2,
    "attempts": [
        {"tag": "primary", "frames": 16, "size": 256, "status": "oom: CUDA out of memory",
         "peak_gb_at_oom": 14.6, "reserved_gb_at_oom": 14.9},
        {"tag": "fallback", "frames": 9, "size": 256, "status": "ok", "peak_gb": 9.5, "s_per_step": 4.2},
    ],
}  # fmt: skip


def _probe_report(tmp_path: Path, probe: dict[str, Any]) -> dict[str, dict[str, Any]]:
    evidence = tmp_path / "out"
    _write(evidence / "kaggle" / "refiner_probe" / "probe.json", probe)
    gates = [g for g in load_register(ROOT / "configs" / "gates.yaml") if g.id.startswith("M5.probe_")]
    emap = ar.load_evidence_map(_write(tmp_path / "room.yaml", {
        "scene": "room", "kind": "real", "stages": ["refiner_probe"], "synthetic": "simroom",
        "sources": {"refiner_probe": _source("kaggle/refiner_probe/probe.json")},
    }))  # fmt: skip
    context = ar.Context(evidence_root=evidence, repo_root=tmp_path, attestations=[], attestations_path="a.yaml")
    return _by_id(ar.build_report(gates, [], emap, context, generated=CLEAN))


def test_probe_gates_judge_the_primary_attempt(tmp_path: Path) -> None:
    gates = _probe_report(tmp_path, PROBE_PRIMARY)
    memory, step = gates["M5.probe_memory"], gates["M5.probe_step_time"]
    assert memory["status"] == "pass" and memory["default"]["value"] == 3.3
    assert memory["default"]["evidence"]["key"] == "attempts.0.peak_gb"
    assert step["status"] == "pass" and step["default"]["value"] == 1.07
    assert step["default"]["evidence"]["key"] == "attempts.0.s_per_step"


def test_probe_gates_do_not_pass_on_the_fallback_configuration(tmp_path: Path) -> None:
    gates = _probe_report(tmp_path, PROBE_FALLBACK)
    for gate_id, key in (("M5.probe_memory", "attempts.0.peak_gb"), ("M5.probe_step_time", "attempts.0.s_per_step")):
        result = gates[gate_id]
        assert result["status"] == "pending", result
        assert result["default"]["value"] is None
        assert key in result["default"]["reason"] and "absent" in result["default"]["reason"]


@pytest.mark.parametrize(("statuses", "status"), [(["done", "partial", "done"], "pass"), (["done", "failed"], "fail")])
def test_report_regenerated_accepts_done_and_partial_and_fails_on_failed(
    tmp_path: Path, statuses: list[str], status: str
) -> None:
    repo = tmp_path / "repo"
    _write(repo / "results" / "room.json", {"sources": {f"s{i}": {"status": s} for i, s in enumerate(statuses)}})
    gates = [g for g in load_register(ROOT / "configs" / "gates.yaml") if g.id == "M6.report_regenerated"]
    emap = ar.load_evidence_map(_write(tmp_path / "room.yaml", {
        "scene": "room", "kind": "real", "stages": ["eval"], "synthetic": "simroom",
        "sources": {"eval_report": _source("results/room.json", base="repo")},
    }))  # fmt: skip
    context = ar.Context(evidence_root=tmp_path / "out", repo_root=repo, attestations=[], attestations_path="a.yaml")
    gate = _by_id(ar.build_report(gates, [], emap, context, generated=CLEAN))["M6.report_regenerated"]
    assert gate["status"] == status
    assert gate["default"]["value"] == sorted(set(statuses))


# --- final-review fix wave (A1, A3, A6, A7, A9, A10, A16) -------------------------------------------------


def test_attestation_without_a_file_and_hash_is_pending(setup: dict[str, Path]) -> None:
    """A1: an attestation must name the inspected file and its SHA-256."""
    _attest(setup)
    ply = _by_id(_report(setup))["M1.ply_opens"]
    assert ply["status"] == "pending"
    assert ply["default"]["reason"] == "attestation names no file and SHA-256"


def test_attestation_records_the_attested_file_and_its_hash(setup: dict[str, Path]) -> None:
    metrics = setup["evidence"] / "kaggle" / "recon" / "room" / "metrics.json"
    _attest(setup, source="recon_metrics", sha256=sha256_file(metrics))
    evidence = _by_id(_report(setup))["M1.ply_opens"]["default"]["evidence"]
    assert evidence["attested_source"] == "recon_metrics"
    assert evidence["attested_path"] == "kaggle/recon/room/metrics.json"
    assert evidence["attested_base"] == "evidence"
    assert evidence["attested_sha256"] == sha256_file(metrics)


@pytest.mark.parametrize("sha", ["A" * 64, "g" * 64, "0" * 63])
def test_attestation_with_a_malformed_hash_is_a_configuration_error(tmp_path: Path, sha: str) -> None:
    entry = {"gate": "M1.ply_opens", "scene": "room", "who": "o", "when": "2026-11-16", "source": "s", "sha256": sha}
    with pytest.raises(GateRegisterError, match="sha256"):
        ar.load_attestations(_write(tmp_path / "attestations.yaml", [entry]))


@pytest.mark.parametrize(("field", "value"), [("gate", "M9.unknown"), ("scene", "nowhere")])
def test_attestation_for_an_unknown_gate_or_scene_exits_3(setup: dict[str, Path], field: str, value: str) -> None:
    """A3: an attestation's gate must be in the register and its scene must have an evidence map."""
    metrics = setup["evidence"] / "kaggle" / "recon" / "room" / "metrics.json"
    _attest(setup, source="recon_metrics", sha256=sha256_file(metrics), **{field: value})
    result = _invoke(setup, "room")
    assert result.exit_code == 3, result.output
    assert value in result.output
    assert _no_output(setup)


def _check_green_register(setup: dict[str, Path]) -> None:
    register = [dict(g) for g in REGISTER]
    for entry in register:
        if entry["id"] == "M0.check_green":
            entry["commit_key"] = "commit"
    _write(setup["register"], register)


@pytest.mark.parametrize(
    ("record", "status", "words"),
    [
        ({"all_green": True, "commit": "abc123"}, "pass", []),
        ({"all_green": True, "commit": "def456"}, "pending", ["def456", "abc123"]),
        ({"all_green": True}, "pending", ["commit"]),
    ],
)
def test_check_green_counts_only_a_record_of_head(
    setup: dict[str, Path], record: dict[str, Any], status: str, words: list[str]
) -> None:
    """A7: the record's commit must equal git HEAD at report time (here CLEAN's `abc123`)."""
    _check_green_register(setup)
    _write(setup["evidence"] / "validation" / "check.json", record)
    gate = _by_id(_report(setup))["M0.check_green"]
    assert gate["status"] == status, gate
    for word in words:
        assert word in gate["default"]["reason"]


def test_check_green_reads_head_from_the_command(setup: dict[str, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    _check_green_register(setup)
    _write(setup["evidence"] / "validation" / "check.json", {"all_green": True, "commit": "abc123"})
    _invoke(setup, "room", "--no-docs")
    assert _by_id(json.loads((setup["out"] / "room.json").read_text()))["M0.check_green"]["status"] == "pass"
    monkeypatch.setattr(ar, "git_state", lambda repo_root: {**CLEAN, "commit": "fff999"})
    _invoke(setup, "room", "--no-docs")
    gate = _by_id(json.loads((setup["out"] / "room.json").read_text()))["M0.check_green"]
    assert gate["status"] == "pending" and "fff999" in gate["default"]["reason"]


def test_git_state_reads_head_with_check_record(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A16: one definition of HEAD for the record and the report."""
    from world2.eval import check_record

    monkeypatch.setattr(check_record, "git_head", lambda repo_root: ("f" * 40, False))
    state = _REAL_GIT_STATE(tmp_path)
    assert state["commit"] == "f" * 40 and state["dirty"] is False and state["when"]


def _git(repo: Path, *args: str) -> str:
    import subprocess

    return subprocess.check_output(["git", "-C", str(repo), *args], text=True)


def test_git_state_ignores_only_the_acceptance_report_copies(tmp_path: Path) -> None:
    """Closure C2: `make acceptance` rewrites the tracked `docs/results/<scene>.acceptance.json`, so those paths
    must not make the next scene's report dirty; any other tracked change (a results page too) still does."""
    repo = tmp_path / "repo"
    files = {
        "docs/results/room.acceptance.json": "{}\n",
        "docs/results/garden.acceptance.json": "{}\n",
        "docs/results/room.md": "page\n",
        "src/code.py": "x = 1\n",
    }
    for rel, text in files.items():
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text(text)
    _git(repo.parent, "init", "-q", str(repo))
    _git(repo, "add", *files)
    _git(repo, "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false", "commit", "-qm", "base")
    head = _git(repo, "rev-parse", "HEAD").strip()
    assert _REAL_GIT_STATE(repo)["dirty"] is False
    (repo / "docs/results/room.acceptance.json").write_text('{"a": 1}\n')
    (repo / "docs/results/garden.acceptance.json").write_text('{"b": 2}\n')
    state = _REAL_GIT_STATE(repo)
    assert state["commit"] == head and state["dirty"] is False
    for rel in ("docs/results/room.md", "src/code.py"):
        (repo / rel).write_text("changed\n")
        assert _REAL_GIT_STATE(repo)["dirty"] is True, rel
        _git(repo, "checkout", "-q", "--", rel)
    assert _REAL_GIT_STATE(repo)["dirty"] is False


def _m6_report(tmp_path: Path, stages: list[str], sources: dict[str, str]) -> dict[str, Any]:
    repo = tmp_path / "repo"
    _write(repo / "results" / "room.json", {"sources": {k: {"status": v} for k, v in sources.items()}})
    gates = [g for g in load_register(ROOT / "configs" / "gates.yaml") if g.id == "M6.report_regenerated"]
    emap = ar.load_evidence_map(_write(tmp_path / "room.yaml", {
        "scene": "room", "kind": "real", "stages": stages, "synthetic": "simroom",
        "sources": {"eval_report": _source("results/room.json", base="repo")},
    }))  # fmt: skip
    context = ar.Context(evidence_root=tmp_path / "out", repo_root=repo, attestations=[], attestations_path="a.yaml")
    return dict(_by_id(ar.build_report(gates, [], emap, context, generated=CLEAN))["M6.report_regenerated"])


def test_report_regenerated_fails_when_a_declared_stage_is_not_in_the_report(tmp_path: Path) -> None:
    """A10: every declared stage that `report.STAGES` knows must be in the report's sources (`eval` is not one)."""
    stages = ["recon", "proxy", "refiner_probe", "eval"]
    gate = _m6_report(tmp_path, stages, {"recon": "done", "proxy": "partial"})
    assert gate["status"] == "fail"
    assert gate["default"]["evidence"]["missing_stages"] == ["refiner_probe"]
    assert "refiner_probe" in gate["default"]["reason"]
    gate = _m6_report(tmp_path, stages, {"recon": "done", "proxy": "partial", "refiner_probe": "done"})
    assert gate["status"] == "pass" and "missing_stages" not in gate["default"]["evidence"]


def test_report_regenerated_reads_the_edit_stage_added_with_add_artifacts(tmp_path: Path) -> None:
    """S3 Task 9 (addendum 10): a map that declares `edit` fails M6 on a report without `sources.edit`, and
    passes once `add_artifacts` merged an edit stage whose manifest reads `done`. Fixture numbers, not run data."""
    from world2.eval.report import add_artifacts

    stages = ["recon", "proxy", "edit", "eval"]
    base = {"scene": "room", "generated": {}, "stages": {"recon": {}, "proxy": {}},
            "sources": {"recon": {"status": "done"}, "proxy": {"status": "done"}}}  # fmt: skip
    gate = _m6_report(tmp_path / "before", stages, {"recon": "done", "proxy": "done"})
    assert gate["status"] == "fail"
    assert gate["default"]["evidence"]["missing_stages"] == ["edit"]
    assert "declared stage(s) not in the report's sources: edit" in gate["default"]["reason"]
    root = tmp_path / "artifacts"
    _write(root / "edit" / "room" / "metrics.json", {"complete": True, "edits": {}, "n_edits": 0})
    _write(root / "edit" / "room" / "manifest.json", {"stage": "edit", "status": "done", "commit": "abc"})
    merged = add_artifacts(base, root, "room", {}, {})
    sources = {k: str(v["status"]) for k, v in merged["sources"].items()}
    assert sources == {"recon": "done", "proxy": "done", "edit": "done"}
    gate = _m6_report(tmp_path / "after", stages, sources)
    assert gate["status"] == "pass" and "missing_stages" not in gate["default"]["evidence"]


def test_register_note_is_in_the_markdown(setup: dict[str, Path]) -> None:
    """A9: the register note is rendered in the Note column."""
    register = [dict(g) for g in REGISTER]
    register[2]["note"] = "proxy: a note for the reader"
    _write(setup["register"], register)
    report = _report(setup)
    assert _by_id(report)["M1.psnr"]["note"] == "proxy: a note for the reader"
    line = next(line for line in ar.to_markdown(report).splitlines() if line.startswith("| M1.psnr "))
    assert line.endswith("proxy: a note for the reader |")


def test_verify_refuses_a_file_that_is_not_an_acceptance_report(setup: dict[str, Path]) -> None:
    """A6: the legacy results JSON (an eval report) is not a report `--verify` can succeed on."""
    _write(setup["out"] / "room.json", json.loads((ROOT / "docs" / "results" / "mipnerf360_room.json").read_text()))
    result = _invoke(setup, "room", "--verify")
    assert result.exit_code == 3, result.output
    assert "world2.acceptance/1" in result.output


def test_verify_fails_on_a_docs_copy_without_paths(setup: dict[str, Path]) -> None:
    """A6: a judged verdict whose evidence names no file is not verifiable."""
    _invoke(setup, "room")
    (setup["out"] / "room.json").write_text((setup["docs"] / "room.acceptance.json").read_text())
    result = _invoke(setup, "room", "--verify")
    assert result.exit_code == 1, result.output
    assert "M1.psnr" in result.output and "not verifiable" in result.output


def test_verify_rechecks_the_attested_file(setup: dict[str, Path]) -> None:
    metrics = setup["evidence"] / "kaggle" / "recon" / "room" / "metrics.json"
    _attest(setup, source="recon_metrics", sha256=sha256_file(metrics))
    assert _invoke(setup, "room", "--no-docs").exit_code == 0  # every room gate of the fixture passes
    assert _by_id(json.loads((setup["out"] / "room.json").read_text()))["M1.ply_opens"]["status"] == "pass"
    assert _invoke(setup, "room", "--verify").exit_code == 0
    _write(metrics, {"psnr": 31.9, "edited": True})
    result = _invoke(setup, "room", "--verify")
    assert result.exit_code == 1
    assert "M1.ply_opens (default attested file): changed" in result.output


# --- S3 gates: logged, never binding (S3 §5.5; Task 7) ----------------------------------------------

S3_IDS = {"S3.source_unchanged", "S3.locality_psnr", "S3.settle_penetration", "S3.determinism"}


def _gates(**changes: Any) -> dict[str, Any]:
    """Shaped like the `gates` block of one edit; fixture numbers, not the evidence of a run."""
    gates: dict[str, Any] = {
        "source_unchanged": True,
        "locality_psnr_min_db": 45.0,
        "settle_penetration_m": 0.001,
        "determinism": True,
        "not_measured": [],
    }
    return {**gates, **changes}


def _edit_gates(**changes: Any) -> dict[str, Any]:
    """Shaped like an edit-stage `metrics.json` (the stage index) whose `demo` edit holds the given gates."""
    gates = _gates(**changes)
    return {"edits": {"demo": {"gates": gates}}, "gates": gates, "gates_of": "demo", "last_run": "edit:demo"}


def _room_edit_report(
    tmp_path: Path, index: dict[str, Any] | None = None, **changes: Any
) -> tuple[int, dict[str, Any]]:
    """`world2 acceptance` on the committed room map over an evidence root holding only an edit index."""
    emap = ar.load_evidence_map(ROOT / "configs" / "evidence" / "mipnerf360_room.yaml")
    evidence = tmp_path / "out"
    _write(evidence / emap.sources["edit_metrics"].path, _edit_gates(**changes) if index is None else index)
    out = tmp_path / "acceptance"
    result = CliRunner().invoke(app, [
        "acceptance", "--scene", "mipnerf360_room", "--evidence-root", str(evidence), "--out", str(out), "--no-docs",
    ])  # fmt: skip
    return result.exit_code, json.loads((out / "mipnerf360_room.json").read_text())


def test_s3_locality_below_threshold_is_logged_not_binding(tmp_path: Path) -> None:
    code_low, low = _room_edit_report(tmp_path / "low", locality_psnr_min_db=35.0)
    code_high, high = _room_edit_report(tmp_path / "high", locality_psnr_min_db=45.0)
    locality = _by_id(low)["S3.locality_psnr"]
    assert locality["status"] == "fail" and locality["binding"] is False
    assert locality["default"]["value"] == 35.0
    assert _by_id(high)["S3.locality_psnr"]["status"] == "pass"
    assert "S3.locality_psnr | fail | logged" in ar.to_markdown(low)
    assert code_low == code_high and low["status"] == high["status"] and low["counts"] == high["counts"]
    assert all(_by_id(low)[gate_id]["binding"] is False for gate_id in S3_IDS)


def test_s3_null_settle_is_pending(tmp_path: Path) -> None:
    _, report = _room_edit_report(tmp_path, settle_penetration_m=None)
    settle = _by_id(report)["S3.settle_penetration"]
    assert settle["status"] == "pending" and settle["default"]["passes"] is None


def test_s3_gates_read_the_demo_edit_by_name(tmp_path: Path) -> None:
    """Final review I1: the four S3 gates read `edits.demo.gates`, never the top-level block (which copies the
    last edit run) nor another edit; an index without a `demo` edit leaves them pending, never pass."""
    other = _gates(source_unchanged=False, locality_psnr_min_db=30.0, settle_penetration_m=0.5, determinism=False)
    demo = _gates(locality_psnr_min_db=41.5)
    index = {"edits": {"demo": {"gates": demo}, "other": {"gates": other}}, "gates": other, "gates_of": "other",
             "last_run": "scan"}  # fmt: skip
    _, report = _room_edit_report(tmp_path / "demo", index)
    gates = _by_id(report)
    assert {gate_id: gates[gate_id]["status"] for gate_id in S3_IDS} == dict.fromkeys(S3_IDS, "pass")
    assert gates["S3.locality_psnr"]["default"]["value"] == 41.5
    del index["edits"]["demo"]
    _, report = _room_edit_report(tmp_path / "no_demo", index)
    gates = _by_id(report)
    assert {gate_id: gates[gate_id]["status"] for gate_id in S3_IDS} == dict.fromkeys(S3_IDS, "pending")
    assert all(gates[gate_id]["default"]["passes"] is None for gate_id in S3_IDS)
    assert "edits.demo.gates" in gates["S3.locality_psnr"]["default"]["reason"]


@pytest.mark.parametrize("evidence_map", ["mipnerf360_garden.yaml", "simroom.e2e.yaml"])
def test_s3_gates_not_in_scope_without_edit_stage(evidence_map: str) -> None:
    gates = load_register(ROOT / "configs" / "gates.yaml")
    emap = ar.load_evidence_map(ROOT / "configs" / "evidence" / evidence_map, {g.id for g in gates})
    assert "edit" not in emap.stages
    context = ar.Context(evidence_root=Path("/nonexistent"), repo_root=ROOT, attestations=[], attestations_path="a")
    report = ar.build_report(gates, [], emap, context, generated=CLEAN)
    assert {n["id"] for n in report["not_in_scope"]} >= S3_IDS
    assert not S3_IDS & {g["id"] for g in report["gates"]}
