"""Generated results blocks, the README scoreboard and `world2 docs-sync` / `make docs-check` (S1-A7, S1-A8)."""

from __future__ import annotations

import copy
import json
import re
import shutil
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from world2.cli import app
from world2.eval import docs_sync as ds
from world2.eval.report import to_markdown

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "docs" / "results"
GENERATED = {"commit": "0123456789abcdef0123", "when": "2026-11-16T10:00:00+00:00", "dirty": False}
SHA_A = "a" * 64
SHA_B = "b" * 64


def _block(value: Any, comparator: str, threshold: Any, source: str, key: str, sha: str | None) -> dict[str, Any]:
    passes = None if value is None else True
    return {
        "comparator": comparator,
        "evidence": {"key": key, "sha256": sha, "source": source},
        "passes": passes,
        "threshold": threshold,
        "value": value,
    }


def _gate(gate_id: str, block: dict[str, Any], status: str = "pass", **extra: Any) -> dict[str, Any]:
    return {"binding": True, "default": block, "exception": None, "id": gate_id, "split": None, "status": status,
            **extra}  # fmt: skip


def _report(scene: str = "kitchen") -> dict[str, Any]:
    """A small report with every kind of row: plain, exception, legacy, declared split, by reference, logged,
    subset, threshold key and pending."""
    resume_default = _block(0.1535, "<=", 0.1, "recon_resume", "resume.psnr_delta_db", SHA_A)
    resume_default["passes"] = False
    exception = _block(0.0746, "<=", 0.1, "gpu_diagnostic_audit", "paired_psnr_differences_db.*", SHA_B)
    exception["evidence"]["reduce"] = "max"
    exception.update({"adr": "ADR-023", "protocol": "shared-prefix"})
    lpips = _block(0.3644, "<", 0.7918, "refiner_eval", "lpips_refined", SHA_A)
    lpips["threshold_key"] = "lpips_proxy"
    pending = _block(None, "<", 0.02, "render_alignment", "worst_view_median_m", None)
    pending["reason"] = "source render_alignment is not in the evidence map of simroom"
    gates = [
        _gate("M1.psnr", _block(31.868168, ">=", 24.0, "recon_metrics", "psnr", SHA_A)),
        _gate("M1.resume_psnr", resume_default, "exception", exception=exception),
        _gate("M2.simroom_recovery", _block(0.875, ">=", 0.8, "synthetic_acceptance", "v", SHA_B),
              reference="simroom"),
        _gate("M3.depth_alignment", pending, "pending", reference="simroom"),
        _gate("M4.planning", _block(1.0, ">=", 0.5, "jepa_plan_eval", "success_rate", SHA_B), split="legacy"),
        _gate("M4.critic_auroc", _block(0.8578, ">=", 0.8, "critic_holdout", "auroc", SHA_A), split="rollout",
              split_declared=True),
        {**_gate("M4.blocked_auroc", _block(0.9614, ">=", 0.8, "jepa_metrics", "blocked_auroc", SHA_A)),
         "binding": False, "split": "rollout"},
        _gate("M5.lpips", lpips),
        _gate("M6.report_regenerated", _block(["done", "partial"], "subset", ["done", "partial"], "eval_report",
                                               "sources.*.status", SHA_B)),
    ]  # fmt: skip
    return {
        "schema": "world2.acceptance/1",
        "scene": scene,
        "generated": dict(GENERATED),
        "status": "pending",
        "counts": {"pass": 6, "fail": 0, "pending": 1, "exception": 1},
        "gates": gates,
        "not_in_scope": [{"id": "M5.probe_memory", "reason": "scene declares no refiner_probe stage"}],
    }


def _row(block: str, gate_id: str) -> str:
    rows = [line for line in block.splitlines() if line.startswith(f"| `{gate_id}` |")]
    assert len(rows) == 1, (gate_id, block)
    return rows[0]


# --- the gate block of a results page ------------------------------------------------------------------


def test_gate_block_plain_row_has_value_condition_status_and_evidence_hash() -> None:
    row = _row(ds.gate_block(_report()), "M1.psnr")
    assert "31.87" in row and ">= 24" in row and "| pass |" in row
    assert "`recon_metrics`" in row and SHA_A[:12] in row and SHA_A[:13] not in row


def test_gate_block_exception_row_shows_adr_protocol_and_both_results() -> None:
    row = _row(ds.gate_block(_report()), "M1.resume_psnr")
    assert "exception" in row and "ADR-023" in row and "shared-prefix" in row
    assert "0.1535" in row and "0.0746" in row
    assert row.index("0.1535") < row.index("0.0746")  # the default result beside the exception result
    assert "fails" in row and SHA_A[:12] in row and SHA_B[:12] in row


def test_gate_block_marks_legacy_declared_split_logged_and_reference() -> None:
    block = ds.gate_block(_report())
    assert "legacy" in _row(block, "M4.planning")
    assert "rollout (declared)" in _row(block, "M4.critic_auroc")
    assert "rollout (declared)" not in _row(block, "M4.blocked_auroc")
    assert "logged" in _row(block, "M4.blocked_auroc") and "logged" not in _row(block, "M4.planning")
    assert "simroom" in _row(block, "M2.simroom_recovery")
    pending = _row(block, "M3.depth_alignment")
    assert "pending" in pending and "not in the evidence map" in pending and "simroom" in pending


def test_gate_block_prints_subset_and_threshold_key_readably() -> None:
    block = ds.gate_block(_report())
    assert "subset of [done, partial]" in _row(block, "M6.report_regenerated")
    assert "| [done, partial] |" in _row(block, "M6.report_regenerated")
    assert "< 0.7918 (`lpips_proxy`)" in _row(block, "M5.lpips")


def test_gate_block_lists_not_in_scope_counts_and_commit_after_the_table() -> None:
    block = ds.gate_block(_report())
    table_end = max(i for i, line in enumerate(block.splitlines()) if line.startswith("|"))
    tail = "\n".join(block.splitlines()[table_end + 1 :])
    assert "`M5.probe_memory`: scene declares no refiner_probe stage" in tail
    assert "6 pass" in tail and "0 fail" in tail and "1 pending" in tail and "1 exception" in tail
    assert "1 not in scope" in tail and "**pending**" in tail
    assert "`0123456789ab`" in tail and "dirty" not in tail
    dirty = _report()
    dirty["generated"]["dirty"] = True
    assert "dirty" in ds.gate_block(dirty)


def test_gate_block_rows_follow_report_order_and_rendering_is_deterministic() -> None:
    report = _report()
    block = ds.gate_block(report)
    ids = re.findall(r"^\| `(M\d\.[a-z0-9_]+)` \|", block, flags=re.M)
    assert ids == [g["id"] for g in report["gates"]]
    assert ds.gate_block(copy.deepcopy(report)) == block


def test_gate_block_escapes_pipes_in_reasons() -> None:
    report = _report()
    report["gates"][3]["default"]["reason"] = "a | b"
    assert "a \\| b" in _row(ds.gate_block(report), "M3.depth_alignment")


# --- the README scoreboard -------------------------------------------------------------------------------


def test_scoreboard_rows_in_register_order_columns_sorted_and_counts_row() -> None:
    reports = {"zeta": _report("zeta"), "alpha": _report("alpha")}
    reports["alpha"]["gates"] = reports["alpha"]["gates"][:2]
    reports["alpha"]["counts"] = {"pass": 1, "fail": 0, "pending": 0, "exception": 1}
    order = ["M6.report_regenerated", "M1.resume_psnr", "M1.psnr", "M5.probe_memory", "M9.unknown"]
    board = ds.scoreboard_block(reports, order)
    lines = board.splitlines()
    header = next(line for line in lines if line.startswith("| Gate |"))
    assert header.index("alpha") < header.index("zeta")
    ids = re.findall(r"^\| `(M\d\.[a-z0-9_]+)` \|", board, flags=re.M)
    assert ids[:4] == ["M6.report_regenerated", "M1.resume_psnr", "M1.psnr", "M5.probe_memory"]
    assert "M9.unknown" not in ids  # a register gate no report mentions gets no row
    resume = _row(board, "M1.resume_psnr")
    assert "exception" in resume and "ADR-023" in resume and "0.1535" in resume and "0.0746" in resume
    assert "not in scope" in _row(board, "M5.probe_memory")
    assert "| — |" in _row(board, "M6.report_regenerated")  # alpha's report has no such gate
    status = next(line for line in lines if line.startswith("| **Status** |"))
    assert status == lines[-1] or lines.index(status) > lines.index(_row(board, "M5.probe_memory"))
    assert status.count("**pending**") == 2 and status.count("6 pass") == 1  # alpha's counts are its own
    assert status.index("1 pass") < status.index("6 pass")  # alpha's column comes first


def test_scoreboard_cells_mark_legacy_logged_and_reference() -> None:
    board = ds.scoreboard_block({"kitchen": _report()}, [g["id"] for g in _report()["gates"]])
    assert "legacy" in _row(board, "M4.planning")
    assert "logged" in _row(board, "M4.blocked_auroc")
    assert "simroom" in _row(board, "M2.simroom_recovery")
    assert "1 · pass" in _row(board, "M4.planning")


# --- markers ------------------------------------------------------------------------------------------


def test_replace_block_keeps_text_outside_the_markers() -> None:
    text = "intro\n<!-- scoreboard:start -->\nold\n<!-- scoreboard:end -->\noutro\n"
    assert ds.replace_block(text, "scoreboard", "new\n", "README.md") == (
        "intro\n<!-- scoreboard:start -->\nnew\n<!-- scoreboard:end -->\noutro\n"
    )


@pytest.mark.parametrize(
    "text",
    [
        "no markers\n",
        "<!-- scoreboard:start -->\nonly a start\n",
        "only an end\n<!-- scoreboard:end -->\n",
        "<!-- scoreboard:end -->\n<!-- scoreboard:start -->\n",
        "<!-- scoreboard:start -->\n<!-- scoreboard:end -->\n<!-- scoreboard:start -->\n<!-- scoreboard:end -->\n",
    ],
)
def test_missing_or_broken_markers_are_an_error(text: str) -> None:
    with pytest.raises(ds.DocsSyncError, match=r"README\.md"):
        ds.replace_block(text, "scoreboard", "x\n", "README.md")


# --- report --acceptance -----------------------------------------------------------------------------


def test_report_page_with_acceptance_holds_the_same_block() -> None:
    eval_report = {"scene": "kitchen", "generated": {"commit": "fedcba987654321", "when": "2026-11-09T00:00:00"},
                   "stages": {"recon": {"psnr": 31.9}}, "sources": {}}  # fmt: skip
    page = to_markdown(eval_report, acceptance=_report())
    assert ds.extract_block(page, "acceptance", "page") == ds.gate_block(_report())
    assert page.index("<!-- acceptance:end -->") < page.index("## Scoreboard")
    assert "**Last updated:** 2026-11-16" in page  # the later of the eval and the acceptance report
    assert "<!-- acceptance:start -->" not in to_markdown(eval_report)


def test_report_cli_acceptance_option(tmp_path: Path) -> None:
    eval_json = tmp_path / "eval.json"
    eval_json.write_text(json.dumps({"scene": "kitchen", "generated": {}, "stages": {}, "sources": {}}))
    acc = tmp_path / "kitchen.acceptance.json"
    acc.write_text(json.dumps(_report()))
    out = tmp_path / "kitchen.md"
    result = CliRunner().invoke(app, ["report", "--json", str(eval_json), "--scene", "kitchen", "--out", str(out),
                                      "--acceptance", str(acc)])  # fmt: skip
    assert result.exit_code == 0, result.output
    assert ds.extract_block(out.read_text(), "acceptance", "page") == ds.gate_block(_report())


# --- docs-sync on the repository and on a copy -----------------------------------------------------------


def test_repository_docs_are_in_sync() -> None:
    """`make docs-check` as a test. CI (`.github/workflows/ci.yml`) runs `make test`, so this test, on a pull
    request or a push to main only; CI has no `make docs-check` step of its own."""
    messages: list[str] = []
    assert ds.sync_docs(ROOT, check=True, echo=messages.append) == 0, "\n".join(messages)


def test_repository_counts_equal_the_reports() -> None:
    """S1-A8: the README's counts are the reports' counts, and the old claim is gone."""
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "Every gate in `docs/03-eval-plan.md` is met" not in readme
    status = next(line for line in ds.extract_block(readme, "scoreboard", "README.md").splitlines()
                  if line.startswith("| **Status** |"))  # fmt: skip
    for path in sorted(RESULTS.glob("*.acceptance.json")):
        report = json.loads(path.read_text(encoding="utf-8"))
        c = report["counts"]
        expected = (f"**{report['status']}** · {c['pass']} pass · {c['fail']} fail · {c['pending']} pending · "
                    f"{c['exception']} exception · {len(report['not_in_scope'])} not in scope")  # fmt: skip
        assert expected in status, (path.name, status)


def _copy_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    (repo / "docs" / "results").mkdir(parents=True)
    (repo / "configs").mkdir()
    shutil.copy(ROOT / "README.md", repo / "README.md")
    shutil.copy(ROOT / "configs" / "gates.yaml", repo / "configs" / "gates.yaml")
    for path in sorted(RESULTS.glob("*.acceptance.json")):
        scene = path.name[: -len(".acceptance.json")]
        shutil.copy(path, repo / "docs" / "results" / path.name)
        shutil.copy(RESULTS / f"{scene}.md", repo / "docs" / "results" / f"{scene}.md")
    return repo


def _snapshot(repo: Path) -> dict[str, bytes]:
    return {str(p.relative_to(repo)): p.read_bytes() for p in sorted(repo.rglob("*")) if p.is_file()}


def test_check_fails_on_one_edited_scoreboard_number_and_sync_restores_it(tmp_path: Path) -> None:
    repo = _copy_repo(tmp_path)
    original = _snapshot(repo)
    readme = repo / "README.md"
    text = readme.read_text(encoding="utf-8")
    block = ds.extract_block(text, "scoreboard", "README.md")
    row = _row(block, "M1.psnr")
    number = re.search(r"\d+\.\d+", row)
    assert number is not None
    edited_row = row.replace(number.group(0), "99.99", 1)
    readme.write_text(text.replace(row, edited_row), encoding="utf-8")
    stale = _snapshot(repo)

    messages: list[str] = []
    assert ds.sync_docs(repo, check=True, echo=messages.append) == 1
    output = "\n".join(messages)
    assert "README.md" in output and "scoreboard" in output and "99.99" in output
    assert _snapshot(repo) == stale  # --check writes nothing

    assert ds.sync_docs(repo, check=False, echo=messages.append) == 0
    assert _snapshot(repo) == original  # byte for byte
    assert ds.sync_docs(repo, check=False, echo=messages.append) == 0
    assert _snapshot(repo) == original  # idempotent


def test_check_names_a_stale_results_page_block(tmp_path: Path) -> None:
    repo = _copy_repo(tmp_path)
    acc = repo / "docs" / "results" / "simroom.acceptance.json"
    report = json.loads(acc.read_text(encoding="utf-8"))
    report["gates"][0]["default"]["value"] = 0.5
    acc.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    messages: list[str] = []
    assert ds.sync_docs(repo, check=True, echo=messages.append) == 1
    output = "\n".join(messages)
    assert "docs/results/simroom.md" in output and "acceptance" in output
    assert "README.md" in output  # the scoreboard shows the same value


def test_missing_marker_in_the_repository_copy_is_an_error(tmp_path: Path) -> None:
    repo = _copy_repo(tmp_path)
    readme = repo / "README.md"
    readme.write_text(readme.read_text(encoding="utf-8").replace("<!-- scoreboard:end -->", ""), encoding="utf-8")
    before = _snapshot(repo)
    messages: list[str] = []
    assert ds.sync_docs(repo, check=False, echo=messages.append) == ds.CONFIG_ERROR
    assert any("README.md" in m and "scoreboard:end" in m for m in messages)
    assert _snapshot(repo) == before


def test_report_without_its_page_is_an_error(tmp_path: Path) -> None:
    repo = _copy_repo(tmp_path)
    (repo / "docs" / "results" / "simroom.md").unlink()
    messages: list[str] = []
    assert ds.sync_docs(repo, check=True, echo=messages.append) == ds.CONFIG_ERROR
    assert any("simroom.md" in m for m in messages)


def test_docs_sync_cli_check(tmp_path: Path) -> None:
    repo = _copy_repo(tmp_path)
    result = CliRunner().invoke(app, ["docs-sync", "--check", "--repo-root", str(repo)])
    assert result.exit_code == 0, result.output
    readme = repo / "README.md"
    readme.write_text(readme.read_text(encoding="utf-8").replace(" · pass", " · fail", 1), encoding="utf-8")
    result = CliRunner().invoke(app, ["docs-sync", "--check", "--repo-root", str(repo)])
    assert result.exit_code == 1
    result = CliRunner().invoke(app, ["docs-sync", "--repo-root", str(repo)])
    assert result.exit_code == 0, result.output
    assert CliRunner().invoke(app, ["docs-sync", "--check", "--repo-root", str(repo)]).exit_code == 0


def test_page_with_markers_and_no_report_is_an_error(tmp_path: Path) -> None:
    """A11: deleting a report must not leave its page's generated block unchecked."""
    repo = _copy_repo(tmp_path)
    (repo / "docs" / "results" / "simroom.acceptance.json").unlink()
    messages: list[str] = []
    assert ds.sync_docs(repo, check=True, echo=messages.append) == ds.CONFIG_ERROR
    assert any("simroom.md" in m and "simroom.acceptance.json" in m for m in messages), messages


def test_page_without_markers_needs_no_report(tmp_path: Path) -> None:
    repo = _copy_repo(tmp_path)
    (repo / "docs" / "results" / "notes.md").write_text("# Notes\n\nNo generated block here.\n", encoding="utf-8")
    messages: list[str] = []
    assert ds.sync_docs(repo, check=True, echo=messages.append) == 0, messages


@pytest.mark.parametrize("gates", [["not a gate"], [{"id": "M1.psnr"}], "not a list of gates"])
def test_malformed_report_names_its_file(tmp_path: Path, gates: Any) -> None:
    repo = _copy_repo(tmp_path)
    acc = repo / "docs" / "results" / "simroom.acceptance.json"
    report = json.loads(acc.read_text(encoding="utf-8"))
    report["gates"] = gates
    acc.write_text(json.dumps(report), encoding="utf-8")
    messages: list[str] = []
    assert ds.sync_docs(repo, check=True, echo=messages.append) == ds.CONFIG_ERROR
    assert any("simroom.acceptance.json" in m for m in messages), messages


def test_gate_block_renders_the_register_note() -> None:
    report = _report()
    report["gates"][0]["note"] = "proxy: two settles end in the same MuJoCo state hash; no rollout replay"
    row = _row(ds.gate_block(report), "M1.psnr")
    assert row.endswith("| proxy: two settles end in the same MuJoCo state hash; no rollout replay |")
    report["gates"][3]["note"] = "a note"
    assert "not in the evidence map of simroom; a note" in _row(ds.gate_block(report), "M3.depth_alignment")
