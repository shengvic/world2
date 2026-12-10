"""`world2 check-record` (S1 plan task 3): the evidence of M0.check_green, with CI read through a fake `gh`."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from world2.cli import app
from world2.eval import check_record as cr

COMMIT = "a" * 40
RUN = {"databaseId": 42, "conclusion": "success", "url": "https://github.com/o/r/actions/runs/42"}
JOBS = {"jobs": [{"name": "check (3.11)", "conclusion": "success"}, {"name": "check (3.13)", "conclusion": "success"}]}


def fake_gh(runs: list[dict[str, Any]], jobs: dict[str, Any] | None = None) -> Any:
    """A stand-in for `gh`: answers `run list` with `runs` and `run view` with `jobs`; records each call."""
    calls: list[list[str]] = []

    def gh(args: list[str]) -> str:
        calls.append(args)
        if args[:2] == ["run", "list"]:
            return json.dumps(runs)
        if args[:2] == ["run", "view"]:
            return json.dumps(jobs if jobs is not None else JOBS)
        raise AssertionError(f"unexpected gh call {args}")

    gh.calls = calls  # type: ignore[attr-defined]
    return gh


def _record(gh: Any, dirty: bool = False, local_green: bool | None = True) -> dict[str, Any]:
    return cr.build_check_record(
        COMMIT, dirty, gh=gh, when="2026-11-16T00:00:00+00:00", python="3.13.1", local_green=local_green
    )


def test_green_ci_on_a_clean_tree_is_all_green() -> None:
    gh = fake_gh([RUN])
    record = _record(gh)
    assert record["all_green"] is True
    assert record["commit"] == COMMIT and record["dirty"] is False
    assert record["when"] == "2026-11-16T00:00:00+00:00" and record["python"] == "3.13.1"
    assert record["local"] == {"green": True}
    assert record["ci"] == {
        "run_id": 42,
        "conclusion": "success",
        "url": RUN["url"],
        "jobs": [{"name": "check (3.11)", "conclusion": "success"}, {"name": "check (3.13)", "conclusion": "success"}],
    }
    assert gh.calls[0] == [
        "run", "list", "--commit", COMMIT, "--workflow", "ci.yml", "--json", "databaseId,conclusion,url",
    ]  # fmt: skip
    assert gh.calls[1] == ["run", "view", "42", "--json", "jobs"]


@pytest.mark.parametrize(
    ("run", "jobs"),
    [
        ({**RUN, "conclusion": "failure"}, {"jobs": [{"name": "check (3.11)", "conclusion": "failure"},
                                                      {"name": "check (3.13)", "conclusion": "success"}]}),
        (RUN, {"jobs": [{"name": "check (3.11)", "conclusion": "success"}]}),
        (RUN, {"jobs": [{"name": "check (3.11)", "conclusion": "success"},
                        {"name": "check (3.13)", "conclusion": "cancelled"}]}),
    ],
    ids=["run-failed", "no-3.13-job", "3.13-not-success"],
)  # fmt: skip
def test_failed_ci_is_false(run: dict[str, Any], jobs: dict[str, Any]) -> None:
    record = _record(fake_gh([run], jobs))
    assert record["all_green"] is False
    assert record["reason"]


def test_gh_missing_is_null() -> None:
    def gh(args: list[str]) -> str:
        raise FileNotFoundError("gh")

    record = _record(gh)
    assert record["all_green"] is None and record["ci"] is None and "gh" in record["reason"]


def test_gh_failing_is_null() -> None:
    def gh(args: list[str]) -> str:
        raise subprocess.CalledProcessError(1, ["gh", *args])

    record = _record(gh)
    assert record["all_green"] is None and record["ci"] is None


def test_no_run_for_the_commit_is_null() -> None:
    record = _record(fake_gh([]))
    assert record["all_green"] is None and record["ci"] is None and COMMIT[:12] in record["reason"]


def test_run_in_progress_is_null() -> None:
    record = _record(fake_gh([{**RUN, "conclusion": ""}]))
    assert record["all_green"] is None and record["ci"]["run_id"] == 42


def test_dirty_tree_is_never_all_green() -> None:
    record = _record(fake_gh([RUN]), dirty=True)
    assert record["all_green"] is None and "dirty" in record["reason"]


def test_without_a_local_result_all_green_is_null() -> None:
    """The record does not assume the local `make check` passed: no local result, no verdict (A7)."""
    record = cr.build_check_record(COMMIT, False, gh=fake_gh([RUN]), when="2026-11-16T00:00:00+00:00")
    assert record["local"] == {"green": None}
    assert record["all_green"] is None and "local" in record["reason"]


def test_a_red_local_check_is_false() -> None:
    record = _record(fake_gh([RUN]), local_green=False)
    assert record["local"] == {"green": False} and record["all_green"] is False


def test_command_without_a_local_result_is_null(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cr, "run_gh", fake_gh([RUN]))
    monkeypatch.setattr(cr, "git_head", lambda repo_root: (COMMIT, False))
    out = tmp_path / "check-record.json"
    result = CliRunner().invoke(app, ["check-record", "--out", str(out)])
    assert result.exit_code == 0, result.output
    record = json.loads(out.read_text())
    assert record["local"] == {"green": None} and record["all_green"] is None
    assert "pending" in result.output


def test_command_writes_the_record(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cr, "run_gh", fake_gh([RUN]))
    monkeypatch.setattr(cr, "git_head", lambda repo_root: (COMMIT, False))
    out = tmp_path / "validation" / "check-record.json"
    result = CliRunner().invoke(app, ["check-record", "--out", str(out), "--local-green"])
    assert result.exit_code == 0, result.output
    record = json.loads(out.read_text())
    assert record["all_green"] is True and record["commit"] == COMMIT
    assert "true" in result.output


def test_command_reports_pending_without_ci(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cr, "run_gh", fake_gh([]))
    monkeypatch.setattr(cr, "git_head", lambda repo_root: (COMMIT, False))
    out = tmp_path / "check-record.json"
    result = CliRunner().invoke(app, ["check-record", "--out", str(out), "--local-green"])
    assert result.exit_code == 0, result.output
    assert json.loads(out.read_text())["all_green"] is None
    assert "pending" in result.output


def make_dry_run(target: str) -> list[str]:
    """The lines `make -n <target>` prints, from a clean Make environment (shared by the Makefile tests)."""
    import shutil

    if shutil.which("make") is None:
        pytest.skip("make not installed")
    root = Path(__file__).resolve().parents[1]
    # pytest may itself run under `make` (CI: `make test`); the inherited MAKELEVEL / MAKEFLAGS make a child
    # make print "Entering/Leaving directory" lines (GNU Make 4 does so for the nested call), so the child
    # starts from a clean Make environment and is told not to print directories.
    env = {k: v for k, v in os.environ.items() if k not in {"MAKELEVEL", "MAKEFLAGS", "MAKEOVERRIDES", "MFLAGS"}}
    return subprocess.run(
        ["make", "-n", "--no-print-directory", target],
        cwd=root,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()


def test_make_target_runs_check_first_then_the_record() -> None:
    lines = make_dry_run("check-record")
    record = [i for i, line in enumerate(lines) if "world2 check-record --out out/validation/check-record.json" in line]
    assert len(record) == 1
    assert "--local-green" in lines[record[0]]  # the local result is passed explicitly (A7)
    assert record[0] == len(lines) - 1  # the record is written last, after every check command
    for command in ("ruff check", "mypy", "pytest"):
        assert any(command in line for line in lines[: record[0]]), command


def test_check_fast_runs_the_fast_tier_and_no_record() -> None:
    """The edit loop (ADR-038): lint, type check, the tests not marked slow or gpu, the docs check; no record."""
    lines = make_dry_run("check-fast")
    commands = [
        "ruff check",
        "ruff format --check",
        "mypy",
        'pytest -m "not gpu and not slow"',
        "world2 docs-sync --check",
    ]
    found = [next((i for i, line in enumerate(lines) if command in line), None) for command in commands]
    missing = [command for command, i in zip(commands, found, strict=True) if i is None]
    assert not missing, f"make check-fast lacks the step(s) {missing}: {lines}"
    assert found == sorted(found) and len(set(found)) == len(found), (commands, lines)
    pytest_lines = [line for line in lines if "pytest" in line]
    assert len(pytest_lines) == 1, f"check-fast must run pytest exactly once (not also the full suite): {pytest_lines}"
    assert not any("check-record" in line for line in lines)


def test_check_still_runs_the_full_suite() -> None:
    """`make check` keeps its meaning: plain pytest (the addopts deselect only gpu), no marker expression."""
    pytest_lines = [line for line in make_dry_run("check") if "pytest" in line]
    assert len(pytest_lines) == 1
    assert "-m" not in pytest_lines[0].split()
