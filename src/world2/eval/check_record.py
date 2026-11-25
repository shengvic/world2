"""The check record: evidence of M0.check_green, "`make check` green locally and on CI (3.11 + 3.13)".

`make check-record` runs `make check` and, only when it passes, `world2 check-record --local-green`, which
writes `out/validation/check-record.json`: the commit, whether the tree was dirty, the local result (given
explicitly: `--local-green` / `--local-red`; without either it is null) and the CI run of that commit read
with `gh` (workflow `ci.yml`). `all_green` is

- `true` only when the tree is clean, the local check passed, and the CI run of the commit concluded
  `success` with a 3.11 and a 3.13 job both `success`;
- `false` when CI failed (the run, or a required job, did not succeed, or a required job is missing) or
  the local check is recorded as failed;
- `null` (the gate stays pending) when `gh` is missing or fails, shows no run for the commit, the run
  has not finished, no local result was given, or the tree is dirty (the record would not describe the
  commit).

Acceptance also requires the record's commit to be git HEAD at report time (`commit_key` in the register).
"""

from __future__ import annotations

import json
import platform
import re
import subprocess
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

WORKFLOW = "ci.yml"
PYTHONS = ("3.11", "3.13")

Gh = Callable[[list[str]], str]


def run_gh(args: list[str]) -> str:
    """Run `gh <args>` and return its stdout; raises `OSError` (no gh) or `CalledProcessError`."""
    return subprocess.run(["gh", *args], check=True, capture_output=True, text=True, timeout=60).stdout


def git_head(repo_root: Path) -> tuple[str, bool | None]:
    """(HEAD commit, dirty); dirty means tracked files differ from HEAD (None when not a git checkout)."""
    try:
        commit = subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
        porcelain = subprocess.check_output(
            ["git", "-C", str(repo_root), "status", "--porcelain", "--untracked-files=no"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown", None
    return commit, bool(porcelain.strip())


def _job_for(jobs: list[dict[str, Any]], python: str) -> dict[str, Any] | None:
    pattern = re.compile(rf"(?<![\d.]){re.escape(python)}(?![\d])")
    return next((j for j in jobs if pattern.search(str(j.get("name", "")))), None)


def read_ci(commit: str, gh: Gh) -> tuple[dict[str, Any] | None, str | None]:
    """(the CI block of the record, or None; the reason it is None). Never raises for a gh problem."""
    try:
        runs = json.loads(
            gh(["run", "list", "--commit", commit, "--workflow", WORKFLOW, "--json", "databaseId,conclusion,url"])
        )
        if not runs:
            return None, f"gh shows no {WORKFLOW} run for commit {commit[:12]}"
        run = runs[0]  # gh lists the newest run first
        view = json.loads(gh(["run", "view", str(run["databaseId"]), "--json", "jobs"]))
    except (OSError, subprocess.SubprocessError) as exc:
        return None, f"gh is missing or failed: {type(exc).__name__}: {exc}"
    except (ValueError, KeyError, TypeError, IndexError) as exc:
        return None, f"gh output unreadable: {type(exc).__name__}: {exc}"
    jobs = [{"name": str(j.get("name")), "conclusion": j.get("conclusion") or None} for j in view.get("jobs", [])]
    ci = {"run_id": run["databaseId"], "conclusion": run.get("conclusion") or None, "url": run.get("url"), "jobs": jobs}
    return ci, None


def judge(dirty: bool | None, local_green: bool | None, ci: dict[str, Any] | None) -> tuple[bool | None, str]:
    """(all_green, reason)."""
    if ci is None:
        return None, "no CI result"
    if ci["conclusion"] is None:
        return None, f"CI run {ci['run_id']} has not finished"
    if ci["conclusion"] != "success":
        return False, f"CI run {ci['run_id']} concluded {ci['conclusion']}"
    for python in PYTHONS:
        job = _job_for(ci["jobs"], python)
        if job is None:
            return False, f"CI run {ci['run_id']} has no Python {python} job"
        if job["conclusion"] != "success":
            return False, f"CI job {job['name']} concluded {job['conclusion']}"
    if local_green is False:
        return False, "the local make check did not pass"
    if local_green is None:
        return None, "no local make check result was given (run it through make check-record)"
    if dirty is not False:
        return None, "the working tree is dirty (or not a git checkout): the record does not describe the commit"
    return True, f"local check and CI run {ci['run_id']} green on Python {' and '.join(PYTHONS)}"


def build_check_record(
    commit: str,
    dirty: bool | None,
    gh: Gh = run_gh,
    when: str | None = None,
    python: str | None = None,
    local_green: bool | None = None,
) -> dict[str, Any]:
    """The record of spec S1 task 3; `local_green` is the local `make check` result as given by the caller
    (`make check-record` passes true after `make check` passed); None means none was given."""
    ci, ci_reason = read_ci(commit, gh)
    all_green, reason = judge(dirty, local_green, ci)
    return {
        "commit": commit,
        "dirty": dirty,
        "when": when or datetime.now(UTC).isoformat(timespec="seconds"),
        "python": python or platform.python_version(),
        "local": {"green": local_green},
        "ci": ci,
        "all_green": all_green,
        "reason": ci_reason or reason,
    }


def write_check_record(out: Path, repo_root: Path, local_green: bool | None = None) -> dict[str, Any]:
    """Build the record for the repository's HEAD and write it to `out` (atomically)."""
    from world2.common.io import save_json

    commit, dirty = git_head(repo_root)
    record = build_check_record(commit, dirty, gh=run_gh, local_green=local_green)
    out.parent.mkdir(parents=True, exist_ok=True)
    save_json(out, record)
    return record
