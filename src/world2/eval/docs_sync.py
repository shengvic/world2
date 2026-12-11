"""Generated blocks in the results pages and the README scoreboard (S1 §5.4, S1-A7, S1-A8).

Everything between `<!-- <name>:start -->` and `<!-- <name>:end -->` is owned by this module; text
outside the markers is never touched. Each `docs/results/<scene>.acceptance.json` drives the
`acceptance` block of `docs/results/<scene>.md`; all of them together drive the `scoreboard` block of
`README.md`. Rendering reads only the reports and the gate register: no clock, no locale and no
directory listing order (scenes are sorted, rows follow the register).
"""

from __future__ import annotations

import difflib
import json
import os
import tempfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from world2.eval.acceptance_report import CONFIG_ERROR, SCHEMA
from world2.eval.gates import GateRegisterError, load_register

__all__ = [
    "CONFIG_ERROR",
    "DocsSyncError",
    "extract_block",
    "gate_block",
    "load_reports",
    "replace_block",
    "scoreboard_block",
    "sync_docs",
]

ACCEPTANCE = "acceptance"
SCOREBOARD = "scoreboard"
REPORT_SUFFIX = ".acceptance.json"
STALE = 1


class DocsSyncError(ValueError):
    """A page without its markers, a report that is not an acceptance report, or a missing page."""


# --- markers -------------------------------------------------------------------------------------------


def _markers(name: str) -> tuple[str, str]:
    return f"<!-- {name}:start -->", f"<!-- {name}:end -->"


def _span(text: str, name: str, where: str) -> tuple[int, int]:
    """Character offsets of the block content: just after the start line, at the start of the end line."""
    start, end = _markers(name)
    lines = text.splitlines(keepends=True)
    starts = [i for i, line in enumerate(lines) if line.strip() == start]
    ends = [i for i, line in enumerate(lines) if line.strip() == end]
    if len(starts) != 1:
        raise DocsSyncError(f"{where}: expected one `{start}` line, found {len(starts)}")
    if len(ends) != 1:
        raise DocsSyncError(f"{where}: expected one `{end}` line, found {len(ends)}")
    if ends[0] < starts[0]:
        raise DocsSyncError(f"{where}: `{end}` comes before `{start}`")
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line))
    if not lines[starts[0]].endswith("\n"):
        raise DocsSyncError(f"{where}: `{start}` must end its line")
    return offsets[starts[0] + 1], offsets[ends[0]]


def extract_block(text: str, name: str, where: str) -> str:
    """The text between the `name` markers of `text`; `where` names the file in errors."""
    lo, hi = _span(text, name, where)
    return text[lo:hi]


def replace_block(text: str, name: str, content: str, where: str) -> str:
    """`text` with the content between the `name` markers replaced by `content`."""
    lo, hi = _span(text, name, where)
    if content and not content.endswith("\n"):
        content += "\n"
    return text[:lo] + content + text[hi:]


# --- formatting ----------------------------------------------------------------------------------------


def _fmt(v: Any) -> str:
    if v is None:
        return "—"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        return f"{v:.4g}"
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_fmt(x) for x in v) + "]"
    return str(v)


def _cell(s: str) -> str:
    return s.replace("|", "\\|").replace("\n", " ")


def _condition(block: Mapping[str, Any]) -> str:
    comparator = str(block.get("comparator"))
    threshold = _fmt(block.get("threshold"))
    text = f"subset of {threshold}" if comparator == "subset" else f"{comparator} {threshold}"
    if block.get("threshold_key"):
        text += f" (`{block['threshold_key']}`)"
    count = block.get("count")
    if isinstance(count, Mapping):  # judged only on enough items (`count_key` + `min_count`)
        text += f", on `{count.get('key')}` >= {_fmt(count.get('required'))} ({_fmt(count.get('value'))})"
    control = block.get("control")
    if isinstance(control, Mapping):  # judged only when its control meets the same limit (`control_key`)
        text += f", control `{control.get('key')}` {comparator} {threshold} ({_fmt(control.get('value'))})"
    missing = block.get("missing")
    if isinstance(missing, Mapping):  # judged only on a complete value (`missing_key`): what it leaves out
        text += f", on `{missing.get('key')}` empty ({_fmt(missing.get('value'))})"
    return text


def _verdict(block: Mapping[str, Any]) -> str:
    passes = block.get("passes")
    return "no value" if passes is None else ("passes" if passes else "fails")


def _evidence(block: Mapping[str, Any]) -> str:
    ev = block.get("evidence") or {}
    keys: list[Any] = list(ev["keys"]) if ev.get("keys") is not None else [ev.get("key")]
    parts = [f"`{ev.get('source')}`"]
    parts += [f"`{k}`" for k in keys if k is not None]
    sha = ev.get("sha256")
    parts.append(f"sha256 `{str(sha)[:12]}`" if sha else "no file")
    return " ".join(parts)


def _split(gate: Mapping[str, Any]) -> str:
    split = gate.get("split")
    if split is None:
        return "—"
    return f"{split} (declared)" if gate.get("split_declared") else str(split)


def _status(gate: Mapping[str, Any]) -> str:
    return str(gate["status"]) + ("" if gate.get("binding", True) else " (logged)")


def _counts_text(report: Mapping[str, Any]) -> str:
    c = report.get("counts") or {}
    return (
        f"**{report.get('status')}** · {c.get('pass', 0)} pass · {c.get('fail', 0)} fail · "
        f"{c.get('pending', 0)} pending · {c.get('exception', 0)} exception · "
        f"{len(report.get('not_in_scope') or [])} not in scope"
    )


# --- the gate block of one results page ------------------------------------------------------------------


def _gate_row(gate: Mapping[str, Any]) -> list[str]:
    default = gate["default"]
    exc = gate.get("exception")
    notes: list[str] = []
    if gate.get("reference"):
        notes.append(f"by reference to `{gate['reference']}`")
    if exc:
        value = (
            f"default {_fmt(default.get('value'))} ({_verdict(default)}) · {exc.get('adr')} "
            f"{exc.get('protocol')}: {_fmt(exc.get('value'))} ({_verdict(exc)})"
        )
        condition = _condition(default)
        if _condition(exc) != condition:
            condition += f"; exception {_condition(exc)}"
        evidence = f"default {_evidence(default)}; {exc.get('protocol')} {_evidence(exc)}"
        for label, block in (("default", default), (str(exc.get("protocol")), exc)):
            if block.get("reason"):
                notes.append(f"{label}: {block['reason']}")
    else:
        value, condition, evidence = _fmt(default.get("value")), _condition(default), _evidence(default)
        if default.get("reason"):
            notes.append(str(default["reason"]))
    if gate.get("note"):
        notes.append(str(gate["note"]))
    cells = [f"`{gate['id']}`", value, condition, _status(gate), _split(gate), evidence, "; ".join(notes) or "—"]
    return [cells[0]] + [_cell(c) for c in cells[1:]]


def gate_block(report: Mapping[str, Any]) -> str:
    """The `acceptance` block of `docs/results/<scene>.md`: one row per gate in the report's (register) order."""
    scene = str(report["scene"])
    lines = [
        "## Acceptance gates",
        "",
        f"Generated by `uv run world2 docs-sync` from [`{scene}{REPORT_SUFFIX}`]({scene}{REPORT_SUFFIX}); "
        "do not edit by hand. Status is one of pass, fail, pending (no evidence yet) or exception (an ADR "
        "measures the gate on another protocol); a logged gate is reported but does not count. Evidence names "
        "the source, its key and the first 12 hex digits of the file's SHA-256.",
        "",
        "| Gate | Value | Condition | Status | Split | Evidence | Note |",
        "|---|---|---|---|---|---|---|",
    ]
    lines += ["| " + " | ".join(_gate_row(g)) + " |" for g in report.get("gates") or []]
    lines += ["", "Not in scope for this scene:", ""]
    out = report.get("not_in_scope") or []
    lines += [_cell(f"- `{item['id']}`: {item.get('reason', '')}") for item in out] or ["- none"]
    logged = sum(1 for g in report.get("gates") or [] if not g.get("binding", True))
    gen = report.get("generated") or {}
    commit = str(gen.get("commit") or "unknown")[:12]
    when = str(gen.get("when") or "")[:10]
    dirty = ", from a working tree with uncommitted changes (dirty)" if gen.get("dirty") else ""
    lines += [
        "",
        f"Status {_counts_text(report)} (binding gates; {logged} logged).",
        "",
        f"Report generated at commit `{commit}`{' on ' + when if when else ''}{dirty}.",
    ]
    return "\n".join(lines) + "\n"


# --- the README scoreboard ------------------------------------------------------------------------------


def _score_cell(gate: Mapping[str, Any]) -> str:
    default = gate["default"]
    exc = gate.get("exception")
    if exc:
        how = f"{exc.get('adr')} {exc.get('protocol')}; default {_fmt(default.get('value'))}"
        value = f"{_fmt(exc.get('value'))} ({how})"
    else:
        value = _fmt(default.get("value"))
    parts = [value, str(gate["status"])]
    count = default.get("count")
    if isinstance(count, Mapping):
        parts.append(f"{_fmt(count.get('value'))} of {_fmt(count.get('required'))} `{count.get('key')}`")
    # the block the status follows (`gates.evaluate_gate`): the exception's once the default is judged and fails
    decides = exc if exc and default.get("passes") is False else default
    if (
        (isinstance(decides.get("missing"), Mapping) or isinstance(decides.get("control"), Mapping))
        and decides.get("value") is not None
        and decides.get("passes") is None
        and decides.get("reason")
    ):  # a value read and not judged (`missing_key`, `control_key`): say why, or the cell reads as a bare figure
        parts.append(str(decides["reason"]))
    if gate.get("split") == "legacy":
        parts.append("legacy")
    if not gate.get("binding", True):
        parts.append("logged")
    if gate.get("reference"):
        parts.append(f"via {gate['reference']}")
    return _cell(" · ".join(parts))


def scoreboard_block(reports: Mapping[str, Mapping[str, Any]], order: Sequence[str]) -> str:
    """The `scoreboard` block of `README.md`: gates in `order` (register first), one column per scene, sorted."""
    scenes = sorted(reports)
    by_scene = {s: {g["id"]: g for g in reports[s].get("gates") or []} for s in scenes}
    out_of_scope = {s: {i["id"] for i in reports[s].get("not_in_scope") or []} for s in scenes}
    mentioned = set().union(*by_scene.values(), *out_of_scope.values()) if scenes else set()
    ids = [i for i in order if i in mentioned] + sorted(mentioned - set(order))
    lines = [
        "Generated by `uv run world2 docs-sync` from `docs/results/*.acceptance.json`; do not edit by hand. "
        "A cell is value · status; `legacy` marks evidence from the 2026-11-09 window split, `logged` a gate "
        "that does not count, `via` a gate measured on another scene.",
        "",
        "| Gate | " + " | ".join(f"[`{s}`](docs/results/{s}.md)" for s in scenes) + " |",
        "|---|" + "---|" * len(scenes),
    ]
    for gate_id in ids:
        cells = []
        for s in scenes:
            if gate_id in by_scene[s]:
                cells.append(_score_cell(by_scene[s][gate_id]))
            elif gate_id in out_of_scope[s]:
                cells.append("not in scope")
            else:
                cells.append("—")
        lines.append(f"| `{gate_id}` | " + " | ".join(cells) + " |")
    lines.append("| **Status** | " + " | ".join(_counts_text(reports[s]) for s in scenes) + " |")
    return "\n".join(lines) + "\n"


# --- the files ------------------------------------------------------------------------------------------


def load_reports(results_dir: Path) -> dict[str, dict[str, Any]]:
    """Every `<scene>.acceptance.json` in `results_dir`, keyed by scene, sorted."""
    reports: dict[str, dict[str, Any]] = {}
    for path in sorted(Path(results_dir).glob("*" + REPORT_SUFFIX)):
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as e:
            raise DocsSyncError(f"{path.name}: cannot read the report ({e})") from e
        scene = path.name[: -len(REPORT_SUFFIX)]
        if not isinstance(report, dict) or report.get("schema") != SCHEMA:
            raise DocsSyncError(f"{path.name}: not a {SCHEMA} report")
        if report.get("scene") != scene:
            raise DocsSyncError(f"{path.name}: names scene {report.get('scene')!r}, expected {scene!r}")
        reports[scene] = report
    if not reports:
        raise DocsSyncError(f"no *{REPORT_SUFFIX} in {Path(results_dir).name}")
    return reports


def _render(render: Callable[[Mapping[str, Any]], str], scene: str, report: Mapping[str, Any]) -> str:
    """`render(report)`, with a malformed report reported by its file name."""
    try:
        return render(report)
    except (KeyError, TypeError, AttributeError) as e:
        raise DocsSyncError(f"{scene}{REPORT_SUFFIX}: malformed report ({type(e).__name__}: {e})") from e


def _render_scoreboard(reports: Mapping[str, Mapping[str, Any]], order: Sequence[str]) -> str:
    """The scoreboard, with a malformed report reported by its file name."""
    for scene, report in reports.items():
        _render(gate_block, scene, report)
    return scoreboard_block(reports, order)


def _write(path: Path, text: str) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            f.write(text)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def _diff(old: str, new: str, label: str) -> str:
    return "".join(
        difflib.unified_diff(
            old.splitlines(keepends=True), new.splitlines(keepends=True), f"{label} (committed)", f"{label} (generated)"
        )
    )


def sync_docs(repo_root: Path, check: bool = False, echo: Callable[[str], None] = print) -> int:
    """Rewrite the generated blocks (or, with `check`, write nothing and report stale ones).

    Returns 0 when every block is current (or was rewritten), 1 when `check` finds a stale block,
    `CONFIG_ERROR` when a report, the register, a page or a marker is missing or broken. Nothing is
    written unless every file renders.
    """
    root = Path(repo_root)
    results = root / "docs" / "results"
    stale: list[tuple[Path, str, str, str]] = []  # (path, new text, label, diff)
    try:
        reports = load_reports(results)
        order = [g.id for g in load_register(root / "configs" / "gates.yaml")]
        for page in sorted(results.glob("*.md")):
            has_markers = any(line.strip() == _markers(ACCEPTANCE)[0] for line in page.read_text("utf-8").splitlines())
            if has_markers and page.stem not in reports:
                raise DocsSyncError(
                    f"docs/results/{page.name}: holds the `{ACCEPTANCE}` markers but there is no "
                    f"{page.stem}{REPORT_SUFFIX}"
                )
        targets = [(results / f"{s}.md", ACCEPTANCE, _render(gate_block, s, r)) for s, r in reports.items()]
        targets.append((root / "README.md", SCOREBOARD, _render_scoreboard(reports, order)))
        for path, name, content in targets:
            rel = path.relative_to(root).as_posix()
            if not path.is_file():
                raise DocsSyncError(f"{rel}: missing; it must hold the `{name}` markers")
            text = path.read_text(encoding="utf-8")
            new_text = replace_block(text, name, content, rel)
            if new_text != text:
                diff = _diff(extract_block(text, name, rel), content, rel)
                stale.append((path, new_text, f"{rel}: {name} block", diff))
    except (DocsSyncError, GateRegisterError, OSError, KeyError, TypeError, AttributeError) as e:
        echo(f"docs-sync: error: {e}")
        return CONFIG_ERROR
    for path, new_text, label, diff in stale:
        if check:
            echo(f"{label} is stale")
            echo(diff.rstrip("\n"))
        else:
            _write(path, new_text)
            echo(f"{label} rewritten")
    if check and stale:
        echo("run `uv run world2 docs-sync` to rewrite the stale blocks")
        return STALE
    if not stale:
        echo("docs-sync: every generated block is current")
    return 0
