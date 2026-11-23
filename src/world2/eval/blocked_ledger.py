"""The S2 GPU ledger (plan §Budget), moved out of ``blocked_motion`` (S2 final review M7).

``ledger_push`` records a launch before it is pushed and refuses one that would exceed the 4.0 h session-wall
ceiling, ``ledger_settle`` settles it from the pulled log, ``ledger_table`` / ``ledger_markdown`` give the table.
Standard library only; ``blocked_motion`` re-exports these names and keeps the ``ledger`` subcommand."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

# --- the S2 ledger (plan §Budget): every launch charged against the 4.0 h session-wall ceiling ---

S2_CEILING_WALL_H = 4.0
LEDGER_STARTUP_H = 0.05  # charged on top of every launch: session start-up before the stage clock
LEDGER_MIN_REMAINING_H = 0.2  # the run template gives a stage at least 600 s
LEDGER_GPUS = 2  # a T4 x2 session: allocated hours = wall hours x 2
LEDGER_DIR = "out/s2/ledger"
_LOG_LINE = r"\[run\] stage exit code (-?\d+) after (\d+)s"
_KERNEL_RE = r"^[A-Za-z0-9][A-Za-z0-9._-]*$"
_TABLE_HEADER = (
    "| kernel | version | charged | session s | GPUs | wall h | allocated h | running total wall h | remaining wall h |"
)


def _utcnow() -> Any:
    from datetime import UTC, datetime

    return datetime.now(UTC)


def _hs(h: float) -> int:
    return round(h * 3600)


def _slug(kernel: str) -> str:
    import re

    slug = str(kernel).rstrip("/").split("/")[-1]
    if not re.match(_KERNEL_RE, slug):
        raise ValueError(f"kernel {kernel!r}: expected a Kaggle kernel slug")
    return slug


def _ledger_events(ledger: Path) -> list[tuple[str, dict[str, Any]]]:
    if not Path(ledger).is_dir():
        return []
    out = []
    for p in sorted(Path(ledger).glob("*.json")):
        ev = json.loads(p.read_text())
        if not isinstance(ev, dict) or ev.get("event") not in ("push", "settle"):
            raise ValueError(f"{p.name}: not a ledger event")
        out.append((p.name, ev))
    return out


def ledger_table(ledger: Path) -> list[dict[str, Any]]:
    """One row per push in file order: what it is charged (``session`` = the parsed stage seconds + the start-up,
    ``reserve`` = its timeout + the start-up while unsettled or without the log line) in whole seconds
    (``charged_s``), wall and allocated hours, and the running total and the remaining wall hours against
    ``S2_CEILING_WALL_H``. Failed launches and retries count like any other. The version is the settle's (a push
    may not know it), else the push's."""
    events = _ledger_events(ledger)
    settles = {ev["push"]: ev for _, ev in events if ev["event"] == "settle"}
    rows: list[dict[str, Any]] = []
    total_s = 0
    for name, ev in events:
        if ev["event"] != "push":
            continue
        st = settles.get(name)
        session_s = st["session_s"] if st is not None and st["charged"] == "session" else None
        charged_s = int(session_s) if session_s is not None else int(ev["reserve_s"])
        total_s += charged_s
        rows.append(
            {
                "push": name,
                "kernel": ev["kernel"],
                "version": st["version"] if st is not None else ev.get("version"),
                "charged": "session" if session_s is not None else "reserve",
                "charged_s": charged_s,
                "session_s": session_s,
                "gpus": LEDGER_GPUS,
                "wall_h": charged_s / 3600,
                "allocated_h": charged_s * LEDGER_GPUS / 3600,
                "running_total_wall_h": total_s / 3600,
                "remaining_wall_h": (_hs(S2_CEILING_WALL_H) - total_s) / 3600,
            }
        )
    return rows


def _write_event(ledger: Path, kind: str, slug: str, event: dict[str, Any], now: Any) -> Path:
    """Create ``<UTC stamp>-<kind>-<slug>.json`` exclusively (``FileExistsError`` when it exists); never rewritten."""
    import os
    import tempfile
    from datetime import UTC

    t = (now or _utcnow)().astimezone(UTC)
    event = {**event, "at": t.strftime("%Y-%m-%dT%H:%M:%SZ")}
    ledger = Path(ledger)
    ledger.mkdir(parents=True, exist_ok=True)
    path = ledger / f"{t.strftime('%Y%m%dT%H%M%SZ')}-{kind}-{slug}.json"
    fd, tmp = tempfile.mkstemp(dir=ledger, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(json.dumps(event, sort_keys=True, indent=1).encode("utf-8") + b"\n")
        os.link(tmp, path)  # atomic and exclusive: raises FileExistsError, never replaces
    finally:
        os.unlink(tmp)
    return path


def ledger_push(
    ledger: Path, kernel: str, timeout_s: int, estimate_h: float, *, version: int | None = None, now: Any = None
) -> dict[str, Any]:
    """Record a launch before it is pushed and charge its reserve (``timeout_s`` + the start-up). Refuses
    (``ValueError``, nothing written) when less than ``LEDGER_MIN_REMAINING_H`` remains, when ``timeout_s`` exceeds
    floor((ceiling − used − start-up) · 3600), or when ``estimate_h`` does not fit the remaining hours."""
    import math

    slug = _slug(kernel)
    if isinstance(timeout_s, bool) or not isinstance(timeout_s, int) or timeout_s <= 0:
        raise ValueError(f"timeout {timeout_s!r} must be a positive whole number of seconds")
    if not math.isfinite(estimate_h) or estimate_h <= 0:
        raise ValueError(f"estimate {estimate_h!r} h must be positive")
    used_s = sum(int(r["charged_s"]) for r in ledger_table(ledger))
    remaining_s = _hs(S2_CEILING_WALL_H) - used_s
    if remaining_s < _hs(LEDGER_MIN_REMAINING_H):
        raise ValueError(
            f"{remaining_s / 3600:.4f} h remain of {S2_CEILING_WALL_H} h, under {LEDGER_MIN_REMAINING_H} h"
        )
    cap_s = remaining_s - _hs(LEDGER_STARTUP_H)
    if timeout_s > cap_s:
        raise ValueError(f"timeout {timeout_s} s exceeds the {cap_s} s left after the start-up reserve")
    if estimate_h * 3600 > remaining_s:
        raise ValueError(f"estimate {estimate_h} h does not fit the {remaining_s / 3600:.4f} h that remain")
    event = {
        "event": "push",
        "kernel": slug,
        "version": version,
        "timeout_s": timeout_s,
        "estimate_h": float(estimate_h),
        "reserve_s": timeout_s + _hs(LEDGER_STARTUP_H),
    }
    _write_event(ledger, "push", slug, event, now)
    return event


def _parse_log(path: Path) -> tuple[int, int] | None:
    import re

    if not path.is_file():
        return None
    text = path.read_text(errors="replace")
    try:
        rows = json.loads(text)
        if isinstance(rows, list):
            text = "".join(str(r.get("data", "")) for r in rows if isinstance(r, dict))
    except ValueError:
        pass
    found = re.findall(_LOG_LINE, text)
    return (int(found[-1][0]), int(found[-1][1])) if found else None


def ledger_settle(ledger: Path, kernel: str, version: int, pull: Path, *, now: Any = None) -> dict[str, Any]:
    """Settle the latest unsettled push of ``kernel`` from its pulled log ``pull/<kernel>.log``: the stage seconds of
    ``[run] stage exit code <rc> after <N>s`` + the start-up (``charged: session``), or the full reserve
    (``charged: reserve``) when the log or the line is absent. Refuses when the kernel has no unsettled push, or
    when that push named another version than ``version``; a push without a version gets it here (the settle
    records both, ``version`` and the push's ``push_version``)."""
    from world2.common.io import sha256_file

    slug = _slug(kernel)
    events = _ledger_events(ledger)
    settled = {ev["push"] for _, ev in events if ev["event"] == "settle"}
    open_pushes = [n for n, ev in events if ev["event"] == "push" and ev["kernel"] == slug and n not in settled]
    if not open_pushes:
        raise ValueError(f"{slug} has no unsettled push in the ledger")
    push = dict(events)[open_pushes[-1]]
    push_version = push.get("version")
    if push_version is not None and int(push_version) != int(version):
        raise ValueError(f"{slug}: settle names version {int(version)}, its push version {int(push_version)}")
    log = Path(pull) / f"{slug}.log"
    parsed = _parse_log(log)
    event = {
        "event": "settle",
        "kernel": slug,
        "version": int(version),
        "push_version": push_version,
        "push": open_pushes[-1],
        "session_s": parsed[1] + _hs(LEDGER_STARTUP_H) if parsed else None,
        "exit_code": parsed[0] if parsed else None,
        "charged": "session" if parsed else "reserve",
        "log_sha256": sha256_file(log) if log.is_file() else None,
    }
    _write_event(ledger, "settle", slug, event, now)
    return event


def ledger_markdown(rows: Sequence[Mapping[str, Any]]) -> str:
    """The ledger table (plan §Budget columns)."""
    lines = [_TABLE_HEADER, "|" + "---|" * 9]
    for r in rows:
        v = "-" if r["version"] is None else str(r["version"])
        s = "-" if r["session_s"] is None else str(r["session_s"])
        lines.append(
            f"| {r['kernel']} | {v} | {r['charged']} | {s} | {r['gpus']} | {r['wall_h']:.4f} | {r['allocated_h']:.4f}"
            f" | {r['running_total_wall_h']:.4f} | {r['remaining_wall_h']:.4f} |"
        )
    return "\n".join(lines)
