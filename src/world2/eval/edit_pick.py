"""Pick the room demo edit from a scan (S3 §5.4, Task 5; ruling R2-fix 4): move one ranked object, remove another.

The pair search walks (move rank ``i``, remove rank ``j``, ``i != j``) in order of ``i + j``, then ``i``, and takes
the first pair whose whole edit file passes the dry plan of ``world2.eval.edit_plan`` (orbit minimum met, drive
reason none). Cheap checks come first (a ``move_target`` in the scan, the file applies, the moved object's
placement); at most ``MAX_DRY_PLANS`` pairs get a full dry plan. No renderer, no splat, no encoder.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from world2.proxy.edit import EditError, EditFile, apply_edits, placement_report
from world2.proxy.program import SceneProgram

NOT_READY = "fewer than two evaluable objects: R2 is not pushed"
MAX_DRY_PLANS = 24  # full dry plans (orbit and drive) per pick; S3 §5.4 amendment (q)


class NotDemoReadyError(ValueError):
    """The scan cannot give a demo: not demo-ready, fewer than two evaluable objects, or no pair passes the dry
    plan within ``MAX_DRY_PLANS`` (``rejected`` lists the pairs tried with their reasons)."""

    def __init__(self, msg: str, rejected: list[dict[str, Any]] | None = None) -> None:
        super().__init__(msg)
        self.rejected = list(rejected or [])


@dataclass
class Pick:
    """The chosen file, the moved object's placement report, its dry plan and every pair rejected before it."""

    edits: EditFile
    move: int
    target: list[float]
    remove: int
    placement: dict[str, Any]
    plan: dict[str, Any]
    rejected: list[dict[str, Any]] = field(default_factory=list)
    dry_plans: int = 0


def demo_file(program: SceneProgram, name: str, move: int, target: list[float], remove: int) -> EditFile:
    """The two-op demo file against ``program``'s own hash: move ``move`` to ``target``, remove ``remove``."""
    return EditFile.model_validate(
        {
            "schema": "world2.edits/1",
            "scene": program.name,
            "name": name,
            "base_program_sha": program.sha(),
            "ops": [
                {"op": "move", "id": move, "to": {"pos": [float(x) for x in target]}},
                {"op": "remove", "id": remove},
            ],
        }
    )


def pair_order(n: int) -> list[tuple[int, int]]:
    """Rank pairs ``(i, j)``, ``i != j``, ordered by ``i + j``, then ``i``."""
    return sorted(((i, j) for i in range(n) for j in range(n) if i != j), key=lambda p: (p[0] + p[1], p[0]))


def _reason(plan: dict[str, Any]) -> str:
    if plan["orbit"] is not None and not plan["orbit"]["pass"]:
        o = plan["orbit"]
        return f"orbit_too_few_views ({o['kept']} of {o['kept'] + o['dropped']}, minimum {o['minimum']})"
    drive = plan["drive"]
    return "no_edit_site" if drive is None else str(drive["reason"])


def pick_demo(
    scan: dict[str, Any],
    program: SceneProgram,
    name: str,
    cfg: dict[str, Any] | None = None,
    *,
    max_plans: int = MAX_DRY_PLANS,
    log: Callable[[str], None] | None = None,
) -> Pick:
    """The first pair (see the module doc) whose file passes the dry plan; ``cfg`` is the edit stage config.

    Raises ``NotDemoReadyError`` when the scan is not demo-ready or no pair passes (with the count tried)."""
    from world2.eval.edit_plan import plan_edit

    ranked = [int(i) for i in scan.get("ranked", [])]
    if not scan.get("demo_ready") or int(scan.get("n_evaluable", 0)) < 2 or len(ranked) < 2:
        raise NotDemoReadyError(NOT_READY)
    rows = {int(r["id"]): r for r in scan.get("objects", [])}
    cfg = dict(cfg or {})
    rejected: list[dict[str, Any]] = []
    plans: dict[tuple[int, int], dict[str, Any]] = {}
    tried = 0

    def reject(m: int, r: int, why: str) -> None:
        rejected.append({"move": m, "remove": r, "reason": why})
        if log is not None:
            log(f"rejected move {m} remove {r}: {why}")

    for i, j in pair_order(len(ranked)):
        mv, rm = ranked[i], ranked[j]
        if mv == rm:
            continue
        tried += 1
        target = (rows.get(mv) or {}).get("move_target")
        if target is None:
            reject(mv, rm, "no_move_target")
            continue
        try:
            f = demo_file(program, name, mv, target, rm)
            placement = placement_report(apply_edits(program, f), [mv])
        except EditError as e:
            reject(mv, rm, f"edit_error: {e}")
            continue
        if not placement["possible"]:
            reject(mv, rm, "placement")
            continue
        if (mv, rm) not in plans:
            if len(plans) >= max_plans:
                break
            plans[(mv, rm)] = plan_edit(program, f, cfg)
        plan = plans[(mv, rm)]
        if plan["pass"]:
            return Pick(f, mv, [float(x) for x in target], rm, placement, plan, rejected, len(plans))
        reject(mv, rm, _reason(plan))
    raise NotDemoReadyError(
        f"no pair of ranked objects passes the dry plan: {tried} pairs tried, {len(plans)} dry plans (cap {max_plans})",
        rejected,
    )


RANKED_SCHEMA = "world2.edit-ranked/1"


def ranked_path(edit_file: Path) -> Path:
    """The ranked-object sidecar beside an edit file: ``<stem>.ranked.json``."""
    return edit_file.with_name(f"{edit_file.stem}.ranked.json")


def ranked_record(scan: dict[str, Any], scan_sha256: str, program: SceneProgram, scene: str) -> dict[str, Any]:
    """The sidecar of the demo edit file (fix B): the scan's full ``ranked`` list, numbers and hashes only."""
    return {
        "schema": RANKED_SCHEMA,
        "scene": scene,
        "scan_sha256": scan_sha256,
        "program_sha": program.sha(),
        "ranked": [int(i) for i in scan.get("ranked", [])],
    }


def load_ranked(path: Path, program_sha: str) -> dict[str, Any]:
    """A sidecar checked against the mounted program; ``ValueError`` on a missing or wrong file."""
    from world2.common.io import load_json

    try:
        rec = load_json(path)
    except (OSError, ValueError) as e:
        raise ValueError(f"edit: critic_ranked {path.name} cannot be read: {e}") from None
    if not isinstance(rec, dict) or rec.get("schema") != RANKED_SCHEMA:
        got = rec.get("schema") if isinstance(rec, dict) else type(rec).__name__
        raise ValueError(f"edit: critic_ranked schema is {got!r}, not {RANKED_SCHEMA!r}")
    if rec.get("program_sha") != program_sha:
        raise ValueError(
            f"edit: critic_ranked program_sha {rec.get('program_sha')} differs from the mounted program's {program_sha}"
        )
    ranked = rec.get("ranked")
    if not isinstance(ranked, list) or not all(isinstance(i, int) for i in ranked):
        raise ValueError("edit: critic_ranked has no list of integer object IDs under `ranked`")
    return rec
