"""Pick the room demo edit from a scan (S3 §5.4, Task 5): move the top-ranked object, remove the second.

Imports ``world2.proxy.edit`` and the scene program only (no renderer, no torch beyond what ``program.py`` loads).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from world2.proxy.edit import EditFile, apply_edits, placement_report
from world2.proxy.program import SceneProgram

NOT_READY = "fewer than two evaluable objects: R2 is not pushed"


class NotDemoReadyError(ValueError):
    """The scan cannot give a demo: ``demo_ready`` is false or fewer than two objects are evaluable."""


def pick_demo(scan: dict[str, Any], program: SceneProgram, name: str) -> tuple[EditFile, dict[str, Any]]:
    """The demo edit file against ``program``'s own hash and the placement report of its moved object.

    Raises ``NotDemoReadyError`` when the scan is not demo-ready, and ``EditError`` when the file does not apply.
    """
    ranked = [int(i) for i in scan.get("ranked", [])]
    if not scan.get("demo_ready") or int(scan.get("n_evaluable", 0)) < 2 or len(ranked) < 2:
        raise NotDemoReadyError(NOT_READY)
    rows = {int(r["id"]): r for r in scan["objects"]}
    top, second = ranked[0], ranked[1]
    target = rows[top].get("move_target")
    if target is None:
        raise NotDemoReadyError(NOT_READY)
    edits = EditFile.model_validate(
        {
            "schema": "world2.edits/1",
            "scene": program.name,
            "name": name,
            "base_program_sha": program.sha(),
            "ops": [
                {"op": "move", "id": top, "to": {"pos": [float(x) for x in target]}},
                {"op": "remove", "id": second},
            ],
        }
    )
    after = apply_edits(program, edits)
    return edits, placement_report(after, [top])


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
