"""Pick the room demo edit from a scan (S3 §5.4, Task 5): move the top-ranked object, remove the second.

Imports ``world2.proxy.edit`` and the scene program only (no renderer, no torch beyond what ``program.py`` loads).
"""

from __future__ import annotations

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
