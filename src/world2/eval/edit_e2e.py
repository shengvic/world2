"""The edit file of the CPU e2e run (S3 Task 4): one move, one remove and one add, picked by class."""

from __future__ import annotations

import numpy as np

from world2.proxy.edit import EditFile
from world2.proxy.program import SceneProgram

CRATE_SIZE_M = 0.3
BOX_MOVE_M = (0.6, 0.0)


def _first(program: SceneProgram, cls: str) -> int:
    ids = sorted(o.id for o in program.objects if o.cls == cls)
    if not ids:
        raise ValueError(f"build_e2e_edits: the program has no `{cls}`")
    return ids[0]


def clearance_cell(program: SceneProgram) -> list[float]:
    """Ruling 16b: the centre of the free cell of the drive planning grid (``edit_plan.drive_grids``, the grid the
    demo drive plans on) farthest from every occupied cell centre.

    Clearance is the Euclidean distance between cell centres; ties go to the lowest row, then the lowest column.
    """
    from world2.eval.edit_plan import drive_grids

    grid = drive_grids(program, None, follow=False)[0]
    free = grid.free_cells()
    busy = np.argwhere(grid.occupied)
    if len(free) == 0 or len(busy) == 0:
        raise ValueError("build_e2e_edits: the robot grid has no free cell, or no occupied cell")
    res = grid.resolution
    fc = (free[:, ::-1] + 0.5) * res  # (col, row) -> xy offsets from the origin
    oc = (busy[:, ::-1] + 0.5) * res
    clear = np.array([np.min(np.linalg.norm(oc - p, axis=1)) for p in fc])
    k = int(np.argmax(clear))  # free_cells is row-major, argmax keeps the first maximum
    x, y = grid.cell_to_world((int(free[k, 0]), int(free[k, 1])))
    return [float(x), float(y)]


def build_e2e_edits(program: SceneProgram, scene: str, name: str = "simroom-e2e") -> EditFile:
    """Move the first ``box`` by (0.6, 0) m, remove the first ``trash_bin``, add a 0.3 m dynamic ``crate``.

    The crate stands at the clearance-maximising free cell of the robot grid (ruling 16b), not in a doorway.
    """
    x, y = clearance_cell(program)
    return EditFile.model_validate(
        {
            "schema": "world2.edits/1",
            "scene": scene,
            "name": name,
            "base_program_sha": program.sha(),
            "ops": [
                {"op": "move", "id": _first(program, "box"), "by": {"dpos": list(BOX_MOVE_M)}},
                {"op": "remove", "id": _first(program, "trash_bin")},
                {
                    "op": "add",
                    "object": {
                        "name": "crate_e2e",
                        "cls": "crate",
                        "shape": {"type": "box", "size": [CRATE_SIZE_M] * 3},
                        "pose": {"pos": [x, y, CRATE_SIZE_M / 2]},
                        "mobility": "dynamic",
                    },
                },
            ],
        }
    )
