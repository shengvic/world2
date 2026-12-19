"""CPU study of A* passage through a known gap. Keeps the production planner unchanged."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from world2.common.io import save_json_strict
from world2.proxy.compile_mjcf import DIFFDRIVE_SIZE
from world2.proxy.program import RobotSpec, Room, SceneProgram, Wall
from world2.sim.occupancy import OccupancyGrid, occupancy_from_program
from world2.sim.planner import astar

PHASES = 20
WIDTHS_CM = range(60, 111)
CELLS_M = (0.10, 0.05, 0.025)
MARGINS_M = (0.0, 0.05, 0.10)


def doorway(width: float, vertical: bool, offset: float) -> SceneProgram:
    """Slide just the gap along the dividing wall, keeping the room and endpoints fixed."""
    room = Room.rectangle(0, 6, 0, 4)
    span = 4.0 if vertical else 6.0
    mid = span / 2 + offset

    def point(t: float) -> list[float]:
        return [3.0, t] if vertical else [t, 2.0]

    for a, b in ((0.0, mid - width / 2), (mid + width / 2, span)):
        room.walls.append(Wall(p0=point(a), p1=point(b), thickness=0.1))
    return SceneProgram(room=room, robots=[RobotSpec()])


def crossing(grid: OccupancyGrid, vertical: bool) -> bool:
    """Require the exact endpoints, and cross-check A* against four-connected free space.

    The planner forbids cutting corners, so each legal diagonal has an orthogonal alternative.
    """
    start, goal = ((1.5, 2.0), (4.5, 2.0)) if vertical else ((3.0, 1.0), (3.0, 3.0))
    s, t = (grid.world_to_cell(np.asarray(p)) for p in (start, goal))
    if not all(grid.is_free(np.asarray(p)) for p in (start, goal)):
        raise ValueError("an endpoint was obstructed")
    _, labels = cv2.connectedComponents((~grid.occupied).astype(np.uint8), connectivity=4)
    path = astar(grid, s, t)
    if (path is not None) != (labels[s] == labels[t]):
        raise ValueError("route and free-space connectivity disagree")
    if path is None:
        return False
    if path[0] != s or path[-1] != t or any(grid.occupied[p] for p in path):
        raise ValueError("invalid crossing")
    return True


def sweep(cell: float, margin: float, widths: range = WIDTHS_CM) -> dict[str, Any]:
    """Return route counts at each integer centimetre, split by wall orientation."""
    inflate = RobotSpec().radius + margin
    offsets = ((np.arange(PHASES) + 0.5) / PHASES - 0.5) * cell
    # For a given cell, orientation and margin the endpoints and grid frame never
    # move. Many subcell offsets rasterise to byte-identical occupancy maps.
    cache: dict[tuple[bool, bytes], bool] = {}
    counts: dict[str, list[int]] = {}
    for vertical, name in ((True, "vertical"), (False, "horizontal")):
        counts[name] = []
        for cm in widths:
            successes = 0
            for offset in offsets:
                program = doorway(cm / 100, vertical, float(offset))
                grid = occupancy_from_program(program, resolution=cell, inflate=inflate)
                key = (vertical, grid.occupied.tobytes())
                if key not in cache:
                    cache[key] = crossing(grid, vertical)
                successes += int(cache[key])
            counts[name].append(successes)
    totals = [v + h for v, h in zip(counts["vertical"], counts["horizontal"], strict=True)]
    return {
        "cell_m": cell,
        "margin_m": margin,
        "inflation_cells": int(np.ceil(inflate / cell)),
        "first_any_cm": next((w for w, n in zip(widths, totals, strict=True) if n), None),
        "first_all_cm": next((w for w, n in zip(widths, totals, strict=True) if n == 2 * PHASES), None),
        "distinct_grids_checked": len(cache),
        "routes": counts,
    }


def study() -> dict[str, Any]:
    return {
        "schema": "world2.door-width/1",
        "room_m": [6, 4],
        "wall_thickness_m": 0.1,
        "chassis_width_m": DIFFDRIVE_SIZE[1],
        "radius_m": RobotSpec().radius,
        "widths_cm": list(WIDTHS_CM),
        "offsets_per_orientation": PHASES,
        "offset_in_cells": "(i + 0.5) / 20 - 0.5, i = 0..19",
        "trials": len(WIDTHS_CM) * PHASES * 2 * len(CELLS_M) * len(MARGINS_M),
        "results": [sweep(cell, margin) for cell in CELLS_M for margin in MARGINS_M],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    cv2.setNumThreads(1)
    save_json_strict(parser.parse_args().out, study())
