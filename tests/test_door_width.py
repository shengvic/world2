"""An exact gap can be too narrow for a rasterised, inflated grid."""

from pathlib import Path

import numpy as np
import pytest

from world2.eval.planning_eval import planning_grid
from world2.sim.occupancy import occupancy_from_program


def test_offset_sweep_matches_the_production_grid(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from experiments.door_width import doorway, sweep

    for vertical in (True, False):
        room = doorway(0.82, vertical, 0.02)
        grid = planning_grid(room)
        raw = occupancy_from_program(room, resolution=0.1, inflate=0.35)
        assert grid.resolution == 0.1 and np.array_equal(grid.occupied, raw.occupied)
    widths = range(82, 101)
    original = sweep(0.1, 0.05, widths)
    assert original["first_any_cm"] == 91 and original["first_all_cm"] == 100
    for counts in original["routes"].values():
        assert counts[0] == 0 and counts[95 - 82] == 10 and counts[-1] == 20
    assert original["routes"] == sweep(0.1, 0.10, widths)["routes"]
    fine = sweep(0.05, 0.05, range(82, 83))
    assert fine["routes"] == {"vertical": [20], "horizontal": [20]}
