"""An independently replayed drive must agree with its recorded route constraint and executed baseline."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from world2.eval.drive_breakdown import replay_episode
from world2.jepa.route import make_guide
from world2.sim.occupancy import OccupancyGrid
from world2.sim.robots import DiffDriveController


@pytest.fixture(autouse=True)
def _experiments(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))


def _case(yaw: float = 0.0) -> tuple[OccupancyGrid, dict[str, Any], dict[str, Any]]:
    grid = OccupancyGrid(np.zeros(2), 0.1, np.zeros((30, 30), bool))
    a, b = grid.cell_to_world((4, 4)), grid.cell_to_world((4, 18))
    timing = dict(fps=12, tubelet=2, max_steps=12, goal_radius=0.5)
    guide = make_guide(grid, a, b, [a, b], yaw, DiffDriveController(), fps=12, tubelet=2, budget=12, goal_radius=0.5)
    row: dict[str, Any] = {
        "goal": 0,
        "start_full": a.tolist(),
        "goal_full": b.tolist(),
        "yaw0_full": yaw,
        "action_trace": [],
        "astar_execution": {"kind": "executed", "success": False},
        "astar_path_m": 1.4,
        "path_corners": 0,
    }
    for _ in range(timing["max_steps"]):
        index = 0 if yaw and not row["action_trace"] else 1
        action = guide.project(torch.tensor([[1.0, 0.0], [0.7, 0.0]]))[index]
        guide.advance(action)
        row["action_trace"].append(action.tolist())
        if np.linalg.norm(guide.xy - b) < timing["goal_radius"]:
            break
    row["route_guidance"] = guide.record()
    row.update({k: v for k, v in replay_episode(grid, row, **timing).items() if k != "positions"})
    return grid, row, timing


@pytest.mark.parametrize("yaw", [0.0, 0.1])
def test_guidance_audit_replays_both_command_streams_and_emits_no_coordinates(yaw: float) -> None:
    from experiments.route_guidance import check_drive

    grid, row, timing = _case(yaw)
    result = check_drive(grid, grid, timing, row)
    assert result["reached"] and result["direct_reached"]
    assert result["decisions"] == len(row["action_trace"]) > result["direct_decisions"]
    assert result["non_reference"] > 0 and not result["astar_reached"]
    assert not {"start_full", "goal_full", "positions", "action_trace"} & result.keys()


def test_guidance_audit_rejects_changed_track_or_reference() -> None:
    from experiments.route_guidance import check_drive

    grid, row, timing = _case()
    original = deepcopy(row)
    original["yaw0_full"] = 0.01
    with pytest.raises(ValueError, match="pair"):
        check_drive(grid, grid, timing, row, original)
    row["route_guidance"]["non_reference"] -= 1
    with pytest.raises(ValueError, match="non_reference"):
        check_drive(grid, grid, timing, row)


def test_paired_control_requires_the_same_checkpoint_and_an_unguided_drive() -> None:
    from experiments.route_guidance import match_control

    _, row, _ = _case()
    common = dict(
        matched="run", predictor="weights", learn_receipt="receipt", protocol={}, goal_sampling={}, replay_inputs={}
    )
    guided = {**common, "change": {"route_guidance": True}, "planning": {"per_goal": [row]}}
    old = deepcopy(row)
    old.pop("route_guidance")
    block = {"per_goal": [old], "success_rate": 1.0, "total_blocked_moves": 0}
    control = {**common, "training": False, "change": {"route_guidance": False}, "planning": block}
    assert match_control(guided, control) == block
    for key in common:
        with pytest.raises(ValueError, match=key):
            match_control(guided, {**control, key: "different"})
    for change in ({"training": True}, {"change": {"route_guidance": True}}):
        with pytest.raises(ValueError):
            match_control(guided, {**control, **change})
    for change in ({"success_rate": 0.0}, {"total_blocked_moves": 1}, {"per_goal": [row]}):
        with pytest.raises(ValueError):
            match_control(guided, {**control, "planning": {**block, **change}})
