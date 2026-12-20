"""Offline navigation checks use the execution grid and the recorded frame budget."""

from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from world2.eval.navigation_baseline import execute_astar
from world2.eval.planning_eval import planning_grid
from world2.proxy.program import RobotSpec, Room, SceneProgram
from world2.sim.occupancy import OccupancyGrid


@pytest.fixture(autouse=True)
def _experiments(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))


def test_turn_first_only_stops_translation_while_steering() -> None:
    from experiments.goal_diagnosis import Steering

    normal, turn = Steering(False), Steering(True)
    start, target = np.zeros(3), np.array([1.0, 0.0])
    assert turn.command(start, 0.1, target) == normal.command(start, 0.1, target)
    v, w = normal.command(start, 0.6, target)
    assert v > 0 and w < 0
    assert turn.command(start, 0.6, target) == (0.0, w)


def test_crossing_checks_the_cells_between_free_endpoints() -> None:
    from experiments.goal_diagnosis import crosses

    grid = OccupancyGrid(np.zeros(2), 0.1, np.array([[False, True, False], [False] * 3]))
    a, b = np.array([0.05, 0.05]), np.array([0.25, 0.05])
    assert crosses(grid, a, b) and crosses(grid, b, a)
    assert not crosses(grid, a, a)
    assert not crosses(grid, a + [0, 0.1], b + [0, 0.1])


def test_reversals_count_linear_commands_across_turns_in_place() -> None:
    from experiments.goal_diagnosis import reversals

    actions = [[0.8, 1], [0.5, -1], [0, 1], [-0.2, 1], [-0.1, -1], [0.8, -1]]
    assert reversals(actions) == 2
    assert reversals(actions[:3]) == reversals([]) == 0


def test_visibility_trial_shortens_only_an_obstructed_intermediate_target() -> None:
    from experiments.goal_diagnosis import crosses, nearer_visible

    grid = OccupancyGrid(np.zeros(2), 0.1, np.zeros((4, 5), bool))
    grid.occupied[1, 1] = True
    start = np.array([0.05, 0.05])
    path = [start, np.array([0.05, 0.25]), np.array([0.45, 0.25])]
    assert nearer_visible(grid, path, start, 0.0) is None  # projection for replan check
    assert nearer_visible(grid, path, start, 0.15) is None  # clear intermediate
    assert nearer_visible(grid, path, start, 0.9) is None  # final goal
    assert nearer_visible(grid, path, np.array([0.15, 0.15]), 0.3) is None  # uncertain estimate
    alternative = nearer_visible(grid, path, start, 0.5)
    assert alternative is not None
    xy, _, final = alternative
    assert not final and not crosses(grid, start, xy)
    assert crosses(grid, start, xy + [grid.resolution / 2, 0])


def test_counterfactual_refuses_a_mismatched_baseline() -> None:
    from experiments.goal_diagnosis import compare_astar

    program = SceneProgram(room=Room.rectangle(-3, 3, -3, 3), robots=[RobotSpec()])
    grid = planning_grid(program)
    a, b = np.array([-1.05, 0.05]), np.array([1.05, 0.05])
    # A very short budget fails on clear floor. The longer drive must be counted separately.
    baseline = execute_astar(program, grid, a, b, 0.0, fps=12, max_frames=16, goal_radius=0.5)
    row = {"start_full": a, "goal_full": b, "yaw0_full": 0.0, "astar_execution": baseline}
    result = compare_astar(program, grid, row, 0.5)
    assert not result["baseline"]["success"] and not result["turn_first"]["success"]
    assert result["extended"]["success"] and result["extended"]["frames"] > 16
    assert result["baseline"]["blocked"] == 0
    baseline["final_dist"] += 0.1
    with pytest.raises(ValueError, match="final_dist"):
        compare_astar(program, grid, row, 0.5)


def test_trial_keeps_the_full_subset_and_checks_actions_and_intervention() -> None:
    from experiments.goal_diagnosis import verify_trial
    from world2.eval import drive_breakdown as replay

    grid = OccupancyGrid(np.zeros(2), 0.1, np.zeros((4, 20), bool))
    timing = dict(goal_radius=0.5, max_steps=2, fps=10, tubelet=2)
    row: dict[str, Any] = dict(
        goal=0,
        start_full=[0.15, 0.15],
        goal_full=[1.85, 0.15],
        yaw0_full=0.0,
        action_trace=[[0.5, 0.0], [0.4, 0.0]],
        n_replans=0,
    )
    measured = replay.replay_episode(grid, row, **timing)
    row.update({k: v for k, v in measured.items() if k != "positions"})
    metrics = {"protocol": {"localization": "deadreckon"}, "planning": {"per_goal": [row]}}
    base, alternative = deepcopy(row), deepcopy(row)
    clear = dict(free=True, terminal=False, obstructed=False, available=False, applied=False)
    hidden = dict(clear, obstructed=True, available=True)
    base["diagnostic"] = [clear, hidden]
    alternative["diagnostic"] = [clear, dict(hidden, applied=True)]
    trial = dict(protocol=metrics["protocol"], selected=[0], runs=dict(replay=[base], visible=[alternative]))
    result = verify_trial(grid, timing, metrics, [0], trial, "visible")
    assert result["visible"][0]["first_change"] == 1
    assert result["visible"][0]["same_actions"]
    assert "start_full" not in str(result)
    with pytest.raises(ValueError, match="subset"):
        verify_trial(grid, timing, metrics, [0, 1], trial, "visible")
    alternative["diagnostic"][1]["applied"] = False
    with pytest.raises(ValueError, match="intervention"):
        verify_trial(grid, timing, metrics, [0], trial, "visible")
    alternative["diagnostic"][1]["applied"] = True
    alternative["action_trace"][1][0] = -1
    with pytest.raises(replay.BreakdownRefusedError):
        verify_trial(grid, timing, metrics, [0], trial, "visible")
