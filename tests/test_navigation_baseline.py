"""A route is not a successful navigation episode until the controller executes it."""

import numpy as np
import pytest

from world2.capture.synthetic import SimRoomSpec, simroom_program
from world2.sim.occupancy import occupancy_from_program


def _empty_scene():  # type: ignore[no-untyped-def]
    program = simroom_program(SimRoomSpec(objects=[]))
    return program, occupancy_from_program(program, 0.1, inflate=0.35)


def test_reachable_goal_can_fail_when_execution_budget_is_too_short() -> None:
    from world2.eval.navigation_baseline import execute_astar

    program, grid = _empty_scene()
    result = execute_astar(
        program, grid, np.array([-1.0, 0]), np.array([1.0, 0]), 0.0, fps=12, max_frames=1, goal_radius=0.2
    )
    assert result["reachable"] and not result["success"]
    assert result["frames"] == 1 and result["final_dist"] > 1.8


def test_astar_executes_a_straight_route_and_preserves_source_program() -> None:
    from world2.eval.navigation_baseline import execute_astar

    program, grid = _empty_scene()
    before = program.model_dump()
    result = execute_astar(
        program, grid, np.array([-1.0, 0]), np.array([1.0, 0]), 0.0, fps=12, max_frames=100, goal_radius=0.2
    )
    assert result["success"] and result["final_dist"] < 0.2
    assert result["travelled_m"] > 1.8 and result["n_blocked_moves"] == 0
    assert program.model_dump() == before


def test_astar_scores_arrival_on_last_frame() -> None:
    from world2.eval.navigation_baseline import execute_astar

    program, grid = _empty_scene()
    result = execute_astar(
        program, grid, np.array([-1.0, 0]), np.array([0.0, 0]), 0.0, fps=1, max_frames=1, goal_radius=0.3
    )
    assert result["success"] and result["frames"] == 1
    assert result["final_dist"] == pytest.approx(0.2)
    at_goal = execute_astar(program, grid, np.zeros(2), np.zeros(2), 0.0, fps=12, max_frames=0, goal_radius=0.3)
    assert at_goal["success"] and at_goal["frames"] == 0


def test_astar_executes_around_an_obstacle() -> None:
    from world2.eval.navigation_baseline import execute_astar

    program = simroom_program(SimRoomSpec(objects=["table"]))
    grid = occupancy_from_program(program, 0.1, inflate=0.35)
    result = execute_astar(
        program, grid, np.array([-1.7, -0.4]), np.array([1.7, -0.4]), 0.0, fps=12, max_frames=240, goal_radius=0.3
    )
    assert result["reachable"] and result["success"], result
    assert result["path_length_m"] > 3.4


def test_astar_rejects_an_occupied_endpoint_instead_of_snapping_it() -> None:
    from world2.eval.navigation_baseline import execute_astar

    program = simroom_program(SimRoomSpec(objects=["table"]))
    grid = occupancy_from_program(program, 0.1, inflate=0.35)
    result = execute_astar(
        program, grid, np.array([-1.7, -0.4]), np.array([0.0, -0.4]), 0.0, fps=12, max_frames=100, goal_radius=0.3
    )
    assert not result["reachable"] and not result["success"] and result["frames"] == 0


@pytest.mark.parametrize("goal_x,radius,closest", [(0.0, 0.65, 0.6), (-0.8, 0.05, 0.0)])
def test_planning_scores_every_frame_and_reports_executed_baseline(
    goal_x: float, radius: float, closest: float
) -> None:
    from world2.capture.synthetic import make_simroom
    from world2.eval.planning_eval import planning_success
    from world2.jepa.encoder import TinyEncoder
    from world2.jepa.planner import CemConfig
    from world2.jepa.predictor import ActionConditionedPredictor, PredictorConfig
    from world2.render.backend import CpuSplatRenderer
    from world2.render.compositor import SceneAssets

    room = make_simroom(SimRoomSpec(objects=[], spacing=0.5, image_w=16, image_h=12, n_ring=4, n_corner=0))
    model = ActionConditionedPredictor(PredictorConfig(latent_dim=8, n_tokens=4, d_model=16, n_layers=1, n_heads=2))
    result = planning_success(
        room.program,
        SceneAssets.from_program(room.program, room.gaussians, spacing=0.5),
        CpuSplatRenderer(),
        TinyEncoder(latent_dim=8, size=16, tubelet=2, grid=(2, 2)),
        model,
        None,
        goals=[(np.array([-1.0, 0]), np.array([goal_x, 0]))],
        yaw_noise=0,
        max_steps=1,
        fps=4,
        goal_radius=radius,
        context=1,
        clip_len=2,
        image=(16, 12),
        cem=CemConfig(horizon=1, n_samples=2, n_elite=2, n_iter=1, action_low=[1, 0], action_high=[1, 0]),
    )
    assert result["success_rate"] == 1.0  # reaching on either frame of the action counts
    assert result["per_goal"][0]["closest"] == pytest.approx(closest)
    assert result["astar_baseline_kind"] == "executed"
    baseline = result["per_goal"][0]["astar_execution"]
    assert baseline["max_frames"] == 2 and baseline["fps"] == 4
    assert result["astar_success_rate"] == float(baseline["success"])
