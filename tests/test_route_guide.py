"""The constrained CEM still chooses the executed command. No simulator feedback in the guide."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from world2.jepa.planner import CemConfig, cem_plan
from world2.sim.occupancy import OccupancyGrid
from world2.sim.planner import plan_path
from world2.sim.robots import DiffDriveController
from world2.stages import load_stage_config


def _elbow() -> tuple[OccupancyGrid, list[np.ndarray]]:
    # A one-cell-wide corridor. Going straight toward the destination hits the inside corner.
    blocked = np.ones((18, 18), bool)
    blocked[2, 2:16] = False
    blocked[2:16, 15] = False
    grid = OccupancyGrid(np.zeros(2), 0.1, blocked)
    route = plan_path(grid, grid.cell_to_world((2, 2)), grid.cell_to_world((15, 15)))
    assert route is not None
    return grid, route


@pytest.mark.parametrize("guided", [False, True])
@pytest.mark.parametrize("enabled", [False, True])
def test_stage_attention_restores_the_caller_setting(guided: bool, enabled: bool) -> None:
    from torch.backends import mha

    from world2.stages import _planning_attention

    previous = mha.get_fastpath_enabled()
    try:
        mha.set_fastpath_enabled(enabled)
        with pytest.raises(RuntimeError, match="interrupted"), _planning_attention(guided):
            assert mha.get_fastpath_enabled() == (guided and enabled)
            raise RuntimeError("interrupted")
        assert mha.get_fastpath_enabled() == enabled
    finally:
        mha.set_fastpath_enabled(previous)


def test_route_guide_is_a_living_room_opt_in() -> None:
    assert load_stage_config("jepa_plan_eval", "living_room")["route_guidance"] is True
    assert not load_stage_config("jepa_plan_eval", "simroom").get("route_guidance", False)


@pytest.mark.parametrize("tubelet,fps", [(2, 12), (1, 6), (3, 18)])
def test_route_guide_keeps_a_clear_turn_with_a_hostile_ranking(tubelet: int, fps: int) -> None:
    from world2.jepa.route import RouteGuide

    grid, route = _elbow()
    start = np.r_[route[0], 0.0]
    yaw, radius, budget = -np.pi / 2, 0.25, 40
    ctrl = DiffDriveController()
    guide = RouteGuide(grid, route, yaw, ctrl, fps=fps, tubelet=tubelet, budget=budget, goal_radius=radius)
    rng = np.random.default_rng(9)
    turns = 0
    for step in range(budget):
        commands = guide.project(torch.from_numpy(rng.uniform(-1, 1, (96, 2)).astype(np.float32)))
        assert commands.abs().max() <= 1
        if step == 0:
            assert (commands[:, 0] == 0).all() and (commands[:, 1] > 0).all()
        # Always prefer the most extreme steering among the slowest feasible commands.
        index = int(torch.argmax(-commands[:, 0] + commands[:, 1].abs()))
        action = commands[index]
        guide.advance(action)
        v, w = action.tolist()
        assert v >= 0
        turns += int(v == 0)
        for _ in range(tubelet):
            start, yaw = ctrl.integrate(start, yaw, v * ctrl.max_v, w * ctrl.max_w, 1 / fps)
            assert grid.is_free(start[:2])
        if np.linalg.norm(start[:2] - route[-1]) < radius:
            break
    assert np.linalg.norm(start[:2] - route[-1]) < radius
    assert turns >= 2


def test_command_constraint_precedes_the_predictor_and_leaves_a_learned_choice() -> None:
    from world2.jepa.route import RouteGuide

    class SpeedModel:
        cfg = SimpleNamespace(action_dim=2)
        pose_head = None
        blocked_head = None

        def rollout_heads(self, ctx: torch.Tensor, actions: torch.Tensor) -> tuple[Any, None, None]:
            assert torch.all(actions[:, 0, 0] > 0)
            assert torch.all(actions[:, 0, :].abs() <= 1.0)
            return actions[:, :1, :1, None], None, None

    grid, route = _elbow()
    ctrl = DiffDriveController()
    guide = RouteGuide(grid, route, 0.0, ctrl, fps=12, tubelet=2, budget=40, goal_radius=0.5)
    cfg = CemConfig(horizon=1, n_samples=64, n_elite=8, n_iter=2, action_cost=0.0)
    first = []
    for target in (0.0, 1.0):
        plan = cem_plan(SpeedModel(), torch.zeros(1, 1, 1), torch.tensor([[target]]), cfg, project_first=guide.project)
        first.append(float(plan.actions[0, 0]))
    assert first[0] + 0.1 < first[1]


def test_clearance_rejects_diagonal_corner_cut_and_counts_the_map_boundary() -> None:
    from world2.jepa.route import clearance

    grid = OccupancyGrid(np.zeros(2), 0.1, np.zeros((3, 3), bool))
    a, b = grid.cell_to_world((0, 0)), grid.cell_to_world((2, 2))
    assert clearance(grid, a, b) == pytest.approx(0.05)
    grid.occupied[1, 0] = True
    assert clearance(grid, a, b) <= 1e-10
    assert clearance(grid, a, grid.cell_to_world((0, 2))) == pytest.approx(0.05)


def test_backward_travel_only_when_the_forward_route_cannot_fit() -> None:
    from world2.jepa.route import make_guide

    grid, _ = _elbow()
    a, b = grid.cell_to_world((2, 2)), grid.cell_to_world((2, 14))
    ctrl = DiffDriveController()
    for budget, reverse in ((25, False), (8, True)):
        guide = make_guide(grid, a, b, [a, b], np.pi, ctrl, fps=12, tubelet=2, budget=budget, goal_radius=0.2)
        assert guide.record()["reverse"] is reverse
        assert guide.reference_steps is not None and guide.reference_steps <= budget
        pos, yaw = a.copy(), np.pi
        for _ in range(budget):
            action = guide.project(torch.zeros((12, 2)))[-1]
            guide.advance(action)
            v, w = action.tolist()
            assert v <= 0 if reverse else v >= 0
            for _ in range(2):
                pos, yaw = ctrl.integrate(pos, yaw, v * ctrl.max_v, w * ctrl.max_w, 1 / 12)
                assert grid.is_free(pos)
            if np.linalg.norm(pos - b) < 0.2:
                break
        assert np.linalg.norm(pos - b) < 0.2


def test_unsafe_shortcut_uses_a_clear_route_and_disconnected_route_retires() -> None:
    from world2.jepa.route import make_guide

    grid, route = _elbow()
    a, b = route[0], route[-1]

    def guide_for_grid() -> Any:
        return make_guide(grid, a, b, [a, b], 0, DiffDriveController(), fps=12, tubelet=2, budget=40, goal_radius=0.2)

    guide = guide_for_grid()
    assert not guide.retired and len(guide.points) >= 3
    grid.occupied[2, 8] = True
    assert guide_for_grid().retired


def test_invalid_projection_rejected_before_rollout() -> None:
    model = SimpleNamespace(cfg=SimpleNamespace(action_dim=2), pose_head=None)
    with pytest.raises(ValueError, match="bounds"):
        cem_plan(model, torch.zeros(1, 1, 1), torch.zeros(1, 1), CemConfig(), project_first=lambda x: x + 3)


def test_submillimetre_residual_at_bend_does_not_spend_an_extra_turn() -> None:
    from world2.jepa.route import RouteGuide

    grid = OccupancyGrid(np.zeros(2), 0.1, np.zeros((16, 16), bool))
    ctrl = DiffDriveController()
    a = grid.cell_to_world((2, 2))
    b = a + [ctrl.max_v / 6 + 0.0009, 0]
    goal = b + [0, 0.9]
    # A rounded heading after a turn is accurate to 1e-8 rad. After one stride the bearing
    # of the nearby corner changes by >1e-6 rad, though the lateral error is only 1.3 nm.
    guide = RouteGuide(grid, [a, b, goal], 1e-8, ctrl, fps=12, tubelet=2, budget=12, goal_radius=0.5)
    assert guide.reference_steps == 12
    for _ in range(12):
        action = guide.project(torch.zeros(1, 2))[0]
        guide.advance(action)
    assert np.linalg.norm(guide.xy - goal) < 0.5


@pytest.mark.parametrize("tubelet,fps,offset", [(1, 6, 4e-6), (2, 12, -4e-6), (3, 18, 4e-6)])
def test_near_alignment_keeps_the_turn_budget_across_short_collinear_legs(
    tubelet: int, fps: int, offset: float
) -> None:
    from world2.jepa.route import RouteGuide

    # A turn leaves less than a micrometre of lateral error. The next straight section
    # has four waypoints. Paying for an extra in-place turn there would miss the goal.
    grid = OccupancyGrid(np.zeros(2), 0.1, np.zeros((60, 60), bool))
    a = np.array([3.0, 1.0])
    b = a + [np.sqrt(0.02), 0.0]
    heading = 3 * np.pi / 4
    vertices = [b + i * 0.1 * np.array([np.cos(heading), np.sin(heading)]) for i in range(1, 5)]
    goal = vertices[-1] + 1.61 * np.array([np.cos(heading + 0.12), np.sin(heading + 0.12)])
    pose, yaw = a.copy(), offset
    ctrl = DiffDriveController()
    budget = 24
    guide = RouteGuide(
        grid, [a, b, *vertices, goal], yaw, ctrl, fps=fps, tubelet=tubelet, budget=budget, goal_radius=0.5
    )
    assert guide.reference_steps == budget
    for _ in range(budget):
        action = guide.project(torch.zeros(1, 2))[0]
        guide.advance(action)
        v, w = action.tolist()
        for _ in range(tubelet):
            pose, yaw = ctrl.integrate(pose, yaw, v * ctrl.max_v, w * ctrl.max_w, 1 / fps)
            assert grid.is_free(pose)
        np.testing.assert_allclose(guide.xy, pose, rtol=0, atol=1e-12)
        if np.linalg.norm(pose - goal) < 0.5:
            break
    assert np.linalg.norm(pose - goal) < 0.5
