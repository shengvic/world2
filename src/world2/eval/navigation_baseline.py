"""Measured A* navigation using the same world, controller and collision grid as rollouts."""

from __future__ import annotations

from typing import Any

import numpy as np

from world2.proxy.program import SceneProgram
from world2.sim.actions import Executor, FollowPath, Timeline
from world2.sim.occupancy import OccupancyGrid
from world2.sim.planner import path_length, plan_path
from world2.sim.world import World


def execute_astar(
    program: SceneProgram,
    grid: OccupancyGrid,
    start: np.ndarray,
    goal: np.ndarray,
    yaw: float,
    *,
    fps: int,
    max_frames: int,
    goal_radius: float,
    settle_s: float = 0.0,
    record_route: bool = False,
) -> dict[str, Any]:
    """Execute a path with true-pose feedback and an explicit frame budget.

    A reachable path can fail under a short budget or when the controller gets
    stuck. Occupied endpoints are rejected, not snapped to nearby free cells.
    The source scene is unchanged. Every drive runs in a fresh simulator. For
    edit comparisons the caller supplies a grid built after the same settle.
    """
    if fps <= 0 or max_frames < 0 or not np.isfinite(goal_radius) or goal_radius <= 0:
        raise ValueError("fps and goal_radius must be positive; max_frames must be nonnegative")
    if not np.isfinite(settle_s) or settle_s < 0:
        raise ValueError("settle_s must be finite and nonnegative")
    start, goal = np.asarray(start, dtype=np.float64)[:2], np.asarray(goal, dtype=np.float64)[:2]
    if start.shape != (2,) or goal.shape != (2,) or not np.isfinite([*start, *goal, yaw]).all():
        raise ValueError("start, goal and yaw must be finite poses")
    distance = float(np.linalg.norm(goal - start))
    path = plan_path(grid, start, goal) if grid.is_free(start) and grid.is_free(goal) else None
    result: dict[str, Any] = {
        "kind": "executed",
        "localization": "gt",
        "reachable": path is not None,
        "success": False,
        "frames": 0,
        "max_frames": max_frames,
        "fps": fps,
        "final_dist": distance,
        "travelled_m": 0.0,
        "n_blocked_moves": 0,
        "n_replans": 0,
        "path_length_m": path_length(path) if path is not None else None,
    }
    if record_route:
        result["route_xy_m"] = None
        result["final_xy_m"] = None
    if path is None:
        return result
    world = World.from_program(program)
    if settle_s:
        world.settle(settle_s)
        result["settled_state_sha256"] = world.state_hash()
    world.set_robot_pose(np.array([*start, 0.0]), yaw)
    # The start is already occupied by the robot; pursue subsequent path points.
    waypoints = [np.array(p, dtype=np.float64) for p in path[1:]] or [goal.copy()]
    if record_route:
        # plan_path's first point is a cell centre. The controller actually starts
        # at the requested world position, including within a single cell.
        result["route_xy_m"] = [p.tolist() for p in (start, *waypoints)]
        result["path_length_m"] = path_length([start, *waypoints])
    action = FollowPath(waypoints, tolerance=min(0.15, goal_radius / 2))
    executor = Executor(world, Timeline().add(0, action), fps=fps, grid=grid)
    previous = start.copy()
    for _ in range(max_frames):
        if distance < goal_radius:
            break
        executor.frame()
        position = world.robot_pose()[0][:2]
        result["travelled_m"] += float(np.linalg.norm(position - previous))
        previous = position.copy()
        distance = float(np.linalg.norm(position - goal))
        result["frames"] += 1
    result.update(
        success=distance < goal_radius,
        final_dist=distance,
        n_blocked_moves=executor.n_blocked,
        n_replans=executor.n_replans,
    )
    if record_route:
        result["final_xy_m"] = previous.tolist()
    return result
