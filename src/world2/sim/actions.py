"""Scripted actions and a frame-rate executor (robot navigation + object events)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Union

import numpy as np

from world2.sim.occupancy import OccupancyGrid
from world2.sim.planner import plan_path
from world2.sim.robots import DiffDriveController
from world2.sim.world import World


@dataclass
class Wait:
    duration: float


@dataclass
class MoveTo:
    target: np.ndarray
    tolerance: float = 0.15


@dataclass
class FollowPath:
    waypoints: list[np.ndarray]
    tolerance: float = 0.15


@dataclass
class Drive:
    """Open-loop base command for ``duration`` seconds: ``v`` / ``w`` are fractions of the
    controller's ``max_v`` / ``max_w`` in [-1, 1] (0, 0 = stand still)."""

    v: float
    w: float
    duration: float


@dataclass
class Push:
    object_id: int
    impulse: np.ndarray  # N·s


@dataclass
class Throw:
    object_id: int
    velocity: np.ndarray  # m/s


@dataclass
class SetJoint:
    object_id: int
    value: float


@dataclass
class Freeze:
    duration: float  # bullet time: cameras move, physics stands still


Action = Union[Wait, MoveTo, FollowPath, Drive, Push, Throw, SetJoint, Freeze]  # noqa: UP007


@dataclass
class Timeline:
    events: list[tuple[float, Action]] = field(default_factory=list)

    def add(self, t: float, action: Action) -> Timeline:
        self.events.append((float(t), action))
        self.events.sort(key=lambda e: e[0])
        return self

    def describe(self) -> list[dict[str, object]]:
        out = []
        for t, a in self.events:
            d: dict[str, object] = {"t": t, "type": type(a).__name__}
            for k, v in vars(a).items():
                d[k] = (
                    v.tolist()
                    if isinstance(v, np.ndarray)
                    else ([x.tolist() for x in v] if isinstance(v, list) and v and isinstance(v[0], np.ndarray) else v)
                )
            out.append(d)
        return out


class Executor:
    """Advances the world one frame at a time; returns the normalised robot action per frame.

    ``grid`` (the robot's inflated occupancy grid) makes the base collision-checked: a step whose
    new position is not on a free cell keeps the position and applies only the rotation, so a
    controller facing a wall can still turn away. The recorded action stays the commanded one.
    A ``FollowPath`` whose step was blocked re-plans its remaining path from the current position
    on ``grid`` (``n_replans``): the controller cuts corners while turning, and on mipnerf360_room
    42 of the 94 v5 A* rollouts stood against an obstacle for 40–59 of their 60 frames."""

    ACTION_DIM = 2

    def __init__(
        self,
        world: World,
        timeline: Timeline,
        fps: int = 12,
        controller: DiffDriveController | None = None,
        grid: OccupancyGrid | None = None,
    ) -> None:
        self.world = world
        self.timeline = timeline
        self.fps = fps
        self.ctrl = controller or DiffDriveController()
        self.grid = grid
        self.pending = list(timeline.events)
        self.task: Action | None = None
        self.task_until = 0.0
        self.frozen_until = -1.0
        self.frame_idx = 0
        self.n_blocked = 0
        self.n_replans = 0
        self.last_blocked = False  # the latest ``frame()`` kept the position because its move was blocked
        self.log: list[dict[str, object]] = []

    @property
    def t(self) -> float:
        return self.frame_idx / self.fps

    def _apply_now(self, action: Action) -> None:
        w = self.world
        if isinstance(action, Push):
            w.push(action.object_id, np.asarray(action.impulse))
        elif isinstance(action, Throw):
            w.set_object_velocity(action.object_id, np.asarray(action.velocity))
        elif isinstance(action, SetJoint):
            w.set_joint(action.object_id, action.value)
        elif isinstance(action, Freeze):
            self.frozen_until = self.t + action.duration
        elif isinstance(action, (Wait, Drive)):
            self.task, self.task_until = action, self.t + action.duration
        else:  # MoveTo / FollowPath
            self.task = action
        self.log.append({"frame": self.frame_idx, "t": self.t, "type": type(action).__name__})

    def _robot_command(self) -> tuple[float, float]:
        if self.world.robot_mocap < 0 or self.task is None:
            return 0.0, 0.0
        pos, yaw = self.world.robot_pose()
        if isinstance(self.task, Wait):
            if self.t >= self.task_until - 1e-6:
                self.task = None
            return 0.0, 0.0
        if isinstance(self.task, Drive):
            if self.t >= self.task_until - 1e-6:
                self.task = None
                return 0.0, 0.0
            return self.task.v * self.ctrl.max_v, self.task.w * self.ctrl.max_w
        if isinstance(self.task, MoveTo):
            if np.linalg.norm(self.task.target[:2] - pos[:2]) < self.task.tolerance:
                self.task = None
                return 0.0, 0.0
            return self.ctrl.command(pos, yaw, self.task.target)
        if isinstance(self.task, FollowPath):
            if self.last_blocked and self.grid is not None and self.task.waypoints:
                # the straight line to the next waypoint crosses an obstacle (the controller drifted
                # off the A* path while turning): plan again from where the robot actually is
                goal = np.asarray(self.task.waypoints[-1])[:2]
                new = plan_path(self.grid, pos[:2], goal)
                self.n_replans += 1
                if new is None or len(new) < 2:
                    self.task = None
                    return 0.0, 0.0
                self.task.waypoints = [np.asarray(p, dtype=np.float64) for p in new[1:]]
            while (
                self.task.waypoints
                and np.linalg.norm(np.asarray(self.task.waypoints[0])[:2] - pos[:2]) < self.task.tolerance
            ):
                self.task.waypoints.pop(0)
            if not self.task.waypoints:
                self.task = None
                return 0.0, 0.0
            return self.ctrl.command(pos, yaw, np.asarray(self.task.waypoints[0]))
        return 0.0, 0.0

    def frame(self) -> np.ndarray:
        """Apply due events, move the robot for 1/fps s, step physics (unless frozen). Returns action."""
        while self.pending and self.pending[0][0] <= self.t + 1e-9:
            _, action = self.pending.pop(0)
            self._apply_now(action)
        v, w = self._robot_command()
        dt = 1.0 / self.fps
        self.last_blocked = False
        if self.world.robot_mocap >= 0 and (v != 0.0 or w != 0.0):
            pos, yaw = self.world.robot_pose()
            pos2, yaw2 = DiffDriveController.integrate(pos, yaw, v, w, dt)
            if self.grid is not None and not self.grid.is_free(pos2[:2]):
                self.n_blocked += 1
                self.last_blocked = True
                pos2 = pos
            self.world.set_robot_pose(pos2, yaw2)
        if self.t >= self.frozen_until:
            self.world.advance(dt)
        self.frame_idx += 1
        return np.array([v / self.ctrl.max_v, w / self.ctrl.max_w], dtype=np.float32)

    @property
    def idle(self) -> bool:
        return self.task is None and not self.pending
