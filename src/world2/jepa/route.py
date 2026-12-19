"""Route constraints for the *first* action of receding-horizon CEM.

The score still comes from the predictor. The explicit map and command history bound the
actions offered to it. This assumes a known start and the kinematic differential drive.
"""

from __future__ import annotations

import numpy as np
import torch

from world2.sim.occupancy import OccupancyGrid
from world2.sim.planner import plan_path
from world2.sim.robots import DiffDriveController

_EPS = 1e-6  # float32 normalised commands can leave a sub-micrometre residual at a waypoint


def clearance(grid: OccupancyGrid, a: np.ndarray, b: np.ndarray) -> float:
    """L-infinity clearance of the whole segment to occupied cells and the map boundary.

    A segment and a square separate on x, y or the segment normal. Normalise the latter by
    its L1 norm so a square expanded by r gains exactly r on all three axes. A non-positive
    result includes corner contact, even when both endpoints are free.
    """
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    edge = grid.origin + grid.resolution * np.array(grid.shape[::-1])
    boundary = min(float((lo - grid.origin).min()), float((edge - hi).min()))
    centres = grid.origin + (np.argwhere(grid.occupied)[:, ::-1] + 0.5) * grid.resolution
    xy = np.maximum(lo - centres, centres - hi).max(axis=1)
    dx, dy = b - a
    normal = np.array([-dy, dx]) / max(abs(dx) + abs(dy), _EPS)
    gap = np.maximum(xy, np.abs((centres - a) @ normal))
    return min(boundary, float(gap.min(initial=np.inf)) - grid.resolution / 2)


def _wrap(angle: np.ndarray) -> np.ndarray:
    return (angle + np.pi) % (2 * np.pi) - np.pi


class RouteGuide:
    """Keep a feasible turn-and-advance continuation when there is one within the step budget."""

    def __init__(
        self,
        grid: OccupancyGrid,
        route: list[np.ndarray],
        yaw: float,
        ctrl: DiffDriveController,
        *,
        fps: int,
        tubelet: int,
        budget: int,
        goal_radius: float,
    ) -> None:
        if min(fps, tubelet, budget, goal_radius, ctrl.max_v, ctrl.max_w) <= 0 or not route:
            raise ValueError("route guidance needs a route and positive timing, limits and radius")
        self.xy = np.array(route[0], dtype=np.float64)
        self.yaw = float(yaw)
        self.stride = ctrl.max_v * tubelet / fps
        self.turn = ctrl.max_w * tubelet / fps
        self.frames = tubelet
        self.remaining = budget
        self.index = 0
        self.goal = route[-1]
        self.reserve_radius = 0.9 * goal_radius  # aim inside the scoring disc, including on the final frame
        self.points = [self.xy.copy()]
        self.widths: list[float] = []
        for point in route[1:]:
            if np.linalg.norm(point - self.points[-1]) <= _EPS:
                continue
            gap = clearance(grid, self.points[-1], point)
            if gap <= _EPS:
                break
            self.widths.append(min(grid.resolution, 0.8 * gap))
            self.points.append(point)
            if np.linalg.norm(point - self.goal) <= self.reserve_radius:
                break
        self.retired = not self.widths or bool(np.linalg.norm(self.points[-1] - self.goal) > self.reserve_radius)
        self.reverse = False
        self.reference_steps = int(self._steps(self.xy[None], np.array([yaw]))[0]) if not self.retired else None
        self.decisions = self.turns = self.curves = self.non_reference = self.choices = 0
        self._choice = False

    def try_reverse(self) -> None:
        """Avoid an unaffordable initial turn only if reversing the whole route would fit."""
        if self.reference_steps is not None and self.reference_steps > self.remaining:
            reverse_steps = int(self._steps(self.xy[None], np.array([self.yaw + np.pi]))[0])
            if reverse_steps <= self.remaining:
                self.reverse = True
                self.reference_steps = reverse_steps

    def _steps(self, xy: np.ndarray, yaw: np.ndarray) -> np.ndarray:
        """Cost of pure turns followed by straight legs from each proposed pose, in decisions."""
        if self.reverse:
            yaw = yaw + np.pi
        steps = np.zeros(len(xy))
        for i in range(self.index + 1, len(self.points)):
            point = self.points[i]
            delta = point - xy
            distance = np.linalg.norm(delta, axis=1)
            heading = np.where(distance <= _EPS, yaw, np.arctan2(delta[:, 1], delta[:, 0]))
            # A tiny remaining leg amplifies the bearing error from a rounded command.
            # Use the same lateral tolerance here and when proposing the next advance.
            tolerance = _EPS / np.clip(distance, _EPS, 1.0)
            if i == len(self.points) - 1:
                distance = np.maximum(0, distance - (self.reserve_radius - np.linalg.norm(point - self.goal)))
            angle = np.abs(_wrap(heading - yaw))
            steps += np.ceil(np.maximum(0, angle - tolerance) / self.turn)
            steps += np.ceil(np.maximum(0, distance - _EPS) / self.stride)
            xy, yaw = point[None], heading
        return steps

    def _motion(self, actions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Vectorised midpoint integration at every executor frame, using issued commands only."""
        v, w = actions.astype(np.float64).T
        rotation = w * self.turn
        mid = self.yaw + rotation[:, None] * ((np.arange(self.frames) + 0.5) / self.frames)
        delta = np.stack([np.cos(mid), np.sin(mid)], axis=2) * (v * self.stride / self.frames)[:, None, None]
        return self.xy + delta.cumsum(axis=1), _wrap(self.yaw + rotation)

    def project(self, samples: torch.Tensor) -> torch.Tensor:
        """Offer feasible speeds and curvatures, including a direct recovery command in row zero."""
        a, b = self.points[self.index : self.index + 2]
        dx, dy = b - self.xy
        distance = np.hypot(dx, dy)
        heading = self.yaw + (np.pi if self.reverse else 0)
        error = (np.arctan2(dy, dx) - heading + np.pi) % (2 * np.pi) - np.pi
        trim = 0.0
        if abs(error) * min(distance, 1.0) <= _EPS:
            # Keep the end of a short leg centred. A small sideways error can otherwise
            # grow over successive straight legs and cost a whole turn. Twice the
            # bearing error points the midpoint of the advance at the waypoint.
            if distance <= self.stride and _EPS < abs(error) <= self.turn / 2:
                trim = 2 * error / self.turn
            error = 0.0
        speed = min(1.0, distance / self.stride)
        turn = np.clip(error / self.turn, -1, 1)
        actions = samples.numpy().copy()
        v, w = actions.T
        if abs(error) > np.deg2rad(15) or (distance <= self.stride and abs(error) > _EPS):
            v[:] = 0
            w[:] = np.sign(turn) * np.minimum(abs(turn), np.maximum(0.5, np.abs(w)))
        elif distance <= self.stride:
            v[:], w[:] = speed, trim  # finish the leg before changing direction
        else:
            v[:] = np.maximum(0.5, np.abs(v))
            w[::2] = 0  # retain straight advances alongside curved samples
        actions[0] = (0, turn) if abs(error) > _EPS else (speed, trim)
        if self.reverse:
            v *= -1
        frames, yaw = self._motion(actions)
        # The corridor is convex. From any admitted position the robot can turn in place and
        # drive straight to b. Include intermediate frames, even on a curved command.
        leg = b - a
        along = np.clip(((frames - a) @ leg) / (leg @ leg), 0, 1)
        deviation = np.linalg.norm(frames - (a + along[..., None] * leg), axis=2)
        fits = deviation.max(axis=1) <= self.widths[self.index]
        costs = self._steps(frames[:, -1], yaw)
        # An over-budget route still runs. In that case require at least the reference's progress.
        fits &= costs <= max(self.remaining - 1, costs[0])
        actions[~fits] = actions[0]
        self._choice |= bool(np.any(np.abs(actions - actions[0]) > _EPS))
        self._reference = actions[0].copy()
        return torch.from_numpy(actions)

    def advance(self, action: torch.Tensor) -> None:
        """Consume the chosen first action once, after all CEM iterations and before execution."""
        command = action.numpy()
        positions, yaw = self._motion(command[None])
        self.xy, self.yaw = positions[0, -1], float(yaw[0])
        self.remaining -= 1
        self.decisions += 1
        self.choices += int(self._choice)
        self._choice = False
        self.turns += int(command[0] == 0)
        self.curves += int(command[0] != 0 and command[1] != 0)
        self.non_reference += int(np.any(np.abs(command - self._reference) > _EPS))
        if np.linalg.norm(self.xy - self.points[self.index + 1]) <= _EPS:
            self.index += 1

    def record(self) -> dict[str, int | bool | None]:
        return {
            "reference_steps": self.reference_steps,
            "reverse": self.reverse,
            "decisions": self.decisions,
            "decisions_with_choices": self.choices,
            "non_reference": self.non_reference,
            "turns": self.turns,
            "curves": self.curves,
            "retired": bool(self.retired),
        }


def make_guide(
    grid: OccupancyGrid,
    start: np.ndarray,
    goal: np.ndarray,
    path: list[np.ndarray],
    yaw: float,
    ctrl: DiffDriveController,
    *,
    fps: int,
    tubelet: int,
    budget: int,
    goal_radius: float,
) -> RouteGuide:
    """Join snapped margin endpoints to the real pair. Retry unsafe or long routes on the drive grid."""

    def build(points: list[np.ndarray]) -> RouteGuide:
        return RouteGuide(
            grid, [start, *points, goal], yaw, ctrl, fps=fps, tubelet=tubelet, budget=budget, goal_radius=goal_radius
        )

    guide = build(path)
    if guide.reference_steps is not None and guide.reference_steps <= budget:
        return guide
    raw = plan_path(grid, start, goal, simplify=False)
    if raw:
        points = [start]
        while raw:
            # Shortcut only segments whose *whole* width is clear, including diagonal corners.
            for j in reversed(range(len(raw))):
                if clearance(grid, points[-1], raw[j]) > _EPS:
                    points.append(raw[j])
                    raw = raw[j + 1 :]
                    break
            else:
                break
        other = build(points)
        if other.reference_steps is not None and (
            guide.reference_steps is None or other.reference_steps < guide.reference_steps
        ):
            guide = other
    guide.try_reverse()
    return guide
