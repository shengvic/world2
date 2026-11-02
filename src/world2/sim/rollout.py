"""Rollouts: run a timeline in a World at a fixed frame rate, recording poses, actions and cameras."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from world2.common.camera import Camera, load_cameras, save_cameras
from world2.common.io import load_json, load_npz, save_json, save_npz
from world2.proxy.program import SceneProgram
from world2.sim.actions import Executor, FollowPath, Push, Timeline
from world2.sim.cameras import first_person_camera, fixed_camera, follow_camera, orbit_path
from world2.sim.occupancy import OccupancyGrid, occupancy_from_program
from world2.sim.planner import plan_path
from world2.sim.world import World


@dataclass
class RolloutConfig:
    fps: int = 12
    duration_s: float = 4.0
    camera: str = "follow"  # follow | first | orbit | fixed
    image_w: int = 96
    image_h: int = 72
    fov_x_deg: float = 70.0
    settle_s: float = 1.0
    seed: int = 0

    @property
    def n_frames(self) -> int:
        return int(round(self.duration_s * self.fps))


@dataclass
class Rollout:
    t: np.ndarray  # (T,)
    obj_pose: np.ndarray  # (T, n_obj, 7)
    robot_base: np.ndarray  # (T, 7)
    action: np.ndarray  # (T, A)
    cameras: list[Camera]
    object_ids: list[int]
    events: list[dict[str, Any]] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def n_frames(self) -> int:
        return int(self.t.shape[0])

    def save(self, out_dir: Path | str) -> Path:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        save_npz(
            out / "rollout.npz",
            t=self.t,
            obj_pose=self.obj_pose,
            robot_base=self.robot_base,
            action=self.action,
            object_ids=np.asarray(self.object_ids, dtype=np.int64),
        )
        save_cameras(out / "cameras.json", self.cameras)
        save_json(out / "meta.json", {"events": self.events, **self.meta})
        return out

    @classmethod
    def load(cls, out_dir: Path | str) -> Rollout:
        out = Path(out_dir)
        d = load_npz(out / "rollout.npz")
        meta = load_json(out / "meta.json")
        events = meta.pop("events", [])
        return cls(
            d["t"],
            d["obj_pose"],
            d["robot_base"],
            d["action"],
            load_cameras(out / "cameras.json"),
            [int(i) for i in d["object_ids"]],
            events,
            meta,
        )


CameraFn = Callable[[World, int], Camera]


def camera_fn_for(cfg: RolloutConfig, program: SceneProgram, rng: np.random.Generator) -> CameraFn:
    xmin, xmax, ymin, ymax = program.bounds()
    centre = np.array([(xmin + xmax) / 2, (ymin + ymax) / 2, 0.8])
    if cfg.camera == "orbit":
        radius = 0.35 * min(xmax - xmin, ymax - ymin)
        path = orbit_path(
            centre,
            radius,
            1.6,
            cfg.n_frames,
            cfg.image_w,
            cfg.image_h,
            cfg.fov_x_deg,
            start_deg=float(rng.uniform(0, 360)),
            sweep_deg=120.0,
        )
        return lambda world, k: path[min(k, len(path) - 1)]
    if cfg.camera == "fixed":
        eye = np.array([rng.uniform(xmin + 0.5, xmax - 0.5), rng.uniform(ymin + 0.5, ymax - 0.5), 1.8])
        cam = fixed_camera(eye, centre, cfg.image_w, cfg.image_h, cfg.fov_x_deg)
        return lambda world, k: cam
    if cfg.camera == "first":

        def _first(world: World, k: int) -> Camera:
            pos, yaw = world.robot_pose()
            return first_person_camera(pos, yaw, cfg.image_w, cfg.image_h, name=f"first_{k:05d}")

        return _first

    def _follow(world: World, k: int) -> Camera:
        pos, yaw = world.robot_pose()
        return follow_camera(pos, yaw, cfg.image_w, cfg.image_h, name=f"follow_{k:05d}", fov_x_deg=cfg.fov_x_deg)

    return _follow


def run_rollout(
    world: World, timeline: Timeline, cfg: RolloutConfig, camera_fn: CameraFn, meta: dict[str, Any] | None = None
) -> Rollout:
    ex = Executor(world, timeline, cfg.fps)
    n = cfg.n_frames
    n_obj = len(world.program.objects)
    obj_pose = np.zeros((n, n_obj, 7), dtype=np.float32)
    robot = np.zeros((n, 7), dtype=np.float32)
    action = np.zeros((n, Executor.ACTION_DIM), dtype=np.float32)
    cams: list[Camera] = []
    for k in range(n):
        obj_pose[k] = world.all_object_poses()
        robot[k] = world.robot_pose7()
        cams.append(camera_fn(world, k))
        action[k] = ex.frame()
    t = np.arange(n, dtype=np.float32) / cfg.fps
    return Rollout(
        t,
        obj_pose,
        robot,
        action,
        cams,
        [o.id for o in world.program.objects],
        ex.log,
        {"fps": cfg.fps, "camera": cfg.camera, "program_sha": world.program.sha(), **(meta or {})},
    )


def random_free_point(grid: OccupancyGrid, rng: np.random.Generator) -> np.ndarray:
    cells = grid.free_cells()
    rc = cells[rng.integers(len(cells))]
    return grid.cell_to_world((int(rc[0]), int(rc[1])))


def random_navigation_timeline(
    program: SceneProgram, world: World, cfg: RolloutConfig, rng: np.random.Generator, push_prob: float = 0.5
) -> tuple[Timeline, dict[str, Any]]:
    """Random start/goal navigation on A*, plus an optional random push of a dynamic object."""
    robot = program.robots[0] if program.robots else None
    radius = robot.radius if robot else 0.3
    grid = occupancy_from_program(program, resolution=0.1, inflate=radius + 0.05)
    tl = Timeline()
    info: dict[str, Any] = {}
    for _ in range(20):
        start = random_free_point(grid, rng)
        goal = random_free_point(grid, rng)
        if np.linalg.norm(goal - start) < 1.0:
            continue
        path = plan_path(grid, start, goal)
        if path is None or len(path) < 2:
            continue
        yaw0 = float(np.arctan2(*(path[1] - path[0])[::-1]))
        world.set_robot_pose(np.array([start[0], start[1], 0.0]), yaw0)
        tl.add(0.0, FollowPath([np.asarray(p) for p in path]))
        info.update({"start": start.tolist(), "goal": goal.tolist(), "path_len": len(path)})
        break
    dyn = program.dynamic_objects()
    if dyn and rng.uniform() < push_prob:
        o = dyn[rng.integers(len(dyn))]
        direction = rng.normal(size=2)
        direction /= np.linalg.norm(direction)
        impulse = np.array([direction[0], direction[1], 0.2]) * o.mass * rng.uniform(0.8, 2.0)
        tl.add(float(rng.uniform(0.2, cfg.duration_s * 0.5)), Push(o.id, impulse))
        info["push"] = o.id
    return tl, info
