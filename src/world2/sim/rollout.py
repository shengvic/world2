"""Rollouts: run a timeline in a World at a fixed frame rate, recording poses, actions and cameras."""

from __future__ import annotations

from collections.abc import Callable, Collection
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path
from typing import Any, Literal, overload

import numpy as np

from world2.common.camera import Camera, load_cameras, save_cameras
from world2.common.io import load_json, load_npz, save_json, save_npz
from world2.proxy.program import SceneProgram
from world2.sim.actions import Drive, Executor, FollowPath, Push, Timeline
from world2.sim.cameras import first_person_camera, fixed_camera, follow_camera, orbit_path
from world2.sim.occupancy import OccupancyGrid, occupancy_from_program
from world2.sim.planner import plan_path
from world2.sim.robots import DiffDriveController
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
    # action policy mix (``sample_timeline``): A* goal-directed navigation vs a random walk of
    # forward / arc / turn-in-place / stop segments. The first 300 rollouts on mipnerf360_room
    # were A*-only with the robot facing its path: angular action non-zero in 4 % of steps and
    # full speed in 61 %, so the predictor never learned heading changes (docs/03 M4).
    astar_frac: float = 0.4  # fraction of rollouts that follow an A* path (the rest random-walk)
    random_heading: bool = True  # A* rollouts start at a uniform random heading (turn first)
    turn_frac: float = 0.15  # random walk: probability of a turn-in-place segment
    arc_frac: float = 0.2  # random walk: probability of an arc (drive + turn) segment
    stop_frac: float = 0.1  # random walk: probability of a stop segment
    reverse_prob: float = 0.1  # random walk: a forward segment drives backwards with this probability
    # deliberate blocked segments (ADR-013): with probability ``blocked_frac`` a rollout is a random
    # walk whose ``press_prob`` share of segments turns toward the nearest occupied cell of the
    # robot's grid, drives at it and keeps pushing for ``press_frames`` frames once the executor
    # blocks the move, so the recorded rollout carries blocked steps (the robot stands still under a
    # forward action) — the labels of the predictor's blocked-step head. 0 = the v5 mix (no blocked
    # step ever: walks are pre-simulated collision-free and A* follows free cells).
    blocked_frac: float = 0.0
    press_prob: float = 0.6  # press rollouts: probability that a segment is a press (≥ 1 per rollout)
    press_frames: tuple[int, int] = (6, 18)  # frames to keep pushing once blocked (inclusive range)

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
    # (T,) per frame: the executor kept the robot's position because the commanded move was blocked
    # (only the rotation was applied); zeros when the rollout predates the flag (before 2026-11-08)
    blocked: np.ndarray | None = None

    @property
    def n_frames(self) -> int:
        return int(self.t.shape[0])

    def blocked_flags(self) -> np.ndarray:
        return self.blocked.astype(bool) if self.blocked is not None else np.zeros(self.n_frames, dtype=bool)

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
            blocked=self.blocked_flags(),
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
            d["blocked"].astype(bool) if "blocked" in d else None,
        )


CameraFn = Callable[[World, int], Camera]

CAMERA_CLEARANCE = 0.15  # m: cameras keep this distance from walls and object footprints


def camera_grid(
    program: SceneProgram,
    blocked: OccupancyGrid | None = None,
    *,
    eye_z: float | None = None,
    always: Collection[int] = (),
) -> OccupancyGrid:
    """Floor cells a camera may stand above: inside the room and off every object footprint
    (inflated by ``CAMERA_CLEARANCE``). Real rooms put furniture and walls where a naive follow /
    orbit eye would be (seen on mipnerf360_room: follow camera behind a wall, orbit through a
    curtain box), so every camera eye is pulled toward its target until it is on a free cell.

    ``eye_z`` (opt-in, the edit stage): only boxes whose z range meets ``eye_z ± CAMERA_CLEARANCE``
    count, plus the ids in ``always``; ``None`` counts every footprint (today's grid)."""
    band = None if eye_z is None else (eye_z - CAMERA_CLEARANCE, eye_z + CAMERA_CLEARANCE)
    return occupancy_from_program(
        program, resolution=0.1, inflate=CAMERA_CLEARANCE, blocked=blocked, z_band=band, always=always
    )


@overload
def free_eye(
    grid: OccupancyGrid, eye: np.ndarray, towards: np.ndarray, step: float = ..., *, fallback: Literal[True] = ...
) -> np.ndarray: ...


@overload
def free_eye(
    grid: OccupancyGrid, eye: np.ndarray, towards: np.ndarray, step: float = ..., *, fallback: bool
) -> np.ndarray | None: ...


def free_eye(
    grid: OccupancyGrid, eye: np.ndarray, towards: np.ndarray, step: float = 0.1, *, fallback: bool = True
) -> np.ndarray | None:
    """Move ``eye`` horizontally toward ``towards`` until its cell is free (height unchanged).

    With no free cell on the way the eye lands on ``towards`` (``fallback``) or ``None`` is returned."""
    e = np.asarray(eye, dtype=np.float64).copy()
    t = np.asarray(towards, dtype=np.float64)[:2]
    d = t - e[:2]
    n = float(np.linalg.norm(d))
    if n < 1e-9:
        return e
    u = d / n
    travelled = 0.0
    while not grid.is_free(e[:2]) and travelled + step < n:
        e[:2] += u * step
        travelled += step
    if not grid.is_free(e[:2]):
        if not fallback:
            return None
        e[:2] = t
    return e


def camera_fn_for(
    cfg: RolloutConfig,
    program: SceneProgram,
    rng: np.random.Generator,
    blocked: OccupancyGrid | None = None,
    *,
    follow_grid: OccupancyGrid | None = None,
) -> CameraFn:
    """``blocked``: extra floor cells cameras avoid (``coverage_grid``: regions the capture never saw).
    ``follow_grid``: the grid the follow camera reads instead of ``camera_grid`` (the edit stage's
    eye-height grid); other camera modes ignore it."""
    xmin, xmax, ymin, ymax = program.bounds()
    grid = camera_grid(program, blocked)
    free = grid.free_cells()
    if len(free):  # centroid of the free floor (the room's bounds centre may sit in furniture)
        mean_rc = free.mean(0)
        centre = np.array(
            [
                grid.origin[0] + (mean_rc[1] + 0.5) * grid.resolution,
                grid.origin[1] + (mean_rc[0] + 0.5) * grid.resolution,
                0.8,
            ]
        )
    else:
        centre = np.array([(xmin + xmax) / 2, (ymin + ymax) / 2, 0.8])
    if cfg.camera == "orbit":
        radius = 0.35 * min(xmax - xmin, ymax - ymin)
        path = orbit_path(  # eye 1.5 m up looking at 1.1 m: a shallow look-down keeps the room, not the floor, in view
            np.array([centre[0], centre[1], 1.1]),
            radius,
            1.5,
            cfg.n_frames,
            cfg.image_w,
            cfg.image_h,
            cfg.fov_x_deg,
            start_deg=float(rng.uniform(0, 360)),
            sweep_deg=120.0,
        )
        path = [
            Camera.look_at(
                c.name,
                free_eye(grid, c.position, centre),
                np.array([centre[0], centre[1], 1.1]),
                cfg.image_w,
                cfg.image_h,
                cfg.fov_x_deg,
            )
            for c in path
        ]
        return lambda world, k: path[min(k, len(path) - 1)]
    if cfg.camera == "fixed":
        xy = random_free_point(grid, rng) if len(free) else centre[:2]
        eye = np.array([xy[0], xy[1], 1.8])
        cam = fixed_camera(eye, centre, cfg.image_w, cfg.image_h, cfg.fov_x_deg)
        return lambda world, k: cam
    if cfg.camera == "first":

        def _first(world: World, k: int) -> Camera:
            pos, yaw = world.robot_pose()
            return first_person_camera(pos, yaw, cfg.image_w, cfg.image_h, name=f"first_{k:05d}")

        return _first

    fgrid = grid if follow_grid is None else follow_grid

    def _follow(world: World, k: int) -> Camera:
        pos, yaw = world.robot_pose()
        name = f"follow_{k:05d}"
        cam = follow_camera(pos, yaw, cfg.image_w, cfg.image_h, name=name, fov_x_deg=cfg.fov_x_deg)
        if fgrid.is_free(cam.position[:2]):
            return cam
        # pull the eye toward the robot (whose cell is free at the camera clearance) and keep the view
        eye = free_eye(fgrid, cam.position, pos)
        target = np.array([pos[0] + 0.5 * np.cos(yaw), pos[1] + 0.5 * np.sin(yaw), pos[2] + 0.4])
        return Camera.look_at(name, eye, target, cfg.image_w, cfg.image_h, cfg.fov_x_deg)

    return _follow


def run_rollout(
    world: World,
    timeline: Timeline,
    cfg: RolloutConfig,
    camera_fn: CameraFn,
    meta: dict[str, Any] | None = None,
    grid: OccupancyGrid | None = None,
) -> Rollout:
    """``grid``: the robot's inflated occupancy grid (``robot_grid``); with it the base never
    enters an occupied cell (blocked steps keep the position and only rotate)."""
    ex = Executor(world, timeline, cfg.fps, grid=grid)
    n = cfg.n_frames
    n_obj = len(world.program.objects)
    obj_pose = np.zeros((n, n_obj, 7), dtype=np.float32)
    robot = np.zeros((n, 7), dtype=np.float32)
    action = np.zeros((n, Executor.ACTION_DIM), dtype=np.float32)
    blocked = np.zeros(n, dtype=bool)
    cams: list[Camera] = []
    for k in range(n):
        obj_pose[k] = world.all_object_poses()
        robot[k] = world.robot_pose7()
        cams.append(camera_fn(world, k))
        action[k] = ex.frame()
        blocked[k] = ex.last_blocked  # frame k's move (robot_base[k] → [k+1]) was refused: the pose stays
    t = np.arange(n, dtype=np.float32) / cfg.fps
    return Rollout(
        t,
        obj_pose,
        robot,
        action,
        cams,
        [o.id for o in world.program.objects],
        ex.log,
        {
            "fps": cfg.fps,
            "camera": cfg.camera,
            "program_sha": world.program.sha(),
            "n_blocked_steps": ex.n_blocked,
            "n_replans": ex.n_replans,
            **(meta or {}),
        },
        blocked,
    )


def random_free_point(grid: OccupancyGrid, rng: np.random.Generator) -> np.ndarray:
    cells = grid.free_cells()
    rc = cells[rng.integers(len(cells))]
    return grid.cell_to_world((int(rc[0]), int(rc[1])))


def robot_grid(
    program: SceneProgram, blocked: OccupancyGrid | None = None, *, clearance: float | None = None
) -> OccupancyGrid:
    """Occupancy at the robot's clearance (its radius + 5 cm) over walls, object footprints and
    ``blocked`` cells (``coverage_grid``): where the base may stand.

    ``clearance`` (opt-in, the edit stage): only boxes whose bottom is at or under it count (a box
    floating above the robot's body does not block the base); ``None`` counts every footprint."""
    robot = program.robots[0] if program.robots else None
    radius = robot.radius if robot else 0.3
    band = None if clearance is None else (-np.inf, clearance)
    return occupancy_from_program(program, resolution=0.1, inflate=radius + 0.05, blocked=blocked, z_band=band)


def _random_push(
    program: SceneProgram,
    cfg: RolloutConfig,
    rng: np.random.Generator,
    tl: Timeline,
    info: dict[str, Any],
    push_prob: float,
) -> None:
    dyn = program.dynamic_objects()
    if dyn and rng.uniform() < push_prob:
        o = dyn[rng.integers(len(dyn))]
        direction = rng.normal(size=2)
        direction /= np.linalg.norm(direction)
        impulse = np.array([direction[0], direction[1], 0.2]) * o.mass * rng.uniform(0.8, 2.0)
        tl.add(float(rng.uniform(0.2, cfg.duration_s * 0.5)), Push(o.id, impulse))
        info["push"] = o.id


def random_navigation_timeline(
    program: SceneProgram,
    world: World,
    cfg: RolloutConfig,
    rng: np.random.Generator,
    push_prob: float = 0.5,
    blocked: OccupancyGrid | None = None,
    grid: OccupancyGrid | None = None,
) -> tuple[Timeline, dict[str, Any]]:
    """Random start/goal navigation on A*, plus an optional random push of a dynamic object.
    ``blocked``: extra floor cells the robot avoids (``coverage_grid``). With
    ``cfg.random_heading`` the robot starts at a uniform random heading and turns onto the path
    first (run the rollout with ``grid`` so the turn-while-driving never clips an obstacle)."""
    grid = grid or robot_grid(program, blocked)
    tl = Timeline()
    info: dict[str, Any] = {"policy": "astar"}
    # keep the longest plannable path among a few random start/goal pairs so the robot drives for
    # most of the rollout (real rooms leave small free pockets: mipnerf360_room has ≈ 5 m² at the
    # robot's clearance, so a fixed distance threshold is never met there)
    xmin, xmax, ymin, ymax = program.bounds()
    target_len = max(1.0, min(3.0, 0.35 * max(xmax - xmin, ymax - ymin)))
    best: tuple[float, np.ndarray, np.ndarray, list[np.ndarray]] | None = None
    for attempt in range(40):
        start = random_free_point(grid, rng)
        goal = random_free_point(grid, rng)
        if np.linalg.norm(goal - start) < 1.0:
            continue
        path = plan_path(grid, start, goal)
        if path is None or len(path) < 2:
            continue
        pts = [np.asarray(p, dtype=np.float64) for p in path]
        length = float(sum(np.linalg.norm(b - a) for a, b in pairwise(pts)))
        if best is None or length > best[0]:
            best = (length, start, goal, pts)
        if length >= target_len or (attempt >= 12 and best is not None):
            break
    if best is not None:
        length, start, goal, pts = best
        path_yaw = float(np.arctan2(*(pts[1] - pts[0])[::-1]))
        yaw0 = path_yaw
        t_follow = 0.0
        if cfg.random_heading:
            yaw0 = float(rng.uniform(-np.pi, np.pi))
            # turn in place onto the path first (at the maximum rate, frame-aligned): the controller
            # otherwise drives while turning and drifts off the path, after which the straight line
            # to the next waypoint can cross an obstacle and the robot stands blocked (v5: 42 of 94
            # A* rollouts on mipnerf360_room); the executor also re-plans when a step is blocked
            ctrl = DiffDriveController()
            dyaw = (path_yaw - yaw0 + np.pi) % (2 * np.pi) - np.pi
            turn_frames = int(round(abs(dyaw) * cfg.fps / ctrl.max_w))
            if turn_frames > 0:
                t_follow = turn_frames / cfg.fps
                tl.add(0.0, Drive(0.0, float(np.sign(dyaw)), t_follow))
        world.set_robot_pose(np.array([start[0], start[1], 0.0]), yaw0)
        tl.add(t_follow, FollowPath(pts))
        info.update(
            {
                "start": start.tolist(),
                "goal": goal.tolist(),
                "yaw0": round(yaw0, 4),
                "turn_s": round(t_follow, 3),
                "path_len": len(pts),
                "path_m": round(length, 3),
            }
        )
    _random_push(program, cfg, rng, tl, info, push_prob)
    return tl, info


def obstacle_heading(
    grid: OccupancyGrid,
    xy: np.ndarray,
    rng: np.random.Generator,
    max_m: float = 3.0,
    tries: int = 8,
    min_m: float = 0.3,
    yaw: float | None = None,
    turn_rad_per_frame: float = 0.15,
    step_m_per_frame: float = 0.05,
) -> float | None:
    """A heading from ``xy`` along which the robot's grid becomes occupied within ``max_m``:
    ``tries`` random headings are ray-marched and the cheapest one is returned — fewest frames of
    turning from ``yaw`` (at ``turn_rad_per_frame``) plus driving (at ``step_m_per_frame``) when
    ``yaw`` is given, else the shortest distance — among those meeting an obstacle at least ``min_m``
    away (so the approach is visible). The nearest occupied cell is the fallback; None only when the
    grid has no occupied cell at all."""
    xy = np.asarray(xy, dtype=np.float64)[:2]
    step = grid.resolution / 2
    best: tuple[float, float] | None = None
    for _ in range(tries):
        psi = float(rng.uniform(-np.pi, np.pi))
        u = np.array([np.cos(psi), np.sin(psi)])
        d = step
        while d <= max_m:
            if not grid.is_free(xy + d * u):
                cost = d
                if yaw is not None:
                    dyaw = abs((psi - yaw + np.pi) % (2 * np.pi) - np.pi)
                    cost = dyaw / turn_rad_per_frame + d / step_m_per_frame
                if d >= min_m and (best is None or cost < best[0]):
                    best = (cost, psi)
                break
            d += step
    if best is not None:
        return best[1]
    occ = np.argwhere(grid.occupied)
    if len(occ) == 0:
        return None
    centres = np.stack(
        [grid.origin[0] + (occ[:, 1] + 0.5) * grid.resolution, grid.origin[1] + (occ[:, 0] + 0.5) * grid.resolution], 1
    )
    nearest = centres[int(np.argmin(((centres - xy) ** 2).sum(1)))]
    return float(np.arctan2(nearest[1] - xy[1], nearest[0] - xy[0]))


def random_walk_timeline(
    program: SceneProgram,
    world: World,
    cfg: RolloutConfig,
    rng: np.random.Generator,
    push_prob: float = 0.5,
    blocked: OccupancyGrid | None = None,
    grid: OccupancyGrid | None = None,
    press: bool = False,
) -> tuple[Timeline, dict[str, Any]]:
    """A random walk of open-loop ``Drive`` segments from a random free cell and heading: forward
    runs at speeds in [0.2, 1] (sometimes backwards), arcs, turns in place up to the maximum rate,
    and stops. The walk is simulated here on the robot's grid with the executor's own integrator,
    so a run is cut where it would enter an occupied cell and a turn follows; the recorded rollout
    therefore never collides and replays deterministically. Plus an optional push.

    With ``press`` (policy ``"press"``, ADR-013) a ``cfg.press_prob`` share of the segments — at
    least one per rollout — turns toward an obstacle (``obstacle_heading``), drives at it and keeps
    the forward command for ``cfg.press_frames`` more frames once the executor refuses the move
    (sometimes while turning slowly against it), so the rollout records **blocked steps**: a
    forward action with the robot standing still, the label of the predictor's blocked-step head.
    The pre-simulation mirrors the grid-checked executor exactly (blocked = position kept,
    rotation applied), so the replay stays bit-exact; ``info["blocked_expected"]`` is the count."""
    from world2.common.se3 import quat_from_yaw, yaw_from_quat

    grid = grid or robot_grid(program, blocked)
    ctrl = DiffDriveController()
    fps, n = cfg.fps, cfg.n_frames
    dt = 1.0 / fps
    start = random_free_point(grid, rng)
    yaw = float(rng.uniform(-np.pi, np.pi))
    pos = np.array([start[0], start[1], 0.0])
    world.set_robot_pose(pos, yaw)
    pos, yaw = world.robot_pose()  # the exact pose the executor will read back (quaternion round trip)
    yaw0 = yaw
    cmds: list[tuple[float, float]] = []
    kinds = {"forward": 0, "arc": 0, "turn": 0, "stop": 0, "press": 0}
    n_cut = 0
    n_blocked = 0
    force_turn = False
    p_forward = max(0.0, 1.0 - cfg.turn_frac - cfg.arc_frac - cfg.stop_frac)
    probs = np.array([p_forward, cfg.arc_frac, cfg.turn_frac, cfg.stop_frac])
    probs /= probs.sum()
    pressed = False

    def _advance(v: float, w: float) -> bool:
        """One executor frame on the pre-simulated pose; True when the move was blocked."""
        nonlocal pos, yaw
        if v == 0.0 and w == 0.0:  # the executor integrates only non-zero commands
            return False
        p2, y2 = DiffDriveController.integrate(pos, yaw, v * ctrl.max_v, w * ctrl.max_w, dt)
        hit = v != 0.0 and not grid.is_free(p2[:2])
        pos, yaw = (pos if hit else p2), yaw_from_quat(quat_from_yaw(y2))
        return hit

    while len(cmds) < n:
        forced = force_turn
        force_turn = False
        if forced:
            kind = "turn"
        elif press and (rng.uniform() < cfg.press_prob or (not pressed and len(cmds) >= n // 4)):
            kind = "press"
        else:
            kind = ("forward", "arc", "turn", "stop")[int(rng.choice(4, p=probs))]
        sign = 1.0 if rng.uniform() < 0.5 else -1.0
        if kind == "press":
            v = float(rng.uniform(0.4, 1.0))
            w_turn = float(rng.uniform(0.7, 1.0))
            w_push = sign * float(rng.uniform(0.2, 0.6)) if rng.uniform() < 0.3 else 0.0
            n_push = int(rng.integers(cfg.press_frames[0], cfg.press_frames[1] + 1))
            # an obstacle the drive can reach: within 3 s at this speed and before the rollout ends
            # (the nearest occupied cell as the fallback), the cheapest in frames of turning + driving,
            # so most of the segment is the approach and the pushing frames actually happen
            drive_frames = min(int(3.0 * fps), max(1, n - len(cmds) - n_push - 2))
            psi = obstacle_heading(
                grid,
                pos[:2],
                rng,
                max_m=drive_frames * v * ctrl.max_v * dt,
                yaw=yaw,
                turn_rad_per_frame=w_turn * ctrl.max_w * dt,
                step_m_per_frame=v * ctrl.max_v * dt,
            )
            if psi is None:
                continue
            pressed = True
            kinds["press"] += 1
            dyaw = (psi - yaw + np.pi) % (2 * np.pi) - np.pi
            for _ in range(int(round(abs(dyaw) / (w_turn * ctrl.max_w * dt)))):  # face the obstacle
                if len(cmds) >= n:
                    break
                _advance(0.0, np.sign(dyaw) * w_turn)
                cmds.append((0.0, float(np.sign(dyaw) * w_turn)))
            pushed = 0
            for _ in range(drive_frames + 2 + n_push):  # drive at it, then keep pushing
                if len(cmds) >= n or pushed >= n_push:
                    break
                w_now = w_push if pushed else 0.0
                hit = _advance(v, w_now)
                cmds.append((v, w_now))
                if hit:
                    n_blocked += 1
                    pushed += 1
                elif pushed:  # turning against the obstacle freed the way: the press is over
                    break
            force_turn = True
            continue
        if kind == "forward":
            v = -float(rng.uniform(0.2, 0.5)) if rng.uniform() < cfg.reverse_prob else float(rng.uniform(0.2, 1.0))
            w, dur = 0.0, rng.uniform(0.5, 2.0)
        elif kind == "arc":
            v, w, dur = float(rng.uniform(0.2, 0.8)), sign * float(rng.uniform(0.3, 1.0)), rng.uniform(0.5, 1.5)
        elif kind == "turn":  # (a turn forced by a cut run is short: just enough to face elsewhere)
            v, w, dur = 0.0, sign * float(rng.uniform(0.4, 1.0)), rng.uniform(0.3, 0.8 if forced else 1.2)
        else:
            v, w, dur = 0.0, 0.0, rng.uniform(0.2, 0.6)
        frames = max(1, int(round(dur * fps)))
        done = 0
        for _ in range(frames):
            if len(cmds) >= n:
                break
            if v != 0.0 or w != 0.0:
                p2, y2 = DiffDriveController.integrate(pos, yaw, v * ctrl.max_v, w * ctrl.max_w, dt)
                if v != 0.0 and not grid.is_free(p2[:2]):
                    n_cut += 1
                    force_turn = True
                    break
                pos, yaw = p2, yaw_from_quat(quat_from_yaw(y2))
            cmds.append((v, w))
            done += 1
        if done:
            kinds[kind] += 1
    tl = Timeline()
    k = 0
    while k < n:  # compress runs of identical commands into Drive segments aligned to frames
        j = k
        while j < n and cmds[j] == cmds[k]:
            j += 1
        tl.add(k / fps, Drive(cmds[k][0], cmds[k][1], (j - k) / fps))
        k = j
    if not press:
        kinds.pop("press")
    info: dict[str, Any] = {
        "policy": "press" if press else "walk",
        "start": start.tolist(),
        "yaw0": round(float(yaw0), 4),
        "segments": kinds,
        "n_cut": n_cut,
    }
    if press:
        info["blocked_expected"] = n_blocked
    _random_push(program, cfg, rng, tl, info, push_prob)
    return tl, info


def sample_timeline(
    program: SceneProgram,
    world: World,
    cfg: RolloutConfig,
    rng: np.random.Generator,
    push_prob: float = 0.5,
    blocked: OccupancyGrid | None = None,
    grid: OccupancyGrid | None = None,
) -> tuple[Timeline, dict[str, Any]]:
    """The rollout policy mix: a press walk with deliberate blocked segments with probability
    ``cfg.blocked_frac`` (ADR-013; 1 = every rollout), an A* navigation with probability
    ``cfg.astar_frac``, else a collision-free random walk. Deterministic for a given ``rng`` state
    (one draw; ``blocked_frac`` 0 reproduces the v5 mix bit-exactly)."""
    u = rng.uniform()
    if u < cfg.blocked_frac:
        return random_walk_timeline(program, world, cfg, rng, push_prob, blocked, grid, press=True)
    if u < cfg.blocked_frac + cfg.astar_frac:
        return random_navigation_timeline(program, world, cfg, rng, push_prob, blocked, grid)
    return random_walk_timeline(program, world, cfg, rng, push_prob, blocked, grid)


SPEED_BINS = [-1.0, -0.5, -0.05, 0.05, 0.2, 0.5, 0.8, 0.95, 1.0]


def action_stats(actions: np.ndarray) -> dict[str, Any]:
    """Distribution of normalised robot actions ``(T, 2)`` = (v, ω): the share of frames turning
    (|ω| > 0.1), stopped, reversing, at full speed, mean |ω|, and a speed histogram over
    ``SPEED_BINS`` (the rollouts stage logs this so an untrained action subspace is visible)."""
    a = np.asarray(actions, dtype=np.float64).reshape(-1, 2)
    if a.shape[0] == 0:
        return {"n_frames": 0}
    v, w = a[:, 0], a[:, 1]
    hist, _ = np.histogram(np.clip(v, SPEED_BINS[0], SPEED_BINS[-1]), bins=SPEED_BINS)
    return {
        "n_frames": int(a.shape[0]),
        "turning_frac": float((np.abs(w) > 0.1).mean()),
        "stopped_frac": float(((np.abs(v) < 0.05) & (np.abs(w) < 0.1)).mean()),
        "reverse_frac": float((v < -0.05).mean()),
        "full_speed_frac": float((v > 0.95).mean()),
        "mean_abs_omega": float(np.abs(w).mean()),
        "mean_speed": float(v.mean()),
        "speed_bins": SPEED_BINS,
        "speed_hist": [round(float(h) / a.shape[0], 4) for h in hist],
    }


def action_stats_for(rollout_dirs: list[Path]) -> dict[str, Any]:
    """``action_stats`` over the saved ``rollout.npz`` of every finished rollout, plus the policy
    counts from their ``meta.json``."""
    acts = []
    policies: dict[str, int] = {}
    n_blocked = 0
    n_blocked_rollouts = 0
    for d in rollout_dirs:
        if not (d / "rollout.npz").exists():
            continue
        ro = load_npz(d / "rollout.npz")
        acts.append(ro["action"])
        nb = int(ro["blocked"].sum()) if "blocked" in ro else 0
        if (d / "meta.json").exists():
            meta = load_json(d / "meta.json")
            p = str(meta.get("policy", "astar"))
            policies[p] = policies.get(p, 0) + 1
            nb = max(nb, int(meta.get("n_blocked_steps", 0)))
        n_blocked += nb
        n_blocked_rollouts += nb > 0
    stats: dict[str, Any] = action_stats(np.concatenate(acts, 0)) if acts else {"n_frames": 0}
    stats["n_rollouts"] = len(acts)
    stats["policies"] = policies
    # blocked steps (ADR-013): the blocked-step head needs 10–20 % positive labels over the dataset
    stats["n_blocked_steps"] = n_blocked
    stats["blocked_frac"] = n_blocked / max(1, int(stats.get("n_frames", 0)))
    stats["n_blocked_rollouts"] = n_blocked_rollouts
    return stats
