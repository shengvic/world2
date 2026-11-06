"""Closed-loop navigation with the latent planner inside the simulator (success rate vs A*)."""

from __future__ import annotations

import time
from itertools import pairwise
from typing import Any

import numpy as np
import torch

from world2.common.io import to_uint8
from world2.common.log import get_logger
from world2.jepa.encoder import VideoEncoder
from world2.jepa.features import frames_to_tensor
from world2.jepa.planner import CemConfig, cem_plan
from world2.jepa.predictor import ActionConditionedPredictor
from world2.proxy.program import SceneProgram
from world2.render.backend import SplatRenderer
from world2.render.compositor import SceneAssets, compose
from world2.sim.cameras import first_person_camera
from world2.sim.occupancy import OccupancyGrid, occupancy_from_program
from world2.sim.planner import plan_path
from world2.sim.robots import DiffDriveController
from world2.sim.rollout import random_free_point
from world2.sim.world import World

log = get_logger("world2.eval")


def _observe(world: World, assets: SceneAssets, renderer: SplatRenderer, w: int, h: int) -> np.ndarray:
    pos, yaw = world.robot_pose()
    cam = first_person_camera(pos, yaw, w, h)
    obj = {o.id: world.object_pose(o.id) for o in world.program.objects}
    fr = compose(assets, obj, (pos, np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])), cam, renderer, modes=("rgb",))
    assert fr.rgb is not None
    return to_uint8(fr.rgb)  # the renderer returns floats in [0, 1]; the encoder expects uint8 frames


def goal_frames(
    world_goal: World,
    goal: np.ndarray,
    heading: float,
    n_frames: int,
    assets: SceneAssets,
    renderer: SplatRenderer,
    image: tuple[int, int],
    step_m: float = 0.0,
    grid: OccupancyGrid | None = None,
) -> np.ndarray:
    """``n_frames`` first-person frames ending at the goal pose facing ``heading``. With
    ``step_m`` > 0 the robot approaches the goal along ``heading`` by ``step_m`` per frame (a short
    moving clip, like every clip the encoder saw in training); with 0 the goal view is repeated.
    With ``grid`` an approach position inside an obstacle is pulled toward the goal until free."""
    out = []
    for k in range(n_frames):
        back = (n_frames - 1 - k) * step_m
        p = np.array([goal[0] - back * np.cos(heading), goal[1] - back * np.sin(heading), 0.0])
        while grid is not None and back > 0 and not grid.is_free(p[:2]):
            back = max(0.0, back - 0.05)
            p = np.array([goal[0] - back * np.cos(heading), goal[1] - back * np.sin(heading), 0.0])
        world_goal.set_robot_pose(p, heading)
        out.append(_observe(world_goal, assets, renderer, *image))
    return np.stack(out)


def planning_success(
    program: SceneProgram,
    assets: SceneAssets,
    renderer: SplatRenderer,
    encoder: VideoEncoder,
    model: ActionConditionedPredictor,
    norm: dict[str, Any] | None,
    n_goals: int = 5,
    max_steps: int = 40,
    fps: int = 12,
    image: tuple[int, int] = (64, 48),
    goal_radius: float = 0.5,
    cem: CemConfig | None = None,
    seed: int = 0,
    min_dist: float = 1.0,
    max_dist: float = 3.0,
    blocked: OccupancyGrid | None = None,
    yaw_noise: float = 0.8,
    context: int = 2,
    goal_clip: bool = True,
    clip_len: int = 16,
) -> dict[str, Any]:
    """Closed-loop CEM navigation on ``n_goals`` random start/goal pairs (A* reachable, ``min_dist``–
    ``max_dist`` apart, outside ``blocked`` cells such as the ``coverage_grid``). Success: the robot base
    comes within ``goal_radius`` of the goal within ``max_steps`` planner steps (docs/03 M4). The A*
    baseline is the shortest path length on the same grid, reported per goal. The robot starts facing
    the goal up to ``yaw_noise`` radians off (0 = facing it). Every executed frame is observed; the
    planner's context is the last ``context`` latent steps (the predictor's training context) with the
    actions that produced them, and the goal latent comes from a short clip approaching the goal at
    full speed (``goal_clip``) rather than a repeated static view. Both are encoded from
    ``clip_len``-frame clips (the ``jepa_features`` clip length: V-JEPA attends over the whole clip,
    so latents of shorter clips live on another scale than the training latents). With a pose head
    and ``cem.pose_weight`` / ``cem.heading_weight`` > 0 the CEM cost adds the metric distance between
    the head's predicted pose at the horizon and the goal pose (known from the goal view's camera
    pose) expressed relative to the first context step's pose, which the eval tracks."""
    cem = cem or CemConfig(horizon=4, n_samples=32, n_elite=6, n_iter=3)
    use_pose = model.pose_head is not None and (cem.pose_weight > 0 or cem.heading_weight > 0)
    rng = np.random.default_rng(seed)
    grid = occupancy_from_program(
        program, 0.1, inflate=(program.robots[0].radius if program.robots else 0.3) + 0.05, blocked=blocked
    )
    mean = torch.tensor(norm["mean"]) if norm and norm.get("mean") else None
    std = torch.tensor(norm["std"]) if norm and norm.get("std") else None
    ctrl = DiffDriveController()
    tb = encoder.tubelet
    context = max(1, int(context))
    clip_len = max(tb, (int(clip_len) // tb) * tb)
    results = []

    def _norm(z: torch.Tensor) -> torch.Tensor:
        return (z - mean.to(z.device)) / std.to(z.device) if mean is not None and std is not None else z

    for g in range(n_goals):
        world = World.from_program(program)
        path = None
        for _ in range(50):
            start, goal = random_free_point(grid, rng), random_free_point(grid, rng)
            dist = float(np.linalg.norm(goal - start))
            if min_dist <= dist <= max_dist:
                path = plan_path(grid, start, goal)
                if path is not None:
                    break
        else:
            continue
        assert path is not None
        pts = [np.asarray(q, dtype=np.float64) for q in path]
        astar_m = float(sum(np.linalg.norm(b - a) for a, b in pairwise(pts)))
        heading = float(np.arctan2(goal[1] - start[1], goal[0] - start[0]))
        yaw0 = heading + float(rng.uniform(-yaw_noise, yaw_noise))
        world.set_robot_pose(np.array([start[0], start[1], 0.0]), yaw0)
        # goal latent: a clip arriving at the goal pose facing the direction we approach from
        gframes = goal_frames(
            World.from_program(program),
            goal,
            heading,
            clip_len,
            assets,
            renderer,
            image,
            step_m=ctrl.max_v / fps if goal_clip else 0.0,
            grid=grid,
        )
        z_goal = _norm(encoder.encode(frames_to_tensor(gframes)[None])[0, -1])
        frames: list[np.ndarray] = []
        poses: list[np.ndarray] = []  # robot (x, y, yaw) at each observed frame
        acts: list[np.ndarray] = []  # normalised action executed after each observed frame
        success = False
        prev: torch.Tensor | None = None
        steps_used = 0
        travelled = 0.0
        closest = dist
        n_blocked = 0
        trace: list[float] = []  # latent distance of the current observation to the goal per step
        plan_trace: list[float] = []  # planner's predicted distance to the goal at its horizon per step
        pose_err: list[float] = []  # pose head: predicted vs executed relative pose after one step
        t_goal = time.time()
        pos, yaw = world.robot_pose()
        for step in range(max_steps):
            steps_used = step + 1
            if not frames:
                frames.append(_observe(world, assets, renderer, *image))
                poses.append(np.array([pos[0], pos[1], yaw], np.float64))
            closest = min(closest, float(np.linalg.norm(pos[:2] - goal)))
            if np.linalg.norm(pos[:2] - goal) < goal_radius:
                success = True
                break
            need = context * tb
            n_clip = max(need, clip_len)
            ctx_frames = np.stack(frames[-n_clip:])
            hist = acts[-(need - 1) :] if need > 1 else []  # actions between the context frames
            ctx_acts = np.stack(hist) if hist else np.zeros((0, 2), np.float32)
            if len(acts) < need - 1:  # not enough history yet: the first view at rest fills in
                ctx_acts = np.concatenate([np.zeros((need - 1 - len(acts), 2), np.float32), ctx_acts])
            if ctx_frames.shape[0] < n_clip:
                ctx_frames = np.concatenate([np.repeat(ctx_frames[:1], n_clip - ctx_frames.shape[0], 0), ctx_frames])
            assert ctx_acts.shape[0] == need - 1, (ctx_acts.shape, need)
            z_ctx = _norm(encoder.encode(frames_to_tensor(ctx_frames)[None])[0][-context:])
            trace.append(round(float((z_ctx[-1] - z_goal).pow(2).mean()), 4))
            # per-step action of the context transitions = mean over each tubelet (as in features.py)
            past = (
                torch.from_numpy(ctx_acts[: (context - 1) * tb].reshape(context - 1, tb, 2).mean(1))
                if context > 1
                else None
            )
            # the pose head's reference: the first context step = the first frame of its tubelet
            ref = poses[max(0, len(frames) - context * tb)]
            goal_pose = None
            if use_pose:
                goal_pose = torch.from_numpy(relative_goal(ref, goal, heading))
            plan = cem_plan(model, z_ctx, z_goal, cem, prev, past, goal_pose=goal_pose)
            seq = plan.actions
            if goal_pose is not None and plan.pose is not None:
                plan_trace.append(round(float((plan.pose[-1, :2] - goal_pose[:2]).norm()), 3))
            a = seq[0]
            prev = torch.cat([seq[1:], seq[-1:]], 0)
            v, w = float(a[0]) * ctrl.max_v, float(a[1]) * ctrl.max_w
            for _ in range(tb):
                p2, y2 = DiffDriveController.integrate(pos, yaw, v, w, 1.0 / fps)
                if grid.is_free(p2[:2]):
                    travelled += float(np.linalg.norm(p2[:2] - pos[:2]))
                    pos = p2
                else:
                    n_blocked += 1  # blocked: only the rotation is applied (as the rollout executor does)
                yaw = y2
                world.set_robot_pose(pos, yaw)
                world.advance(1.0 / fps)
                acts.append(np.array([float(a[0]), float(a[1])], np.float32))
                frames.append(_observe(world, assets, renderer, *image))
                poses.append(np.array([pos[0], pos[1], yaw], np.float64))
            pos, yaw = world.robot_pose()
            if plan.pose is not None:
                # the head's one-step prediction against the pose the step actually produced (the
                # predicted step's first frame = the frame we just arrived at, both relative to ``ref``)
                actual = relative_goal(ref, poses[-1][:2], float(poses[-1][2]))
                pose_err.append(float(np.linalg.norm(plan.pose[0, :2].numpy() - actual[:2])))
        final = float(np.linalg.norm(world.robot_pose()[0][:2] - goal))
        results.append(
            {
                "goal": g,
                "success": success,
                "steps": steps_used,
                "final_dist": final,
                "start_dist": dist,
                "closest": closest,
                "astar_path_m": astar_m,
                "travelled_m": travelled,
                "n_blocked_moves": n_blocked,
                "start": [round(float(start[0]), 3), round(float(start[1]), 3)],
                "goal_xy": [round(float(goal[0]), 3), round(float(goal[1]), 3)],
                "yaw_off": round(yaw0 - heading, 3),
                "latent_dist_first": trace[0] if trace else None,
                "latent_dist_min": min(trace) if trace else None,
                "latent_dist_last": trace[-1] if trace else None,
                "latent_dist_trace": trace,
                "plan_goal_dist_trace": plan_trace,
                "pose_err_1step_m": float(np.mean(pose_err)) if pose_err else None,
                "seconds": time.time() - t_goal,
            }
        )
        log.info(
            "goal %d: %s in %d steps, start→goal %.2f m, final %.2f m, closest %.2f m, A* %.2f m, drove %.2f m, "
            "latent dist %.3f→%.3f (min %.3f) (%.0fs)",
            g,
            "success" if success else "miss",
            steps_used,
            dist,
            final,
            closest,
            astar_m,
            travelled,
            trace[0] if trace else float("nan"),
            trace[-1] if trace else float("nan"),
            min(trace) if trace else float("nan"),
            time.time() - t_goal,
        )
    n = len(results)
    return {
        "n_goals": n,
        "success_rate": float(np.mean([r["success"] for r in results])) if n else 0.0,
        "astar_success_rate": 1.0 if n else 0.0,  # every sampled goal has an A* path by construction
        "mean_final_dist": float(np.mean([r["final_dist"] for r in results])) if n else float("nan"),
        "mean_closest": float(np.mean([r["closest"] for r in results])) if n else float("nan"),
        "mean_start_dist": float(np.mean([r["start_dist"] for r in results])) if n else float("nan"),
        "context": context,
        "goal_clip": goal_clip,
        "clip_len": clip_len,
        "metric_goal": use_pose,
        "cem": {
            "horizon": cem.horizon,
            "n_samples": cem.n_samples,
            "pose_weight": cem.pose_weight,
            "heading_weight": cem.heading_weight,
        },
        "mean_pose_err_1step_m": (
            float(np.mean([r["pose_err_1step_m"] for r in results if r["pose_err_1step_m"] is not None]))
            if any(r["pose_err_1step_m"] is not None for r in results)
            else None
        ),
        "per_goal": results,
    }


def relative_goal(ref: np.ndarray, goal_xy: np.ndarray, goal_yaw: float) -> np.ndarray:
    """(dx, dy, Δyaw) of a goal pose in the frame of ``ref`` = (x, y, yaw): the pose head's output
    convention (its sin/cos pair replaced by the angle), float32."""
    c, s = np.cos(ref[2]), np.sin(ref[2])
    dx, dy = goal_xy[0] - ref[0], goal_xy[1] - ref[1]
    dyaw = (goal_yaw - ref[2] + np.pi) % (2 * np.pi) - np.pi
    return np.array([c * dx + s * dy, -s * dx + c * dy, dyaw], np.float32)
