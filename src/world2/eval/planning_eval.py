"""Closed-loop navigation with the latent planner inside the simulator (success rate vs A*)."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from world2.common.io import to_uint8
from world2.jepa.encoder import VideoEncoder
from world2.jepa.features import frames_to_tensor
from world2.jepa.planner import CemConfig, cem_plan
from world2.jepa.predictor import ActionConditionedPredictor
from world2.proxy.program import SceneProgram
from world2.render.backend import SplatRenderer
from world2.render.compositor import SceneAssets, compose
from world2.sim.cameras import first_person_camera
from world2.sim.occupancy import occupancy_from_program
from world2.sim.planner import plan_path
from world2.sim.robots import DiffDriveController
from world2.sim.rollout import random_free_point
from world2.sim.world import World


def _observe(world: World, assets: SceneAssets, renderer: SplatRenderer, w: int, h: int) -> np.ndarray:
    pos, yaw = world.robot_pose()
    cam = first_person_camera(pos, yaw, w, h)
    obj = {o.id: world.object_pose(o.id) for o in world.program.objects}
    fr = compose(assets, obj, (pos, np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])), cam, renderer, modes=("rgb",))
    assert fr.rgb is not None
    return to_uint8(fr.rgb)  # the renderer returns floats in [0, 1]; the encoder expects uint8 frames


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
) -> dict[str, Any]:
    cem = cem or CemConfig(horizon=4, n_samples=32, n_elite=6, n_iter=3)
    rng = np.random.default_rng(seed)
    grid = occupancy_from_program(program, 0.1, inflate=(program.robots[0].radius if program.robots else 0.3) + 0.05)
    mean = torch.tensor(norm["mean"]) if norm and norm.get("mean") else None
    std = torch.tensor(norm["std"]) if norm and norm.get("std") else None
    ctrl = DiffDriveController()
    results = []
    for g in range(n_goals):
        world = World.from_program(program)
        for _ in range(50):
            start, goal = random_free_point(grid, rng), random_free_point(grid, rng)
            dist = float(np.linalg.norm(goal - start))
            if min_dist <= dist <= max_dist and plan_path(grid, start, goal) is not None:
                break
        else:
            continue
        yaw0 = float(np.arctan2(goal[1] - start[1], goal[0] - start[0])) + float(rng.uniform(-0.8, 0.8))
        world.set_robot_pose(np.array([start[0], start[1], 0.0]), yaw0)
        # goal latent: observation from the goal pose, facing the same direction we approach from
        world_goal = World.from_program(program)
        world_goal.set_robot_pose(
            np.array([goal[0], goal[1], 0.0]), float(np.arctan2(goal[1] - start[1], goal[0] - start[0]))
        )
        goal_frames = np.stack([_observe(world_goal, assets, renderer, *image)] * encoder.tubelet)
        z_goal = encoder.encode(frames_to_tensor(goal_frames)[None])[0, -1]
        if mean is not None and std is not None:
            z_goal = (z_goal - mean.to(z_goal.device)) / std.to(z_goal.device)
        frames: list[np.ndarray] = []
        success = False
        prev: torch.Tensor | None = None
        steps_used = 0
        for step in range(max_steps):
            steps_used = step + 1
            frames.append(_observe(world, assets, renderer, *image))
            pos, yaw = world.robot_pose()
            if np.linalg.norm(pos[:2] - goal) < goal_radius:
                success = True
                break
            ctx_frames = (
                np.stack(frames[-2 * encoder.tubelet :])
                if len(frames) >= 2 * encoder.tubelet
                else np.stack([frames[-1]] * 2 * encoder.tubelet)
            )
            z_ctx = encoder.encode(frames_to_tensor(ctx_frames)[None])[0]
            if mean is not None and std is not None:
                z_ctx = (z_ctx - mean.to(z_ctx.device)) / std.to(z_ctx.device)
            seq, _cost = cem_plan(model, z_ctx, z_goal, cem, prev)
            a = seq[0]
            prev = torch.cat([seq[1:], seq[-1:]], 0)
            v, w = float(a[0]) * ctrl.max_v, float(a[1]) * ctrl.max_w
            for _ in range(encoder.tubelet):
                p2, y2 = DiffDriveController.integrate(pos, yaw, v, w, 1.0 / fps)
                if grid.is_free(p2[:2]):
                    pos, yaw = p2, y2
                world.set_robot_pose(pos, yaw)
                world.advance(1.0 / fps)
        final = float(np.linalg.norm(world.robot_pose()[0][:2] - goal))
        results.append({"goal": g, "success": success, "steps": steps_used, "final_dist": final, "start_dist": dist})
    n = len(results)
    return {
        "n_goals": n,
        "success_rate": float(np.mean([r["success"] for r in results])) if n else 0.0,
        "mean_final_dist": float(np.mean([r["final_dist"] for r in results])) if n else float("nan"),
        "per_goal": results,
    }
