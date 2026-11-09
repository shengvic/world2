"""Closed-loop navigation with the latent planner inside the simulator (success rate vs A*)."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from itertools import pairwise
from typing import Any

import numpy as np
import torch

from world2.common.io import to_uint8
from world2.common.log import get_logger
from world2.eval.relocalize import RelocConfig, relocalize
from world2.jepa.encoder import VideoEncoder
from world2.jepa.features import frames_to_tensor
from world2.jepa.planner import CemConfig, cem_plan, evaluate_sequence
from world2.jepa.predictor import ActionConditionedPredictor
from world2.jepa.train import binary_scores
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

LOCALIZATIONS = ("deadreckon", "gt")


def _observe_at(
    assets: SceneAssets,
    renderer: SplatRenderer,
    obj: dict[int, tuple[np.ndarray, np.ndarray]],
    pos: np.ndarray,
    yaw: float,
    w: int,
    h: int,
) -> np.ndarray:
    """The first-person rgb frame the sensor sees with the robot at ``pos`` / ``yaw`` and the objects at
    ``obj`` — the eval's observation and, at a hypothetical pose, a re-localisation candidate."""
    cam = first_person_camera(pos, yaw, w, h)
    fr = compose(assets, obj, (pos, np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])), cam, renderer, modes=("rgb",))
    assert fr.rgb is not None
    return to_uint8(fr.rgb)  # the renderer returns floats in [0, 1]; the encoder expects uint8 frames


def _observe(world: World, assets: SceneAssets, renderer: SplatRenderer, w: int, h: int) -> np.ndarray:
    pos, yaw = world.robot_pose()
    obj = {o.id: world.object_pose(o.id) for o in world.program.objects}
    return _observe_at(assets, renderer, obj, pos, yaw, w, h)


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


def relative_goal(ref: np.ndarray, goal_xy: np.ndarray, goal_yaw: float) -> np.ndarray:
    """(dx, dy, Δyaw) of a goal pose in the frame of ``ref`` = (x, y, yaw): the pose head's output
    convention (its sin/cos pair replaced by the angle), float32."""
    c, s = np.cos(ref[2]), np.sin(ref[2])
    dx, dy = goal_xy[0] - ref[0], goal_xy[1] - ref[1]
    dyaw = (goal_yaw - ref[2] + np.pi) % (2 * np.pi) - np.pi
    return np.array([c * dx + s * dy, -s * dx + c * dy, dyaw], np.float32)


def compose_pose(ref: np.ndarray, rel: np.ndarray) -> np.ndarray:
    """World pose (x, y, yaw) of a pose given relative to ``ref`` = (x, y, yaw) in the pose head's
    convention ``rel`` = (dx, dy, sin Δyaw, cos Δyaw) (the inverse of ``relative_goal`` /
    ``predictor.relative_pose``): dead reckoning integrates the head's one-step predictions with it."""
    c, s = np.cos(ref[2]), np.sin(ref[2])
    dx, dy = float(rel[0]), float(rel[1])
    yaw = (ref[2] + np.arctan2(float(rel[2]), float(rel[3])) + np.pi) % (2 * np.pi) - np.pi
    return np.array([ref[0] + c * dx - s * dy, ref[1] + s * dx + c * dy, yaw], np.float64)


def grid_collision(grid: OccupancyGrid, ref: np.ndarray) -> Callable[[torch.Tensor], torch.Tensor]:
    """CEM collision term: predicted relative poses (S, H, 4) in the frame of ``ref`` = (x, y, yaw) →
    fraction of the H predicted positions that fall into occupied (or out-of-bounds) cells of ``grid``
    (the robot's inflated grid, built from the scene program — the explicit world says where the pose
    head's "progress" would be through an obstacle)."""
    c, s = float(np.cos(ref[2])), float(np.sin(ref[2]))
    occ = torch.from_numpy(grid.occupied)
    rows, cols = grid.shape
    ox, oy, res = float(grid.origin[0]), float(grid.origin[1]), float(grid.resolution)

    def _coll(pose: torch.Tensor) -> torch.Tensor:
        dx, dy = pose[..., 0], pose[..., 1]
        x = ref[0] + c * dx - s * dy
        y = ref[1] + s * dx + c * dy
        cc = torch.floor((x - ox) / res).long()
        rr = torch.floor((y - oy) / res).long()
        inside = (rr >= 0) & (rr < rows) & (cc >= 0) & (cc < cols)
        hit = ~inside
        if inside.any():
            hit = hit | (occ[rr.clamp(0, rows - 1), cc.clamp(0, cols - 1)] & inside)
        return hit.float().mean(dim=1)

    return _coll


def carrot(path: Sequence[np.ndarray], xy: np.ndarray, lookahead_m: float) -> tuple[np.ndarray, float, bool]:
    """The point ``lookahead_m`` ahead of ``xy``'s projection onto the polyline ``path`` (a simplified
    A* path ending at the goal). Returns ``(target_xy, heading, is_final)``: the heading is the path
    direction at the target (the goal's own heading is the caller's business when ``is_final``), and
    ``is_final`` says the goal itself is within reach so the target *is* the goal."""
    pts = [np.asarray(p, dtype=np.float64)[:2] for p in path]
    if len(pts) == 1:
        return pts[0], 0.0, True
    xy = np.asarray(xy, dtype=np.float64)[:2]
    # closest point on the polyline: segment index and parameter
    best = (float("inf"), 0, 0.0)
    for i, (a, b) in enumerate(pairwise(pts)):
        d = b - a
        ll = float(d @ d)
        t = float(np.clip((xy - a) @ d / ll, 0.0, 1.0)) if ll > 1e-12 else 0.0
        dist = float(np.linalg.norm(a + t * d - xy))
        if dist < best[0]:
            best = (dist, i, t)
    _, i, t = best
    remaining = lookahead_m
    cur = pts[i] + t * (pts[i + 1] - pts[i])
    while i < len(pts) - 1:
        seg = pts[i + 1] - cur
        length = float(np.linalg.norm(seg))
        if remaining <= length:
            target = cur + seg * (remaining / length) if length > 1e-12 else cur
            heading = float(np.arctan2(seg[1], seg[0])) if length > 1e-12 else 0.0
            return target, heading, bool(np.linalg.norm(target - pts[-1]) < 1e-6)
        remaining -= length
        cur = pts[i + 1]
        i += 1
    last = pts[-1] - pts[-2]
    return pts[-1], float(np.arctan2(last[1], last[0])), True


def wilson_interval(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """Wilson score interval (95 % at the default ``z``) for ``k`` successes in ``n`` trials."""
    if n <= 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, float(centre - half)), min(1.0, float(centre + half)))


def blocked_head_diagnostics(results: Sequence[dict[str, Any]], threshold: float = 0.5) -> dict[str, Any]:
    """The blocked head on the executed steps the grid refused (truth > 0.5), split by what the
    planner's context window held — a frame the grid refused (``ctx_blocked``) or a commanded stop
    (``ctx_stop``) — against free steps, plus the head's highest probability over all CEM samples on
    those steps (``p_max``): if even the best sample never crosses the threshold the head is blind,
    if some do while the chosen action does not the CEM is selecting around it (ADR-013)."""
    p, t, cb, cs, pm = [], [], [], [], []
    for r in results:
        pr, tr = r.get("blocked_pred_trace") or [], r.get("blocked_true_trace") or []
        n = min(len(pr), len(tr))
        if n == 0:
            continue
        p += [float(x) for x in pr[:n]]
        t += [float(x) for x in tr[:n]]
        cb += [bool(x) for x in (r.get("blocked_ctx_blocked_trace") or [False] * n)[:n]]
        cs += [bool(x) for x in (r.get("blocked_ctx_stop_trace") or [False] * n)[:n]]
        pm += [(None if x is None else float(x)) for x in (r.get("blocked_max_trace") or [None] * n)[:n]]
    if not p:
        return {"available": False}
    pa, ta = np.asarray(p), np.asarray(t) > 0.5
    cba, csa = np.asarray(cb, bool), np.asarray(cs, bool)
    pma = np.asarray([np.nan if x is None else x for x in pm], np.float64)

    def _mean(mask: np.ndarray, arr: np.ndarray = pa) -> float | None:
        sel = arr[mask]
        sel = sel[np.isfinite(sel)]
        return float(sel.mean()) if sel.size else None

    def _au(mask: np.ndarray) -> float:
        return binary_scores(pa[mask], ta[mask], threshold)["auroc"] if mask.any() else float("nan")

    free_ctx = ~cba
    return {
        "available": True,
        "n_steps": int(ta.size),
        "n_refused": int(ta.sum()),
        "p_refused_mean": _mean(ta),
        "p_refused_median": float(np.median(pa[ta])) if ta.any() else None,
        "p_free_mean": _mean(~ta),
        "n_refused_above": int((pa[ta] > threshold).sum()),
        # the context window of the refused step held a refused frame / a commanded stop
        "n_refused_ctx_blocked": int((ta & cba).sum()),
        "n_refused_ctx_stop": int((ta & csa).sum()),
        "p_refused_ctx_blocked_mean": _mean(ta & cba),
        "p_refused_ctx_free_mean": _mean(ta & free_ctx),
        "p_refused_ctx_stop_mean": _mean(ta & csa),
        # transition: refused steps whose context held no refused frame vs free steps with such a context
        "auroc_all": _au(np.ones_like(ta)),
        "auroc_ctx_free": _au(free_ctx),
        "auroc_ctx_blocked": _au(cba),
        # the head over every CEM sample (first action) on the refused steps
        "p_max_refused_mean": _mean(ta, pma),
        "n_refused_any_sample_above": int(np.sum(pma[ta] > threshold)) if ta.any() else 0,
        "n_refused_with_samples": int(np.isfinite(pma[ta]).sum()) if ta.any() else 0,
        "threshold": threshold,
    }


POOL_TOTALS = ("total_blocked_moves", "total_replans", "total_backoffs", "total_est_blocked", "total_relocs")
POOL_MEANS = ("mean_final_dist", "mean_closest", "mean_start_dist", "mean_drift_m", "mean_drift_deg")


def pool_planning(runs: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """One protocol run per seed → the pooled result: successes over every goal with a Wilson 95 %
    interval, goal-weighted means, summed totals, the blocked head scored over every executed step
    and ``per_seed`` with each run's own numbers. Protocol fields come from the first run."""
    runs = [r for r in runs if r.get("n_goals")]
    if not runs:
        return {"n_goals": 0, "successes": 0, "success_rate": 0.0, "wilson95": None, "per_seed": []}
    n = int(sum(int(r["n_goals"]) for r in runs))
    k = int(sum(int(r.get("successes", round(float(r["success_rate"]) * int(r["n_goals"])))) for r in runs))
    out: dict[str, Any] = {
        k_: v
        for k_, v in runs[0].items()
        if k_
        not in {
            "n_goals",
            "n_goals_requested",
            "stopped_early",
            "seconds",
            "overrides",
            "seed",
            "successes",
            "wilson95",
            "success_rate",
            "per_goal",
            "blocked_head",
            "blocked_head_diag",
            "mean_pose_err_1step_m",
            "mean_reloc_shift_m",
            "mean_drift_before_reloc_m",
            "mean_drift_after_reloc_m",
            *POOL_TOTALS,
            *POOL_MEANS,
        }
    }
    out.update(
        {
            "n_goals": n,
            "successes": k,
            "success_rate": k / n,
            "wilson95": list(wilson_interval(k, n)),
            "seeds": [r.get("seed") for r in runs],
            "n_seeds": len(runs),
            "n_goals_requested": int(sum(int(r.get("n_goals_requested", r["n_goals"])) for r in runs)),
            "stopped_early": any(bool(r.get("stopped_early")) for r in runs),
        }
    )
    w = np.asarray([int(r["n_goals"]) for r in runs], np.float64)
    for key in POOL_MEANS:
        vals = np.asarray([float(r.get(key, np.nan)) for r in runs])
        ok = np.isfinite(vals)
        out[key] = float((vals[ok] * w[ok]).sum() / w[ok].sum()) if ok.any() else float("nan")
    for key in POOL_TOTALS:
        out[key] = int(sum(int(r.get(key, 0) or 0) for r in runs))
    pe = [(float(r["mean_pose_err_1step_m"]), int(r["n_goals"])) for r in runs if r.get("mean_pose_err_1step_m")]
    out["mean_pose_err_1step_m"] = float(sum(v * c for v, c in pe) / sum(c for _, c in pe)) if pe else None
    for key in ("mean_reloc_shift_m", "mean_drift_before_reloc_m", "mean_drift_after_reloc_m"):
        rl = [(float(r[key]), int(r.get("total_relocs", 0))) for r in runs if r.get(key) is not None]
        tot = sum(c for _, c in rl)
        out[key] = float(sum(v * c for v, c in rl) / tot) if rl and tot else None
    goals = [g for r in runs for g in r.get("per_goal", [])]
    thr = float(runs[0].get("cem", {}).get("blocked_threshold", 0.5))
    out["blocked_head"] = (
        binary_scores(
            np.concatenate([np.asarray(g["blocked_pred_trace"], np.float64) for g in goals]),
            np.concatenate([np.asarray(g["blocked_true_trace"], np.float64) for g in goals]),
            thr,
        )
        if any(g.get("blocked_pred_trace") for g in goals)
        else {"available": False}
    )
    out["blocked_head_diag"] = blocked_head_diagnostics(goals, thr)
    out["per_seed"] = [
        {
            "seed": r.get("seed"),
            "n_goals": int(r["n_goals"]),
            "successes": int(r.get("successes", round(float(r["success_rate"]) * int(r["n_goals"])))),
            "success_rate": float(r["success_rate"]),
            "mean_closest": r.get("mean_closest"),
            "mean_drift_m": r.get("mean_drift_m"),
            "total_blocked_moves": r.get("total_blocked_moves"),
            "total_relocs": r.get("total_relocs"),
            "seconds": float(sum(float(g.get("seconds", 0.0)) for g in r.get("per_goal", []))),
        }
        for r in runs
    ]
    out["per_goal"] = goals
    return out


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
    waypoints: bool = True,
    lookahead_m: float = 0.9,
    localization: str = "deadreckon",
    collision_margin_m: float = 0.1,
    yaw_source: str = "head",
    goals: Sequence[tuple[np.ndarray, np.ndarray]] | None = None,
    backoff_after: int = 0,
    backoff_steps: int = 2,
    backoff_speed: float = -0.5,
    reloc: RelocConfig | None = None,
    blocked_head_rule: bool = True,
    should_stop: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Closed-loop CEM navigation on ``n_goals`` random start/goal pairs (A* reachable, ``min_dist``–
    ``max_dist`` apart, outside ``blocked`` cells such as the ``coverage_grid``; ``goals`` fixes the
    pairs instead). Success: the robot base comes within ``goal_radius`` of the goal within
    ``max_steps`` planner steps (docs/03 M4). The A* baseline is the shortest path length on the same
    grid, reported per goal. The robot starts facing the goal up to ``yaw_noise`` radians off (0 =
    facing it). Every executed frame is observed; the planner's context is the last ``context`` latent
    steps (the predictor's training context) with the actions that produced them, and the goal latent
    comes from a short clip approaching the goal at full speed (``goal_clip``) rather than a repeated
    static view. Both are encoded from ``clip_len``-frame clips (the ``jepa_features`` clip length:
    V-JEPA attends over the whole clip, so latents of shorter clips live on another scale than the
    training latents). With a pose head and ``cem.pose_weight`` / ``cem.heading_weight`` > 0 the CEM
    cost adds the metric distance between the head's predicted pose at the horizon and the goal pose,
    expressed relative to the first context step's pose.

    **Obstacle-aware metric planning (ADR-010).** With ``waypoints`` the metric + heading terms aim at
    an intermediate goal pose: the point ``lookahead_m`` ahead along the A* path from the robot's
    estimated pose to the goal on the robot's inflated occupancy grid (``occupancy_from_program`` —
    the grid *is* the scene program, so this is the explicit world doing what it is for). The latent
    goal stays the final goal view. The path is re-planned after a step with a blocked move or when
    the estimate has left the path. With ``cem.collision_weight`` > 0 samples whose predicted poses
    cross occupied cells pay ``grid_collision``. ``localization`` says which pose the planner works
    from: ``"deadreckon"`` (the known start pose integrated with the pose head's one-step predictions
    of the executed steps — the planner never reads the simulator's pose during the episode; the
    eval still scores success on the true pose and reports the drift) or ``"gt"`` (the ablation:
    the simulator's pose, so the effect of localisation error is a separate column).

    **Blocked-step head (ADR-013).** With a blocked head the dead-reckoning step applies no
    translation (rotation only) when the head's probability that the executed action is blocked
    exceeds ``cem.blocked_threshold`` — the pose head, trained on rollouts without blocked steps,
    used to predict ≈ 0.07 m of progress per blocked frame and the estimate ran ahead of the robot.
    ``cem.blocked_weight`` adds the mean predicted blocked probability of a CEM sample to its cost.
    Per goal the eval records the head's probability for every executed step next to the truth
    (``blocked_pred_trace`` / ``blocked_true_trace``) and scores it (``blocked_head``).

    ``yaw_source`` (dead reckoning only): ``"command"`` (the headline since ADR-014) integrates the
    commanded rotation of the executed frames (ω · max_w · dt, which the executor applies in full
    whether or not the move is blocked — the robot's own odometry knows it), keeping the head for
    the translation; ``"head"`` integrates the pose head's heading change (the v7 / v8 protocol,
    kept as an ablation: its misses carried 38–98° of heading drift against 1–19° on the hits).

    **Back-off** (``backoff_after`` > 0): after ``backoff_after`` consecutive planner steps that each
    had a blocked move, the robot reverses for ``backoff_steps`` steps at ``backoff_speed`` (a
    normalised speed, no rotation) instead of planning, then the carrot path is re-planned from the
    estimate; the head still predicts the executed motion for dead reckoning (``evaluate_sequence``).
    The wedged misses (room v8 goal 10: 67 blocked moves of 80) press into the band for the whole
    episode because the carrot keeps pulling through it.

    **Re-localisation against the explicit world (ADR-014).** With ``reloc`` (``RelocConfig``,
    ``every`` > 0; dead reckoning only) the estimate is corrected after every ``every``-th planner
    step: the scene is rendered at a coarse-to-fine grid of candidate poses around the estimate
    (``±xy_m``, ``±yaw_deg``) with the same renderer and assets that produce the observations, and the
    estimate moves to the candidate whose frame matches the observed one best (``eval.relocalize``).
    Per goal ``reloc_trace`` records the drift before and after each correction; ``drift_m`` / the
    drift trace are the corrected estimate's. The observation is itself a splat render here, so the
    photometric match is at its best case: the number measures what re-localisation does to the
    dead-reckoning drift, not camera-to-splat robustness.

    **Blocked-head diagnostics (Part H).** ``blocked_head_rule`` False keeps the head out of the
    dead-reckoning rule (its probability is still traced and scored, so it stays a reported
    diagnostic). For every executed step the eval also records whether the planner's context window
    held a blocked frame or a commanded stop (``blocked_ctx_blocked_trace`` / ``blocked_ctx_stop_trace``)
    and the head's highest probability over all CEM samples' first action (``blocked_max_trace``);
    ``blocked_head_diag`` summarises them over the steps the grid refused. ``should_stop`` (the kernel
    budget) ends the run between goals; ``n_goals`` then counts the goals actually run."""
    cem = cem or CemConfig(horizon=4, n_samples=32, n_elite=6, n_iter=3)
    if localization not in LOCALIZATIONS:
        raise ValueError(f"localization must be one of {LOCALIZATIONS}, got {localization!r}")
    if yaw_source not in ("head", "command"):
        raise ValueError(f"yaw_source must be 'head' or 'command', got {yaw_source!r}")
    deadreckon = localization == "deadreckon"
    use_reloc = deadreckon and reloc is not None and reloc.every > 0
    use_pose = model.pose_head is not None and (cem.pose_weight > 0 or cem.heading_weight > 0)
    use_coll = model.pose_head is not None and cem.collision_weight > 0
    rng = np.random.default_rng(seed)
    grid = occupancy_from_program(
        program, 0.1, inflate=(program.robots[0].radius if program.robots else 0.3) + 0.05, blocked=blocked
    )
    coll_grid = grid.inflated(collision_margin_m) if collision_margin_m > 0 else grid
    anchor_current = cem.pose_anchor == "current"
    mean = torch.tensor(norm["mean"]) if norm and norm.get("mean") else None
    std = torch.tensor(norm["std"]) if norm and norm.get("std") else None
    ctrl = DiffDriveController()
    tb = encoder.tubelet
    context = max(1, int(context))
    clip_len = max(tb, (int(clip_len) // tb) * tb)
    results: list[dict[str, Any]] = []

    def _norm(z: torch.Tensor) -> torch.Tensor:
        return (z - mean.to(z.device)) / std.to(z.device) if mean is not None and std is not None else z

    n_episodes = len(goals) if goals is not None else n_goals
    stopped_early = False
    for g in range(n_episodes):
        if should_stop is not None and g > 0 and should_stop():
            # the kernel budget: stop between goals and report the goals actually run (``n_goals``),
            # so a pooled k / N stays honest instead of overrunning the kernel's time limit
            log.warning("budget spent after %d of %d goals; the run stops here", g, n_episodes)
            stopped_early = True
            break
        world = World.from_program(program)
        path = None
        if goals is not None:
            start, goal = np.asarray(goals[g][0], np.float64)[:2], np.asarray(goals[g][1], np.float64)[:2]
            dist = float(np.linalg.norm(goal - start))
            path = plan_path(grid, start, goal)
            if path is None:
                log.warning("goal %d: no A* path from %s to %s, skipped", g, start, goal)
                continue
        else:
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
        path_corners = max(0, len(pts) - 2)  # vertices of the simplified A* path besides start and goal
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
        poses: list[np.ndarray] = []  # robot (x, y, yaw) at each observed frame (simulator truth)
        est: list[np.ndarray] = []  # the planner's pose estimate per frame (= poses under ``gt``)
        acts: list[np.ndarray] = []  # normalised action executed after each observed frame
        success = False
        prev: torch.Tensor | None = None
        steps_used = 0
        travelled = 0.0
        closest = dist
        n_blocked = 0
        n_replans = 0
        n_waypoint_steps = 0
        last_step_blocked = 0
        consec_blocked = 0  # planner steps in a row with a blocked move (back-off trigger)
        backoff_left = 0
        n_backoffs = 0
        force_replan = False
        wp_path: list[np.ndarray] | None = None
        if waypoints:  # the carrot path keeps the safety margin when the margin grid still connects them
            margin_path = plan_path(coll_grid, start, goal) if coll_grid is not grid else None
            wp_path = [np.asarray(q, dtype=np.float64) for q in margin_path] if margin_path is not None else pts
        trace: list[float] = []  # latent distance of the current observation to the goal per step
        plan_trace: list[float] = []  # planner's predicted distance to the goal pose at its horizon per step
        pose_err: list[float] = []  # pose head: predicted vs executed relative pose after one step
        drift_trace: list[float] = []  # |estimate − truth| of the latest estimated frame per step
        target_trace: list[list[float]] = []  # world xy of the goal pose the metric terms aimed at per step
        coll_trace: list[float] = []  # collision term of the chosen sequence per step
        blk_pred_trace: list[float] = []  # blocked head: probability that the executed action is blocked
        blk_true_trace: list[float] = []  # fraction of the executed step's frames the grid refused
        blk_ctx_blocked_trace: list[bool] = []  # the context window held a frame the grid refused
        blk_ctx_stop_trace: list[bool] = []  # the context window held a commanded stop (|v|, |ω| < 0.1)
        blk_max_trace: list[float | None] = []  # highest blocked probability over the CEM samples (None: back-off)
        frame_blocked: list[bool] = []  # per executed frame: the grid refused the move
        n_est_blocked = 0  # dead-reckoning steps integrated as rotation-only on the head's say-so
        reloc_trace: list[dict[str, float]] = []  # re-localisation: drift before / after, shift, renders
        last_est_frame = 0
        t_goal = time.time()
        pos, yaw = world.robot_pose()
        for step in range(max_steps):
            steps_used = step + 1
            if not frames:
                frames.append(_observe(world, assets, renderer, *image))
                poses.append(np.array([pos[0], pos[1], yaw], np.float64))
                est.append(poses[0].copy())  # the start pose is known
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
            ref_idx = max(0, len(frames) - context * tb)
            cur = est[last_est_frame]  # the latest estimate (the first frame of the last executed step)
            # the frame the planner's poses live in: the first context step (the head's native output)
            # or the last one (``pose_anchor: current``) — the planner's own estimate of that pose
            anchor_idx = last_est_frame if anchor_current else ref_idx
            ref_true = poses[anchor_idx]
            ref = est[anchor_idx]
            # intermediate goal pose from the explicit world: A* on the robot's grid from the estimate
            target_xy, target_yaw, is_final = goal, heading, True
            if wp_path is not None:
                off_path = carrot(wp_path, cur[:2], 0.0)[0]
                lost = float(np.linalg.norm(off_path - cur[:2])) > lookahead_m
                if step > 0 and (last_step_blocked > 0 or lost or force_replan):
                    force_replan = False
                    new_path = plan_path(coll_grid, cur[:2], goal) if coll_grid is not grid else None
                    if new_path is None:
                        new_path = plan_path(grid, cur[:2], goal)
                    n_replans += 1
                    if new_path is not None:
                        wp_path = [np.asarray(q, dtype=np.float64) for q in new_path]
                target_xy, target_yaw, is_final = carrot(wp_path, cur[:2], lookahead_m)
                if is_final:
                    target_xy, target_yaw = goal, heading
                else:
                    n_waypoint_steps += 1
            target_trace.append([round(float(target_xy[0]), 3), round(float(target_xy[1]), 3)])
            goal_pose = torch.from_numpy(relative_goal(ref, target_xy, target_yaw)) if use_pose else None
            collision = grid_collision(coll_grid, ref) if use_coll else None
            if backoff_after > 0 and backoff_left == 0 and consec_blocked >= backoff_after:
                backoff_left = backoff_steps
                n_backoffs += 1
                consec_blocked = 0
            if backoff_left > 0:  # back off: reverse straight, no planning this step
                backoff_left -= 1
                override = torch.tensor([[float(backoff_speed), 0.0]] * cem.horizon, dtype=torch.float32)
                plan = evaluate_sequence(model, z_ctx, override, cem, past)
                prev = None
                if backoff_left == 0:
                    force_replan = True
            else:
                plan = cem_plan(model, z_ctx, z_goal, cem, prev, past, goal_pose=goal_pose, collision=collision)
            seq = plan.actions
            if goal_pose is not None and plan.pose is not None:
                plan_trace.append(round(float((plan.pose[-1, :2] - goal_pose[:2]).norm()), 3))
            coll_trace.append(round(plan.parts.get("collision", 0.0), 3))
            p_blk = float(plan.blocked[0]) if plan.blocked is not None else None
            if p_blk is not None:
                blk_pred_trace.append(round(p_blk, 3))
                n_ctx = need - 1  # executed frames inside the context window
                blk_ctx_blocked_trace.append(
                    bool(any(frame_blocked[-n_ctx:])) if n_ctx > 0 and frame_blocked else False
                )
                blk_ctx_stop_trace.append(bool(np.any(np.all(np.abs(ctx_acts) < 0.1, axis=1))) if n_ctx > 0 else False)
                blk_max_trace.append(round(plan.blocked_max, 3) if plan.blocked_max is not None else None)
            a = seq[0]
            if backoff_left == 0 and not force_replan:
                prev = torch.cat([seq[1:], seq[-1:]], 0)
            v, w = float(a[0]) * ctrl.max_v, float(a[1]) * ctrl.max_w
            first_new = len(frames)  # index of the predicted step's first frame = the one we arrive at next
            last_step_blocked = 0
            kin = cur.copy()  # kinematic fallback for the estimate when the model has no pose head
            for _ in range(tb):
                p2, y2 = DiffDriveController.integrate(pos, yaw, v, w, 1.0 / fps)
                if grid.is_free(p2[:2]):
                    travelled += float(np.linalg.norm(p2[:2] - pos[:2]))
                    pos = p2
                else:
                    n_blocked += 1  # blocked: only the rotation is applied (as the rollout executor does)
                    last_step_blocked += 1
                frame_blocked.append(not grid.is_free(p2[:2]))
                yaw = y2
                world.set_robot_pose(pos, yaw)
                world.advance(1.0 / fps)
                acts.append(np.array([float(a[0]), float(a[1])], np.float32))
                frames.append(_observe(world, assets, renderer, *image))
                poses.append(np.array([pos[0], pos[1], yaw], np.float64))
                k2, ky = DiffDriveController.integrate(kin, float(kin[2]), v, w, 1.0 / fps)
                kin = np.array([k2[0], k2[1], ky], np.float64)
            pos, yaw = world.robot_pose()
            consec_blocked = consec_blocked + 1 if last_step_blocked > 0 else 0
            if p_blk is not None:
                blk_true_trace.append(round(last_step_blocked / tb, 3))
            if deadreckon:
                # the head's prediction for the first frame of the executed step, relative to ``ref``
                # (its estimate), composed into the world: that is all the planner knows of its motion
                if plan.pose is not None:
                    rel = plan.pose[0].numpy()
                    if blocked_head_rule and p_blk is not None and p_blk > cem.blocked_threshold:
                        rel = np.array([0.0, 0.0, rel[2], rel[3]], np.float32)  # blocked: rotation only
                        n_est_blocked += 1
                    if yaw_source == "command":
                        # heading from the executed commands between the anchor frame and this one
                        dyaw = sum(float(acts[k][1]) for k in range(anchor_idx, first_new)) * ctrl.max_w / fps
                        rel = np.array([rel[0], rel[1], np.sin(dyaw), np.cos(dyaw)], np.float32)
                    est_first = compose_pose(ref, rel)
                else:
                    est_first = kin
                est.extend([est_first.copy() for _ in range(tb)])
            else:
                est.extend(p.copy() for p in poses[first_new:])
            last_est_frame = first_new
            if use_reloc and (step + 1) % reloc.every == 0:  # type: ignore[union-attr]
                # correct the estimate of the observed frame ``first_new`` against that observation
                # by rendering the explicit world at candidate poses around it (ADR-014)
                obj_now = {o.id: world.object_pose(o.id) for o in program.objects}
                z_robot = float(pos[2])

                def _render(p: np.ndarray, obj: Any = obj_now, z: float = z_robot) -> np.ndarray:
                    return _observe_at(assets, renderer, obj, np.array([p[0], p[1], z]), float(p[2]), *image)

                before_m = float(np.linalg.norm(est[first_new][:2] - poses[first_new][:2]))
                before_deg = float(
                    np.degrees(abs((est[first_new][2] - poses[first_new][2] + np.pi) % (2 * np.pi) - np.pi))
                )
                new_est, rec = relocalize(frames[first_new], est[first_new], _render, reloc)
                for k in range(first_new, len(est)):
                    est[k] = new_est.copy()
                after_m = float(np.linalg.norm(new_est[:2] - poses[first_new][:2]))
                after_deg = float(np.degrees(abs((new_est[2] - poses[first_new][2] + np.pi) % (2 * np.pi) - np.pi)))
                reloc_trace.append(
                    {
                        "step": step,
                        "drift_before_m": round(before_m, 3),
                        "drift_after_m": round(after_m, 3),
                        "drift_before_deg": round(before_deg, 2),
                        "drift_after_deg": round(after_deg, 2),
                        "shift_m": round(rec["shift_m"], 3),
                        "shift_deg": round(rec["shift_deg"], 2),
                        "score_est": round(rec["score_est"], 3),
                        "score_best": round(rec["score_best"], 3),
                        "n_renders": rec["n_renders"],
                    }
                )
            drift_trace.append(round(float(np.linalg.norm(est[first_new][:2] - poses[first_new][:2])), 3))
            if plan.pose is not None:
                # the head's one-step prediction against the pose the step actually produced (the
                # predicted step's first frame = the frame we arrived at first, both relative to the
                # true reference pose)
                actual = relative_goal(ref_true, poses[first_new][:2], float(poses[first_new][2]))
                pose_err.append(float(np.linalg.norm(plan.pose[0, :2].numpy() - actual[:2])))
        final = float(np.linalg.norm(world.robot_pose()[0][:2] - goal))
        drift_m = float(np.linalg.norm(est[last_est_frame][:2] - poses[last_est_frame][:2]))
        drift_deg = float(
            np.degrees(abs((est[last_est_frame][2] - poses[last_est_frame][2] + np.pi) % (2 * np.pi) - np.pi))
        )
        results.append(
            {
                "goal": g,
                "seed": seed,
                "success": success,
                "steps": steps_used,
                "final_dist": final,
                "start_dist": dist,
                "closest": closest,
                "astar_path_m": astar_m,
                "path_corners": path_corners,
                "travelled_m": travelled,
                "n_blocked_moves": n_blocked,
                "n_replans": n_replans,
                "n_backoffs": n_backoffs,
                "n_waypoint_steps": n_waypoint_steps,
                "drift_m": drift_m,
                "drift_deg": drift_deg,
                "drift_trace": drift_trace,
                "est_final": [round(float(v), 4) for v in est[last_est_frame]],  # the planner's final belief
                "pose_final": [round(float(v), 4) for v in poses[last_est_frame]],
                "goal_pose_trace": target_trace,
                "collision_trace": coll_trace,
                "blocked_pred_trace": blk_pred_trace,
                "blocked_true_trace": blk_true_trace,
                "blocked_ctx_blocked_trace": blk_ctx_blocked_trace,
                "blocked_ctx_stop_trace": blk_ctx_stop_trace,
                "blocked_max_trace": blk_max_trace,
                "n_est_blocked": n_est_blocked,
                "blocked_head_acc": (
                    float(
                        np.mean(
                            [
                                (p > cem.blocked_threshold) == (t > 0.5)
                                for p, t in zip(blk_pred_trace, blk_true_trace, strict=True)
                            ]
                        )
                    )
                    if blk_pred_trace
                    else None
                ),
                "n_reloc": len(reloc_trace),
                "reloc_trace": reloc_trace,
                "drift_before_reloc_m": (
                    float(np.mean([r["drift_before_m"] for r in reloc_trace])) if reloc_trace else None
                ),
                "drift_after_reloc_m": (
                    float(np.mean([r["drift_after_m"] for r in reloc_trace])) if reloc_trace else None
                ),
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
            "goal %d: %s in %d steps, start→goal %.2f m, final %.2f m, closest %.2f m, A* %.2f m (%d corners), "
            "drove %.2f m, %d blocked, %d re-plans, %d waypoint steps, %d steps held by the blocked head, "
            "%d re-localisations, drift %.2f m, latent dist %.3f→%.3f (min %.3f) (%.0fs)",
            g,
            "success" if success else "miss",
            steps_used,
            dist,
            final,
            closest,
            astar_m,
            path_corners,
            travelled,
            n_blocked,
            n_replans,
            n_waypoint_steps,
            n_est_blocked,
            len(reloc_trace),
            drift_m,
            trace[0] if trace else float("nan"),
            trace[-1] if trace else float("nan"),
            min(trace) if trace else float("nan"),
            time.time() - t_goal,
        )
    n = len(results)
    k = int(sum(bool(r["success"]) for r in results))
    return {
        "n_goals": n,
        "n_goals_requested": n_episodes,
        "stopped_early": stopped_early,
        "seed": seed,
        "successes": k,
        "wilson95": list(wilson_interval(k, n)) if n else None,
        "success_rate": float(np.mean([r["success"] for r in results])) if n else 0.0,
        "astar_success_rate": 1.0 if n else 0.0,  # every sampled goal has an A* path by construction
        "mean_final_dist": float(np.mean([r["final_dist"] for r in results])) if n else float("nan"),
        "mean_closest": float(np.mean([r["closest"] for r in results])) if n else float("nan"),
        "mean_start_dist": float(np.mean([r["start_dist"] for r in results])) if n else float("nan"),
        "mean_drift_m": float(np.mean([r["drift_m"] for r in results])) if n else float("nan"),
        "total_blocked_moves": int(sum(int(r["n_blocked_moves"]) for r in results)),
        "total_replans": int(sum(int(r["n_replans"]) for r in results)),
        "total_backoffs": int(sum(int(r["n_backoffs"]) for r in results)),
        "backoff_after": backoff_after,
        "backoff_steps": backoff_steps,
        "total_est_blocked": int(sum(int(r["n_est_blocked"]) for r in results)),
        "mean_drift_deg": float(np.mean([r["drift_deg"] for r in results])) if n else float("nan"),
        # re-localisation (ADR-014): corrections made, how far they moved the estimate and the drift
        # of the estimated frame just before / after them, over every correction of every goal
        "total_relocs": int(sum(int(r["n_reloc"]) for r in results)),
        "mean_reloc_shift_m": (
            float(np.mean([t["shift_m"] for r in results for t in r["reloc_trace"]]))
            if any(r["reloc_trace"] for r in results)
            else None
        ),
        "mean_drift_before_reloc_m": (
            float(np.mean([t["drift_before_m"] for r in results for t in r["reloc_trace"]]))
            if any(r["reloc_trace"] for r in results)
            else None
        ),
        "mean_drift_after_reloc_m": (
            float(np.mean([t["drift_after_m"] for r in results for t in r["reloc_trace"]]))
            if any(r["reloc_trace"] for r in results)
            else None
        ),
        "reloc": (
            {"every": reloc.every, "xy_m": reloc.xy_m, "yaw_deg": reloc.yaw_deg, "steps": reloc.steps}
            if use_reloc and reloc is not None
            else {"every": 0}
        ),
        "image": [int(image[0]), int(image[1])],
        # the blocked head against the executor over every executed step of every goal
        "blocked_head": (
            binary_scores(
                np.concatenate([np.asarray(r["blocked_pred_trace"], np.float64) for r in results]),
                np.concatenate([np.asarray(r["blocked_true_trace"], np.float64) for r in results]),
                cem.blocked_threshold,
            )
            if any(r["blocked_pred_trace"] for r in results)
            else {"available": False}
        ),
        "blocked_head_rule": blocked_head_rule,
        "blocked_head_diag": blocked_head_diagnostics(results, cem.blocked_threshold),
        "context": context,
        "goal_clip": goal_clip,
        "clip_len": clip_len,
        "metric_goal": use_pose,
        "waypoints": waypoints,
        "lookahead_m": lookahead_m,
        "collision_margin_m": collision_margin_m,
        "localization": localization,
        "yaw_source": yaw_source,
        "cem": {
            "horizon": cem.horizon,
            "n_samples": cem.n_samples,
            "pose_weight": cem.pose_weight,
            "heading_weight": cem.heading_weight,
            "collision_weight": cem.collision_weight,
            "pose_anchor": cem.pose_anchor,
            "blocked_weight": cem.blocked_weight,
            "blocked_threshold": cem.blocked_threshold,
        },
        "mean_pose_err_1step_m": (
            float(np.mean([r["pose_err_1step_m"] for r in results if r["pose_err_1step_m"] is not None]))
            if any(r["pose_err_1step_m"] is not None for r in results)
            else None
        ),
        "per_goal": results,
    }
