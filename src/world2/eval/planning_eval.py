"""Closed-loop navigation with the latent planner inside the simulator (success rate vs A*)."""

from __future__ import annotations

import time
from collections.abc import Callable, Collection, Iterable, Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import Any

import numpy as np
import torch

from world2.common.io import to_uint8
from world2.common.log import get_logger
from world2.eval.navigation_baseline import execute_astar
from world2.eval.relocalize import RelocConfig, relocalize
from world2.jepa.encoder import VideoEncoder
from world2.jepa.features import frames_to_tensor
from world2.jepa.planner import CemConfig, cem_plan, evaluate_sequence, posterior_check, probe_first_step
from world2.jepa.predictor import ActionConditionedPredictor
from world2.jepa.route import make_guide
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
PROBE_CLASSES = ("forward", "turn", "reverse")
# what corrects the dead-reckoning step of a blocked move (S2 plan D6): the blocked head before the fact (the
# default), nothing (re-localisation alone), or the moved-or-stayed check on the observed frame (fix B, Task 5)
BLOCKED_CORRECTIONS = ("head", "none", "posterior")


def probe_classes(panel: np.ndarray | Sequence[Sequence[float]]) -> list[str]:
    """The class of each probe action [v, w] (S2 §6.1, plan ruling D4): ``forward`` for v > 0, ``turn``
    for v = 0 (in place), ``reverse`` for v < 0."""
    return [PROBE_CLASSES[0] if v > 0 else PROBE_CLASSES[1] if v == 0 else PROBE_CLASSES[2] for v, _w in panel]


def probe_panel(probe: dict[str, Any]) -> np.ndarray:
    """``probe["actions"]`` as a (K, 2) float64 panel of normalised actions in [-1, 1]."""
    panel = np.asarray(probe.get("actions"), np.float64)
    if panel.ndim != 2 or panel.shape[0] == 0 or panel.shape[1] != 2:
        raise ValueError(f"probe.actions must be a non-empty list of [v, w] pairs, got shape {panel.shape}")
    if not np.isfinite(panel).all() or (np.abs(panel) > 1).any():
        raise ValueError("probe.actions must be finite and inside the normalised range [-1, 1]")
    return panel


def step_blocked_fraction(
    grid: OccupancyGrid,
    pos: np.ndarray,
    yaw: float,
    v: float,
    w: float,
    tb: int,
    dt: float,
    ctrl: DiffDriveController | None = None,
) -> float:
    """Simulator truth for one planner step of the normalised action (``v``, ``w``) from the true pose
    (``pos``, ``yaw``): the executor of ``planning_success`` repeated without the world (scale by
    ``max_v`` / ``max_w``, ``tb`` sub-steps of ``integrate(pos, yaw, v, w, dt)``, a sub-step whose end
    is not ``grid.is_free`` keeps the position and applies the rotation). Returns the fraction of the
    sub-steps refused; ``> 0.5`` is the majority label, ``> 0`` the any-blocked label (plan ruling D5)."""
    c = ctrl or DiffDriveController()
    vv, ww = float(v) * c.max_v, float(w) * c.max_w
    p = np.array([float(pos[0]), float(pos[1]), float(pos[2]) if len(pos) > 2 else 0.0], np.float64)
    y = float(yaw)
    refused = 0
    for _ in range(tb):
        p2, y2 = DiffDriveController.integrate(p, y, vv, ww, dt)
        if grid.is_free(p2[:2]):
            p = p2
        else:
            refused += 1
        y = y2
    return refused / tb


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


def planning_grid(program: SceneProgram, blocked: OccupancyGrid | None = None) -> OccupancyGrid:
    """The robot's inflated planning grid (0.1 m cells, robot radius + 5 cm, ``blocked`` cells such as
    the ``coverage_grid`` added): the grid ``planning_success`` samples episodes and plans A* on."""
    return occupancy_from_program(
        program, 0.1, inflate=(program.robots[0].radius if program.robots else 0.3) + 0.05, blocked=blocked
    )


@dataclass(frozen=True)
class Episode:
    """One start/goal pair of the planning eval: ``path`` is the A* path on the planning grid,
    ``heading`` the bearing from start to goal and ``yaw0`` the start yaw (``heading`` + noise)."""

    goal: int
    start: np.ndarray
    goal_xy: np.ndarray
    path: list[Any]
    heading: float
    yaw0: float


def episode_key(start: Any, goal_xy: Any) -> tuple[float, ...]:
    """The identity of an episode's positions: the floats of ``start`` then ``goal_xy`` (never the goal index).
    ``sample_episodes(exclude=...)`` and ``blocked_motion.check_disjoint`` both compare these keys."""
    return (*(float(x) for x in start), *(float(x) for x in goal_xy))


def episode_keys(episodes: Iterable[Episode | None]) -> frozenset[tuple[float, ...]]:
    """The ``episode_key`` of every episode of ``episodes`` (``None`` entries are skipped)."""
    return frozenset(episode_key(e.start, e.goal_xy) for e in episodes if e is not None)


def _episode(
    index: int, start: np.ndarray, goal: np.ndarray, path: list[np.ndarray], rng: np.random.Generator, yaw_noise: float
) -> Episode:
    heading = float(np.arctan2(goal[1] - start[1], goal[0] - start[0]))
    yaw0 = heading + float(rng.uniform(-yaw_noise, yaw_noise))
    return Episode(index, start, goal, list(path), heading, yaw0)


def sample_episodes(
    grid: OccupancyGrid,
    n_goals: int,
    seed: int,
    yaw_noise: float,
    min_dist: float,
    max_dist: float,
    goals: Sequence[tuple[np.ndarray, np.ndarray]] | None = None,
    *,
    exclude: Collection[tuple[float, ...]] | None = None,
) -> list[Episode | None]:
    """The episodes of ``planning_success`` in its rng order: per goal up to 50 tries of two
    ``random_free_point`` draws (``min_dist``–``max_dist`` apart, A* reachable), then one yaw draw
    ``uniform(-yaw_noise, yaw_noise)``. With ``goals`` only the yaw is drawn; a pair without an A*
    path is skipped without a draw. ``None`` marks a goal index that produced no episode. Skipped goals are
    logged as a warning with the requested and skipped counts, and a second warning when no episode is left.

    ``exclude`` (``episode_key`` tuples; default ``None`` = the draw above, draw for draw) names ``(start, goal)``
    pairs that must not be drawn: a candidate that passed the distance test and whose key is in ``exclude`` is
    rejected before ``plan_path`` is called and uses up one of the goal's 50 tries, like a pair at the wrong
    distance; each rejection is logged at ``info``. Goal indices stay ``0 … n_goals - 1`` and the draw stays
    deterministic for (grid, seed, n_goals, exclude). Start and goal are cell centres of the grid, so two seeds
    can draw the same pair: the S2 evaluation draw uses ``exclude`` to stay disjoint from the tuning episodes.
    ``exclude`` together with ``goals`` raises ``ValueError`` (fixed pairs are not drawn)."""
    if exclude is not None and goals is not None:
        raise ValueError("exclude and goals together: fixed pairs are not drawn, so there is nothing to reject")
    episodes = _draw_episodes(grid, n_goals, np.random.default_rng(seed), yaw_noise, min_dist, max_dist, goals, exclude)
    _warn_skips(episodes)
    return episodes


def _draw_episodes(
    grid: OccupancyGrid,
    n_goals: int,
    rng: np.random.Generator,
    yaw_noise: float,
    min_dist: float,
    max_dist: float,
    goals: Sequence[tuple[np.ndarray, np.ndarray]] | None,
    exclude: Collection[tuple[float, ...]] | None,
) -> list[Episode | None]:
    if goals is None and grid.occupied.all():
        return [None] * n_goals
    out: list[Episode | None] = []
    for g in range(len(goals) if goals is not None else n_goals):
        path = None
        if goals is not None:
            start, goal = np.asarray(goals[g][0], np.float64)[:2], np.asarray(goals[g][1], np.float64)[:2]
            path = plan_path(grid, start, goal)
            if path is None:
                log.warning("goal %d: no A* path from %s to %s, skipped", g, start, goal)
                out.append(None)
                continue
        else:
            for _ in range(50):
                start, goal = random_free_point(grid, rng), random_free_point(grid, rng)
                dist = float(np.linalg.norm(goal - start))
                if min_dist <= dist <= max_dist:
                    if exclude is not None and episode_key(start, goal) in exclude:
                        log.info("goal %d: pair %s -> %s repeats an excluded episode, rejected", g, start, goal)
                        continue
                    path = plan_path(grid, start, goal)
                    if path is not None:
                        break
            else:
                out.append(None)
                continue
        assert path is not None
        out.append(_episode(g, start, goal, path, rng, yaw_noise))
    return out


def _warn_skips(out: Sequence[Episode | None]) -> None:
    n_skipped = sum(e is None for e in out)
    if n_skipped:  # log only: the draw, the records and the gates are unchanged
        log.warning("%d goals requested, %d skipped (no start and goal with an A* path)", len(out), n_skipped)
        if n_skipped == len(out):
            log.warning("zero episodes remain: every success rate of this evaluation is a reading from zero episodes")


@dataclass(frozen=True)
class ContextOut:
    """The planner's context at one step: ``z_ctx`` the last ``context`` normalised latents, ``past``
    the per-step actions between them (``None`` for ``context`` 1), ``info`` the ``context_trace`` row."""

    z_ctx: torch.Tensor
    past: torch.Tensor | None
    info: dict[str, Any]


def _normalizer(norm: dict[str, Any] | None) -> Callable[[torch.Tensor], torch.Tensor]:
    mean = torch.tensor(norm["mean"]) if norm and norm.get("mean") else None
    std = torch.tensor(norm["std"]) if norm and norm.get("std") else None

    def _norm(z: torch.Tensor) -> torch.Tensor:
        return (z - mean.to(z.device)) / std.to(z.device) if mean is not None and std is not None else z

    return _norm


def encode_context(
    encoder: VideoEncoder,
    frames: Sequence[np.ndarray],
    actions: Sequence[np.ndarray],
    context: int,
    tb: int,
    clip_len: int,
    norm: dict[str, Any] | None,
    *,
    cache: dict[int, ContextOut] | None = None,
) -> ContextOut:
    """Encode the last ``max(context · tb, clip_len)`` observed ``frames`` as one clip (the first view
    repeated in front while the history is short), keep its last ``context`` latents normalised with
    ``norm``, and average the ``actions`` between the context frames over each tubelet (zeros in front
    while the history is short), as ``jepa.features`` does. With a ``cache`` (one episode's, keyed on
    ``len(frames)``) an entry is reused instead of re-encoded and a new one is stored."""
    return _encode_context(encoder, frames, actions, context, tb, clip_len, _normalizer(norm), cache=cache)


def _encode_context(
    encoder: VideoEncoder,
    frames: Sequence[np.ndarray],
    acts: Sequence[np.ndarray],
    context: int,
    tb: int,
    clip_len: int,
    _norm: Callable[[torch.Tensor], torch.Tensor],
    *,
    cache: dict[int, ContextOut] | None = None,
) -> ContextOut:
    if cache is not None and len(frames) in cache:
        return cache[len(frames)]
    need = context * tb
    n_clip = max(need, clip_len)
    ctx_frames = np.stack(frames[-n_clip:])
    hist = acts[-(need - 1) :] if need > 1 else []  # actions between the context frames
    ctx_acts = np.stack(hist) if len(hist) else np.zeros((0, 2), np.float32)
    if len(acts) < need - 1:  # not enough history yet: the first view at rest fills in
        ctx_acts = np.concatenate([np.zeros((need - 1 - len(acts), 2), np.float32), ctx_acts])
    if ctx_frames.shape[0] < n_clip:
        ctx_frames = np.concatenate([np.repeat(ctx_frames[:1], n_clip - ctx_frames.shape[0], 0), ctx_frames])
    assert ctx_acts.shape[0] == need - 1, (ctx_acts.shape, need)
    z_ctx = _norm(encoder.encode(frames_to_tensor(ctx_frames)[None])[0][-context:])
    info = {
        "observed_frames": min(len(frames), n_clip),
        "padded_frames": max(0, n_clip - len(frames)),
        "normalized_rms": float(z_ctx.float().square().mean().sqrt()),
        "normalized_abs_max": float(z_ctx.float().abs().max()),
    }
    # per-step action of the context transitions = mean over each tubelet (as in features.py)
    past = torch.from_numpy(ctx_acts[: (context - 1) * tb].reshape(context - 1, tb, 2).mean(1)) if context > 1 else None
    out = ContextOut(z_ctx, past, info)
    if cache is not None:
        cache[len(frames)] = out
    return out


MIN_DIST, MAX_DIST = 1.0, 3.0  # the start-goal distance band of every planning episode (m); one source


def _remaining_pairs(
    grid: OccupancyGrid, rng: np.random.Generator, count: int, taken: set[tuple[float, ...]]
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Draw uniformly without replacement over admissible ordered pairs using linear storage.

    A* forbids cutting corners, so its reachable components are exactly the 4-connected ones.
    Count eligible destinations per start, sample ranks in their concatenation and regenerate
    only the selected rows. Choosing components or starts uniformly would bias the pair draw.
    """
    from scipy.ndimage import label

    cells = grid.free_cells()
    if not len(cells):
        return []
    components, _ = label(~grid.occupied)
    parts = components[tuple(cells.T)]
    xy = np.array([grid.cell_to_world((int(r), int(c))) for r, c in cells])
    indices = {tuple(point): i for i, point in enumerate(xy)}
    excluded: dict[int, list[int]] = {}
    for key in taken:
        if key[:2] in indices and key[2:] in indices:
            excluded.setdefault(indices[key[:2]], []).append(indices[key[2:]])

    def destinations(i: int) -> np.ndarray:
        allowed = parts == parts[i]
        if i in excluded:
            allowed[excluded[i]] = False
        js = np.flatnonzero(allowed)
        delta = xy[js] - xy[i]
        distances = np.linalg.norm(delta, axis=1)
        # Match the scalar norm used by the original draw at both inclusive boundaries.
        for bound in (MIN_DIST, MAX_DIST):
            for k in np.flatnonzero(np.abs(distances - bound) < 1e-12):
                distances[k] = np.linalg.norm(delta[k])
        return js[(distances >= MIN_DIST) & (distances <= MAX_DIST)]

    ends = np.cumsum([len(destinations(i)) for i in range(len(cells))])
    total = int(ends[-1])
    pairs = []
    for rank in rng.choice(total, size=min(count, total), replace=False):
        i = int(np.searchsorted(ends, rank, side="right"))
        j = destinations(i)[rank - (ends[i - 1] if i else 0)]
        pairs.append((xy[i], xy[j]))
    return pairs


def sample_goal_panel(
    grid: OccupancyGrid,
    n_goals: int,
    seed: int,
    yaw_noise: float,
    *,
    exclude: Collection[tuple[float, ...]] | None = None,
) -> tuple[list[Episode | None], dict[str, Any]]:
    """Keep the first occurrence of each seeded pair, then fill skips and repeats before any drive.

    Finish the ordinary draw first so later starts, goals and yaws stay identical. Continue its
    RNG for the unused pairs and new yaws. A shortage remains explicit in the episode list.
    Fixed pairs and the frozen S2 protocol continue to use sample_episodes.
    """
    rng = np.random.default_rng(seed)
    panel = _draw_episodes(grid, n_goals, rng, yaw_noise, MIN_DIST, MAX_DIST, None, exclude)
    taken = set(exclude or ())
    skips = [i for i, ep in enumerate(panel) if ep is None]
    duplicates = []
    for i, ep in enumerate(panel):
        if ep is None:
            continue
        key = episode_key(ep.start, ep.goal_xy)
        if key in taken:
            duplicates.append(i)
            panel[i] = None
        taken.add(key)
    missing = sorted(skips + duplicates)
    filled = []
    if missing:
        pairs = _remaining_pairs(grid, rng, len(missing), taken)
        for i, (start, goal) in zip(missing, pairs, strict=False):
            path = plan_path(grid, start, goal)
            if path is None:
                raise RuntimeError("4-connected goal pair failed the planning grid's A* check")
            panel[i] = _episode(i, start, goal, path, rng, yaw_noise)
            filled.append(i)
    summary = {
        "method": "distinct_ordered_pairs_v1",
        "seed": seed,
        "initial_skips": skips,
        "duplicates": duplicates,
        "filled": filled,
        "n_sampled": sum(ep is not None for ep in panel),
    }
    log.info("goal sampling: %s", summary)
    _warn_skips(panel)
    return panel, summary


EVALUATION_STATUSES = ("not_measurable", "incomplete", "complete")


def goal_counts(episodes: Sequence[Any | None], n_completed: int) -> dict[str, int]:
    """The goal counts of one planning run: requested = sampled + sampling-skipped (a ``None`` episode: no start and
    goal with an A* path), sampled = completed + budget-unexecuted (the time budget ended the loop first)."""
    n_requested = len(episodes)
    n_sampled = sum(1 for ep in episodes if ep is not None)
    if not 0 <= n_completed <= n_sampled:
        raise ValueError(f"{n_completed} completed episodes of {n_sampled} sampled")
    return {
        "n_sampled_goals": n_sampled,
        "n_completed_goals": n_completed,
        "n_sampling_skipped_goals": n_requested - n_sampled,
        "n_budget_unexecuted_goals": n_sampled - n_completed,
    }


def evaluation_status(counts: dict[str, int]) -> str:
    """``not_measurable`` (no episode completed), ``incomplete`` (some sampled episodes left unexecuted) or
    ``complete`` (every sampled episode ran)."""
    if counts["n_completed_goals"] == 0:
        return "not_measurable"
    return "incomplete" if counts["n_budget_unexecuted_goals"] else "complete"


def not_measurable_reason(counts: dict[str, int]) -> str:
    """Why a run with no completed episode measures nothing, from its counts."""
    n_requested = counts["n_sampled_goals"] + counts["n_sampling_skipped_goals"]
    return (
        f"no episode completed: {n_requested} requested, {counts['n_sampled_goals']} sampled "
        f"({counts['n_sampling_skipped_goals']} had no start and goal with an A* path), "
        f"{counts['n_budget_unexecuted_goals']} left unexecuted by the time budget"
    )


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
    min_dist: float = MIN_DIST,
    max_dist: float = MAX_DIST,
    blocked: OccupancyGrid | None = None,
    yaw_noise: float | None = None,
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
    backoff_speed: float | None = None,
    reloc: RelocConfig | None = None,
    probe: dict[str, Any] | None = None,
    blocked_correction: str | None = None,
    *,
    route_guidance: bool = False,
    posterior_margin: float | None = None,
    should_stop: Callable[[], bool] | None = None,
    episodes: Sequence[Episode | None] | None = None,
) -> dict[str, Any]:
    """Closed-loop CEM navigation on ``n_goals`` random start/goal pairs (A* reachable, ``min_dist``–
    ``max_dist`` apart, outside ``blocked`` cells such as the ``coverage_grid``; ``goals`` fixes the
    pairs instead; ``episodes`` hands in the drawn list: it is run as given, ``sample_episodes`` is not called and
    ``n_goals``, ``seed``, ``min_dist``, ``max_dist`` and ``yaw_noise`` play no part in choosing episodes;
    ``episodes`` together with ``goals`` raises ``ValueError``). Success: the robot base comes within ``goal_radius``
    of the goal within ``max_steps`` planner steps (docs/03 M4). The A* baseline executes a path in a fresh world
    with true-pose feedback, the same starting heading, collision grid, and maximum frame budget.
    Reachability and path length are separate from measured execution success.
    The robot starts facing the goal up to ``yaw_noise`` radians off (0 =
    facing it; ``None``, the default, takes ``stages.STAGE_POLICY_DEFAULTS["yaw_noise"]``, the one copy).
    Every executed frame is observed; the planner's context is the last ``context`` latent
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

    **Route guidance (ADR-060).** Optionally constrain each CEM sample's first command to
    leave a clear continuation around bends. The guide integrates commands from the known
    start separately from the score's pose estimate. A refused move invalidates this nominal
    track and leaves the existing replanning and back-off policy in charge.

    **Blocked-step head (ADR-013).** With a blocked head the dead-reckoning step applies no
    translation (rotation only) when the head's probability that the executed action is blocked
    exceeds ``cem.blocked_threshold`` — the pose head, trained on rollouts without blocked steps,
    used to predict ≈ 0.07 m of progress per blocked frame and the estimate ran ahead of the robot.
    ``cem.blocked_weight`` adds the mean predicted blocked probability of a CEM sample to its cost.
    Per goal the eval records the head's probability for every executed step next to the truth
    (``blocked_pred_trace`` / ``blocked_true_trace``) and scores it (``blocked_head``).
    ``blocked_correction`` (S2, one of ``BLOCKED_CORRECTIONS``) says what corrects the dead-reckoning
    step: ``"head"`` (the rotation-only rule above), ``"none"`` (the head's prediction is
    recorded but never holds the estimate; ``cem.blocked_weight`` is independent of it) or ``"posterior"``
    (fix B, S2 §6.4 B: after every executed step the post-step context is encoded, and ``posterior_check``
    compares its last latent with the predictor's first-step predictions under the commanded action and under its
    rotation only; when ``d_cmd - d_rot > posterior_margin`` the robot is taken to have stayed and the
    dead-reckoning step is rotation-only, the head's probability playing no part; ``posterior_margin`` is
    required, a ``None`` margin raises ``ValueError``; without a pose head the check runs and is recorded but
    never corrects, the dead-reckoning step then being the commanded kinematics); ``None``, the default, takes
    ``stages.STAGE_POLICY_DEFAULTS["blocked_correction"]`` (``"head"``), the one copy. Only under ``posterior`` the
    per-goal row carries
    ``posterior_trace``: one record per executed step, ``{"posterior_stayed", "d_cmd", "d_rot"}`` (floats
    unrounded, as ``blocked_pred_trace``). Encoder calls per episode: 1 + S under ``head`` / ``none`` (goal
    latent, one context per step), 2 + S under ``posterior`` (the post-step encode also follows the last step).

    ``yaw_source`` (dead reckoning only): ``"command"`` (the headline since ADR-014) integrates the
    commanded rotation of the executed frames (ω · max_w · dt, which the executor applies in full
    whether or not the move is blocked — the robot's own odometry knows it), keeping the head for
    the translation; ``"head"`` integrates the pose head's heading change (the v7 / v8 protocol,
    kept as an ablation: its misses carried 38–98° of heading drift against 1–19° on the hits).

    **Back-off** (``backoff_after`` > 0): after ``backoff_after`` consecutive planner steps that each
    had a blocked move, the robot reverses for ``backoff_steps`` steps at ``backoff_speed`` (a
    normalised speed, no rotation; ``None``, the default, takes ``stages.STAGE_POLICY_DEFAULTS["backoff_speed"]``,
    the one copy) instead of planning, then the carrot path is re-planned from the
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

    **Counterfactual probe (S2 §6.1).** With ``probe`` (``{"actions": [[v, w], …]}``, the K-action panel
    of ``configs/blocked_motion.yaml``) every planner step, back-off steps included, scores each panel
    action with the blocked head from the current context (``probe_first_step``, one batched call)
    and labels it from the simulator's true pose (``step_blocked_fraction``). It runs after the plan
    and before the executor, draws from no rng and writes only to the trace: per goal ``probe_panel``
    (K, 2), ``probe_classes`` (K) and ``probe_trace``, one record per step with ``probe_p`` (K, float64,
    unrounded), ``probe_blocked_frac`` (K), ``is_backoff`` and ``true_pose`` (x, y, yaw). Without
    ``probe`` the output is unchanged.

    ``should_stop`` (the stage's time budget: ``jepa_plan_eval`` for the headline and every ablation, S2
    ``blocked_motion`` for every arm) is called before each episode starts, never inside one; when it returns
    true the loop ends and the output gains ``stopped_early: true`` (absent otherwise, so with ``None``
    the output is unchanged).

    **Goal counts (owner decision 2026-12-07).** ``n_goals`` = ``n_completed_goals`` (episodes that ran),
    ``n_requested_goals`` = ``n_sampled_goals`` + ``n_sampling_skipped_goals`` and ``n_sampled_goals`` =
    ``n_completed_goals`` + ``n_budget_unexecuted_goals`` (``goal_counts``); ``n_skipped_goals`` is the legacy
    total of both skips. ``evaluation_status`` is ``not_measurable`` / ``incomplete`` / ``complete``
    (``evaluation_status``). With no completed episode ``measurable`` is false, ``not_measurable_reason`` says
    why, and every rate and mean is ``None`` (never 0.0 or NaN); with one or more every other key is as before."""
    if max_steps <= 0 or fps <= 0 or goal_radius <= 0:
        raise ValueError("max_steps, fps and goal_radius must be positive")
    # a policy value not passed in is the stage's default, one copy (S2 [337] a); imported lazily like every
    # `world2.stages` use
    from world2.stages import STAGE_POLICY_DEFAULTS

    if yaw_noise is None:
        yaw_noise = float(STAGE_POLICY_DEFAULTS["yaw_noise"])
    if backoff_speed is None:
        backoff_speed = float(STAGE_POLICY_DEFAULTS["backoff_speed"])
    if blocked_correction is None:
        blocked_correction = str(STAGE_POLICY_DEFAULTS["blocked_correction"])
    cem = cem or CemConfig(horizon=4, n_samples=32, n_elite=6, n_iter=3)
    if route_guidance and (
        not waypoints or not np.all(np.asarray(cem.action_low) == -1) or not np.all(np.asarray(cem.action_high) == 1)
    ):
        raise ValueError("route guidance needs waypoints and normalised [-1, 1] action bounds")
    if localization not in LOCALIZATIONS:
        raise ValueError(f"localization must be one of {LOCALIZATIONS}, got {localization!r}")
    if yaw_source not in ("head", "command"):
        raise ValueError(f"yaw_source must be 'head' or 'command', got {yaw_source!r}")
    if blocked_correction not in BLOCKED_CORRECTIONS:
        raise ValueError(f"blocked_correction must be one of {BLOCKED_CORRECTIONS}, got {blocked_correction!r}")
    if blocked_correction == "posterior" and posterior_margin is None:
        raise ValueError("blocked_correction 'posterior' (fix B) needs a posterior_margin; got None")
    use_posterior = blocked_correction == "posterior"
    margin = 0.0 if posterior_margin is None else float(posterior_margin)  # used only when use_posterior
    deadreckon = localization == "deadreckon"
    panel = probe_panel(probe) if probe is not None else None
    if panel is not None and model.blocked_head is None:
        raise ValueError("the probe needs a blocked head; this checkpoint has none")
    panel_classes = probe_classes(panel) if panel is not None else None
    use_reloc = deadreckon and reloc is not None and reloc.every > 0
    use_pose = model.pose_head is not None and (cem.pose_weight > 0 or cem.heading_weight > 0)
    use_coll = model.pose_head is not None and cem.collision_weight > 0
    grid = planning_grid(program, blocked)
    coll_grid = grid.inflated(collision_margin_m) if collision_margin_m > 0 else grid
    anchor_current = cem.pose_anchor == "current"
    _norm = _normalizer(norm)
    ctrl = DiffDriveController()
    tb = encoder.tubelet
    context = max(1, int(context))
    clip_len = max(tb, (int(clip_len) // tb) * tb)
    results: list[dict[str, Any]] = []

    # the only draws of the eval's rng: every episode is sampled up front in the same order
    if episodes is not None and goals is not None:
        raise ValueError("episodes and goals together: pass the drawn list or the fixed pairs, not both")
    if episodes is None:
        episodes = sample_episodes(grid, n_goals, seed, yaw_noise, min_dist, max_dist, goals=goals)
    n_episodes = len(episodes)
    stopped_early = False
    for ep in episodes:
        if should_stop is not None and should_stop():
            stopped_early = True
            break
        if ep is None:
            continue
        g, start, goal, path, heading, yaw0 = ep.goal, ep.start, ep.goal_xy, ep.path, ep.heading, ep.yaw0
        world = World.from_program(program)
        dist = float(np.linalg.norm(goal - start))
        pts = [np.asarray(q, dtype=np.float64) for q in path]
        astar_m = float(sum(np.linalg.norm(b - a) for a, b in pairwise(pts)))
        path_corners = max(0, len(pts) - 2)  # vertices of the simplified A* path besides start and goal
        baseline = execute_astar(
            program, grid, start, goal, yaw0, fps=fps, max_frames=max_steps * tb, goal_radius=goal_radius
        )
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
        ctx_cache: dict[int, ContextOut] = {}  # this episode's context encodings, keyed on len(frames)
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
        guide = None
        if waypoints:  # the carrot path keeps the safety margin when the margin grid still connects them
            margin_path = plan_path(coll_grid, start, goal) if coll_grid is not grid else None
            wp_path = [np.asarray(q, dtype=np.float64) for q in margin_path] if margin_path is not None else pts
            if route_guidance:
                guide = make_guide(
                    grid,
                    start,
                    goal,
                    wp_path,
                    yaw0,
                    ctrl,
                    fps=fps,
                    tubelet=tb,
                    budget=max_steps,
                    goal_radius=goal_radius,
                )
        trace: list[float] = []  # latent distance of the current observation to the goal per step
        plan_trace: list[float] = []  # planner's predicted distance to the goal pose at its horizon per step
        pose_err: list[float] = []  # pose head: predicted vs executed relative pose after one step
        drift_trace: list[float] = []  # |estimate − truth| of the latest estimated frame per step
        target_trace: list[list[float]] = []  # world xy of the goal pose the metric terms aimed at per step
        coll_trace: list[float] = []  # collision term of the chosen sequence per step
        action_trace: list[list[float]] = []
        context_trace: list[dict[str, Any]] = []
        blk_pred_trace: list[float] = []  # blocked head: probability that the executed action is blocked
        blk_true_trace: list[float] = []  # fraction of the executed step's frames the grid refused
        n_est_blocked = 0  # dead-reckoning steps integrated as rotation-only on the head's say-so
        reloc_trace: list[dict[str, float]] = []  # re-localisation: drift before / after, shift, renders
        probe_trace: list[dict[str, Any]] = []  # counterfactual probe (S2 §6.1): scores and truth per step
        posterior_trace: list[dict[str, Any]] = []  # fix B (S2 §6.4 B): moved-or-stayed check per executed step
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
            if success or np.linalg.norm(pos[:2] - goal) < goal_radius:
                success = True
                break
            ctx = _encode_context(encoder, frames, acts, context, tb, clip_len, _norm, cache=ctx_cache)
            z_ctx, past = ctx.z_ctx, ctx.past
            context_trace.append(ctx.info)
            trace.append(round(float((z_ctx[-1] - z_goal).pow(2).mean()), 4))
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
            is_backoff = backoff_left > 0
            if backoff_left > 0:  # back off: reverse straight, no planning this step
                backoff_left -= 1
                override = torch.tensor([[float(backoff_speed), 0.0]] * cem.horizon, dtype=torch.float32)
                plan = evaluate_sequence(model, z_ctx, override, cem, past)
                prev = None
                if backoff_left == 0:
                    force_replan = True
            else:
                plan = cem_plan(
                    model,
                    z_ctx,
                    z_goal,
                    cem,
                    prev,
                    past,
                    goal_pose=goal_pose,
                    collision=collision,
                    project_first=guide.project if guide is not None and not guide.retired else None,
                )
            if panel is not None:  # after the plan, before the executor; reads truth, writes the trace only
                probe_p, _z1 = probe_first_step(model, z_ctx, panel, past)
                probe_trace.append(
                    {
                        "step": step,
                        "probe_p": [float(x) for x in probe_p],
                        "probe_blocked_frac": [
                            step_blocked_fraction(grid, pos, yaw, float(pa[0]), float(pa[1]), tb, 1.0 / fps, ctrl)
                            for pa in panel
                        ],
                        "is_backoff": is_backoff,
                        "true_pose": [float(pos[0]), float(pos[1]), float(yaw)],
                    }
                )
            seq = plan.actions
            if goal_pose is not None and plan.pose is not None:
                plan_trace.append(round(float((plan.pose[-1, :2] - goal_pose[:2]).norm()), 3))
            coll_trace.append(round(plan.parts.get("collision", 0.0), 3))
            p_blk = float(plan.blocked[0]) if plan.blocked is not None else None
            if p_blk is not None:
                blk_pred_trace.append(p_blk)
            a = seq[0]
            if guide is not None and not guide.retired:
                guide.advance(a)
            action_trace.append([float(x) for x in a])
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
                yaw = y2
                world.set_robot_pose(pos, yaw)
                world.advance(1.0 / fps)
                frame_distance = float(np.linalg.norm(world.robot_pose()[0][:2] - goal))
                closest = min(closest, frame_distance)
                success = success or frame_distance < goal_radius
                acts.append(np.array([float(a[0]), float(a[1])], np.float32))
                frames.append(_observe(world, assets, renderer, *image))
                poses.append(np.array([pos[0], pos[1], yaw], np.float64))
                k2, ky = DiffDriveController.integrate(kin, float(kin[2]), v, w, 1.0 / fps)
                kin = np.array([k2[0], k2[1], ky], np.float64)
            pos, yaw = world.robot_pose()
            stayed = False
            if use_posterior:  # the post-step context after every executed step, reused as the next context
                post = _encode_context(encoder, frames, acts, context, tb, clip_len, _norm, cache=ctx_cache)
                stayed, d_cmd, d_rot = posterior_check(
                    model, z_ctx, post.z_ctx[-1], a.detach().cpu().numpy(), past, margin
                )
                posterior_trace.append({"posterior_stayed": stayed, "d_cmd": d_cmd, "d_rot": d_rot})
            elif not success and step + 1 < max_steps:  # the next iteration's context, encoded once and reused there
                _encode_context(encoder, frames, acts, context, tb, clip_len, _norm, cache=ctx_cache)
            if guide is not None and last_step_blocked > 0:
                guide.retired = True
            consec_blocked = consec_blocked + 1 if last_step_blocked > 0 else 0
            if p_blk is not None:
                blk_true_trace.append(last_step_blocked / tb)
            if deadreckon:
                # the head's prediction for the first frame of the executed step, relative to ``ref``
                # (its estimate), composed into the world: that is all the planner knows of its motion
                if plan.pose is not None:
                    rel = plan.pose[0].numpy()
                    head_holds = blocked_correction == "head" and p_blk is not None and p_blk > cem.blocked_threshold
                    if head_holds or (use_posterior and stayed):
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
        closest = min(closest, final)
        success = success or final < goal_radius
        drift_m = float(np.linalg.norm(est[last_est_frame][:2] - poses[last_est_frame][:2]))
        drift_deg = float(
            np.degrees(abs((est[last_est_frame][2] - poses[last_est_frame][2] + np.pi) % (2 * np.pi) - np.pi))
        )
        probe_rows: dict[str, Any] = (
            {"probe_panel": panel.tolist(), "probe_classes": panel_classes, "probe_trace": probe_trace}
            if panel is not None
            else {}
        )
        if use_posterior:
            probe_rows["posterior_trace"] = posterior_trace
        if guide is not None:
            probe_rows["route_guidance"] = guide.record()
        results.append(
            {
                **probe_rows,
                "goal": g,
                "success": success,
                "steps": steps_used,
                "final_dist": final,
                "start_dist": dist,
                "closest": closest,
                "astar_path_m": astar_m,
                "astar_execution": baseline,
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
                "action_trace": action_trace,
                "context_trace": context_trace,
                "blocked_pred_trace": blk_pred_trace,
                "blocked_true_trace": blk_true_trace,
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
                "start_full": [float(start[0]), float(start[1])],
                "goal_full": [float(goal[0]), float(goal[1])],
                "yaw0_full": float(yaw0),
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
    counts = goal_counts(episodes, n)
    probe_out: dict[str, Any] = (
        {"probe": {"k": int(panel.shape[0]), "panel": panel.tolist(), "classes": panel_classes}}
        if panel is not None
        else {}
    )
    # Zero completed episodes measure nothing: rates and means are null (never 0.0 or NaN), with the reason.
    not_measurable = {} if n else {"not_measurable_reason": not_measurable_reason(counts)}
    return {
        **probe_out,
        **({"stopped_early": True} if stopped_early else {}),
        "blocked_head_available": model.blocked_head is not None,
        "blocked_trace_precision": "float32_unrounded",
        "n_goals": n,
        "success_rate": float(np.mean([r["success"] for r in results])) if n else None,
        "astar_success_rate": float(np.mean([r["astar_execution"]["success"] for r in results])) if n else None,
        "astar_baseline_kind": "executed",
        "astar_reachable_rate": float(np.mean([r["astar_execution"]["reachable"] for r in results])) if n else None,
        "n_requested_goals": n_episodes,
        "n_skipped_goals": n_episodes - n,  # legacy total: sampling-skipped + budget-unexecuted
        **counts,
        "measurable": bool(n),
        **not_measurable,
        "evaluation_status": evaluation_status(counts),
        "mean_final_dist": float(np.mean([r["final_dist"] for r in results])) if n else None,
        "mean_closest": float(np.mean([r["closest"] for r in results])) if n else None,
        "mean_start_dist": float(np.mean([r["start_dist"] for r in results])) if n else None,
        "mean_drift_m": float(np.mean([r["drift_m"] for r in results])) if n else None,
        "total_blocked_moves": int(sum(int(r["n_blocked_moves"]) for r in results)),
        "total_replans": int(sum(int(r["n_replans"]) for r in results)),
        "total_backoffs": int(sum(int(r["n_backoffs"]) for r in results)),
        "backoff_after": backoff_after,
        "backoff_steps": backoff_steps,
        "total_est_blocked": int(sum(int(r["n_est_blocked"]) for r in results)),
        "mean_drift_deg": float(np.mean([r["drift_deg"] for r in results])) if n else None,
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
