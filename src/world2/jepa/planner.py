"""Cross-entropy-method planning in latent space (V-JEPA 2-AC style) with an optional metric goal
term from the predictor's pose head and an optional collision penalty on the predicted poses."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import torch

from world2.jepa.predictor import ActionConditionedPredictor


@dataclass
class CemConfig:
    horizon: int = 4
    n_samples: int = 64
    n_elite: int = 8
    n_iter: int = 4
    init_std: float = 0.6
    action_low: float | list[float] = -1.0  # scalar or one bound per action dimension
    action_high: float | list[float] = 1.0
    action_cost: float = 0.01
    latent_weight: float = 1.0  # weight of the latent distance to the goal latent
    pose_weight: float = 0.0  # cost per metre between the predicted pose at the horizon and the goal pose
    heading_weight: float = 0.0  # cost of (1 - cos Δyaw) between the predicted heading and the goal heading
    collision_weight: float = 0.0  # cost × fraction of predicted poses inside occupied cells (needs ``collision``)
    # blocked-step head (ADR-013): cost × the mean predicted probability along a sample that its
    # actions are blocked (complements the grid collision term with what the predictor itself sees)
    blocked_weight: float = 0.0
    # dead reckoning treats a step whose predicted blocked probability exceeds this as "no
    # translation, rotation only" (eval.planning_eval); the head's pose itself is not changed
    blocked_threshold: float = 0.5
    # frame of the returned / scored poses: "context0" = the first context step (the head's native
    # output); "current" = the last context step, i.e. the head's horizon poses minus its own estimate
    # of the context motion (after blocked steps the head imagines motion that never happened — the
    # imagined context motion then puts every predicted pose past the obstacle; ADR-010)
    pose_anchor: str = "context0"
    seed: int = 0


@dataclass
class Plan:
    actions: torch.Tensor  # (H, A) best action sequence
    cost: float
    pose: torch.Tensor | None = None  # (H, 4) predicted relative poses along the best sequence (pose head)
    parts: dict[str, float] = field(default_factory=dict)  # cost terms of the best sequence
    blocked: torch.Tensor | None = None  # (H,) predicted probability that each action is blocked (blocked head)


def latent_distance(pred: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
    """pred (S, H, N, D), goal (N, D) → (S,) mean L2 over tokens of the last predicted step
    plus a small weight on the whole trajectory (so the planner approaches, then stays)."""
    last = (pred[:, -1] - goal[None]).pow(2).mean(dim=(1, 2))
    path = (pred - goal[None, None]).pow(2).mean(dim=(1, 2, 3))
    return last + 0.25 * path


def pose_distance(pose: torch.Tensor, goal_pose: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """pose (S, H, 4) predicted relative poses (dx, dy, sin, cos); goal_pose (3,) = (dx, dy, yaw) of the
    goal in the same reference frame. Returns the metric term (S,) — distance at the horizon plus a
    quarter of the mean distance along the path, in metres — and the heading term (S,) = 1 − cos of the
    heading error at the horizon."""
    d = (pose[..., :2] - goal_pose[None, None, :2]).norm(dim=-1)  # (S, H)
    metric = d[:, -1] + 0.25 * d.mean(dim=1)
    yaw = torch.atan2(pose[:, -1, 2], pose[:, -1, 3])
    heading = 1.0 - torch.cos(yaw - goal_pose[2])
    return metric, heading


def rebase_pose(pose: torch.Tensor, anchor: torch.Tensor) -> torch.Tensor:
    """Relative poses ``pose`` (..., 4) = (dx, dy, sin, cos) and ``anchor`` (4,), both in the same
    reference frame → the poses expressed in the anchor's frame (so that
    ``rebase_pose(relative_pose(seq)[k], relative_pose(seq)[j]) == relative_pose(seq, ref=seq[j])[k]``)."""
    yaw_a = torch.atan2(anchor[2], anchor[3])
    c, s = torch.cos(yaw_a), torch.sin(yaw_a)
    dx, dy = pose[..., 0] - anchor[0], pose[..., 1] - anchor[1]
    yaw = torch.atan2(pose[..., 2], pose[..., 3]) - yaw_a
    return torch.stack([c * dx + s * dy, -s * dx + c * dy, torch.sin(yaw), torch.cos(yaw)], dim=-1)


def context_pose(model: ActionConditionedPredictor, z_ctx: torch.Tensor, past_actions: torch.Tensor) -> torch.Tensor:
    """The pose head's estimate (4,) of the last context step relative to the first, from the context
    latents ``z_ctx`` (C, N, D) and the C−1 actions between them (identity for a single step)."""
    c = z_ctx.shape[0]
    if model.pose_head is None or c < 2:
        return torch.tensor([0.0, 0.0, 0.0, 1.0])
    a_dim = model.cfg.action_dim
    acts = torch.cat([past_actions.float(), torch.zeros(1, a_dim)], 0)[None].to(z_ctx.device)
    with torch.no_grad():
        _, pose = model.forward_with_pose(z_ctx[None], acts)
    assert pose is not None
    return pose[0, c - 2].float().cpu()  # output s = c-2 is the pose of step c-1


def cem_plan(
    model: ActionConditionedPredictor,
    z_ctx: torch.Tensor,
    z_goal: torch.Tensor,
    cfg: CemConfig,
    prev_actions: torch.Tensor | None = None,
    past_actions: torch.Tensor | None = None,
    goal_pose: torch.Tensor | None = None,
    collision: Callable[[torch.Tensor], torch.Tensor] | None = None,
    project_first: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> Plan:
    """z_ctx (C,N,D) normalised latents of the context frames; z_goal (N,D). ``prev_actions``
    (≤ H, A) warm-start the sampling mean; ``past_actions`` (C-1, A) are the actions that produced
    the context transitions (zeros when unknown). ``goal_pose`` (3,) = (dx, dy, yaw) of the goal
    relative to the first context step's pose (its frame) enables the metric terms
    (``cfg.pose_weight``, ``cfg.heading_weight``) when the model has a pose head. ``collision`` maps
    the predicted relative poses (S, H, 4) to a per-sample penalty in [0, 1] (the fraction of the
    predicted path inside occupied cells of the world's occupancy grid, see
    ``eval.planning_eval.grid_collision``), weighted by ``cfg.collision_weight``: the pose head keeps
    predicting progress through an obstacle, so the explicit world has to say no. With
    ``cfg.pose_anchor == "current"`` the goal pose, the collision term and the returned poses are all
    in the frame of the *last* context step (``rebase_pose`` by ``context_pose``). With a blocked
    head and ``cfg.blocked_weight`` > 0 the cost adds ``blocked_weight ×`` the mean predicted blocked
    probability of the sample's actions (ADR-013). Returns the best action sequence, its cost, its
    predicted poses, blocked probabilities and the cost terms. ``project_first`` constrains the
    first action of each sample before rollout, scoring, elite selection and the CEM update."""
    a_dim = model.cfg.action_dim
    g = torch.Generator(device="cpu").manual_seed(cfg.seed)
    low = torch.as_tensor(cfg.action_low, dtype=torch.float32).expand(a_dim).clone()
    high = torch.as_tensor(cfg.action_high, dtype=torch.float32).expand(a_dim).clone()
    mean = torch.zeros(cfg.horizon, a_dim)
    std = torch.full((cfg.horizon, a_dim), cfg.init_std)
    if prev_actions is not None:
        mean[: prev_actions.shape[0]] = prev_actions.cpu()
    device = z_ctx.device
    use_pose = goal_pose is not None and model.pose_head is not None and (cfg.pose_weight > 0 or cfg.heading_weight > 0)
    use_coll = collision is not None and model.pose_head is not None and cfg.collision_weight > 0
    if cfg.pose_anchor not in ("context0", "current"):
        raise ValueError(f"pose_anchor must be 'context0' or 'current', got {cfg.pose_anchor!r}")
    best = Plan(mean.clone(), float("inf"))
    c = z_ctx.shape[0]
    past_one = torch.zeros(c - 1, a_dim)
    if past_actions is not None and c > 1:
        pa = past_actions.detach().cpu().float()[-(c - 1) :]
        past_one[c - 1 - pa.shape[0] :] = pa
    anchor = None
    if cfg.pose_anchor == "current" and model.pose_head is not None:
        anchor = context_pose(model, z_ctx, past_one)
    for _ in range(cfg.n_iter):
        samples = torch.minimum(
            torch.maximum(mean[None] + std[None] * torch.randn(cfg.n_samples, cfg.horizon, a_dim, generator=g), low),
            high,
        )
        if project_first is not None:
            first = project_first(samples[:, 0])
            if first.shape != samples[:, 0].shape or not ((first >= low) & (first <= high)).all():
                raise ValueError("projected commands must match the sample shape and action bounds")
            samples[:, 0] = first
        ctx = z_ctx[None].expand(cfg.n_samples, -1, -1, -1).to(device)
        past = past_one[None].expand(cfg.n_samples, -1, -1)
        acts = torch.cat([past, samples], 1).to(device)
        pred, pose, blk_logit = model.rollout_heads(ctx, acts)
        if pose is not None and anchor is not None:
            pose = rebase_pose(pose.float(), anchor.to(pose.device))
        blk = torch.sigmoid(blk_logit.float()).cpu() if blk_logit is not None else None  # (S, H)
        lat = cfg.latent_weight * latent_distance(pred, z_goal.to(device)).cpu()
        act = cfg.action_cost * samples.pow(2).mean(dim=(1, 2))
        cost = lat + act
        blocked_cost = torch.zeros_like(cost)
        if blk is not None and cfg.blocked_weight > 0:
            blocked_cost = cfg.blocked_weight * blk.mean(dim=1)
            cost = cost + blocked_cost
        metric = torch.zeros_like(cost)
        heading = torch.zeros_like(cost)
        if use_pose:
            assert pose is not None and goal_pose is not None
            m, h = pose_distance(pose.float(), goal_pose.to(pose.device).float())
            metric, heading = cfg.pose_weight * m.cpu(), cfg.heading_weight * h.cpu()
            cost = cost + metric + heading
        coll = torch.zeros_like(cost)
        if use_coll:
            assert pose is not None and collision is not None
            coll = cfg.collision_weight * collision(pose.float().cpu()).float()
            cost = cost + coll
        elite_idx = torch.argsort(cost)[: cfg.n_elite]
        elite = samples[elite_idx]
        mean = elite.mean(0)
        std = elite.std(0).clamp_min(0.05)
        i0 = int(elite_idx[0])
        if float(cost[i0]) < best.cost:
            best = Plan(
                samples[i0].clone(),
                float(cost[i0]),
                pose[i0].cpu() if pose is not None else None,
                {
                    "latent": float(lat[i0]),
                    "action": float(act[i0]),
                    "metric": float(metric[i0]),
                    "heading": float(heading[i0]),
                    "collision": float(coll[i0]),
                    "blocked": float(blocked_cost[i0]),
                },
                blk[i0].clone() if blk is not None else None,
            )
    return best


def evaluate_sequence(
    model: ActionConditionedPredictor,
    z_ctx: torch.Tensor,
    actions: torch.Tensor,
    cfg: CemConfig,
    past_actions: torch.Tensor | None = None,
) -> Plan:
    """The predictor's poses and blocked probabilities for one given action sequence ``actions``
    (H, A), in the frame ``cfg.pose_anchor`` selects — what ``cem_plan`` computes per sample, for a
    sequence the caller imposes (the eval's back-off manoeuvre). The cost is not evaluated (NaN)."""
    a_dim = model.cfg.action_dim
    c = z_ctx.shape[0]
    past_one = torch.zeros(c - 1, a_dim)
    if past_actions is not None and c > 1:
        pa = past_actions.detach().cpu().float()[-(c - 1) :]
        past_one[c - 1 - pa.shape[0] :] = pa
    acts = torch.cat([past_one, actions.detach().cpu().float()], 0)[None].to(z_ctx.device)
    _pred, pose, blk_logit = model.rollout_heads(z_ctx[None], acts)
    if pose is not None and cfg.pose_anchor == "current" and model.pose_head is not None:
        pose = rebase_pose(pose.float(), context_pose(model, z_ctx, past_one).to(pose.device))
    return Plan(
        actions.detach().cpu().float().clone(),
        float("nan"),
        pose[0].float().cpu() if pose is not None else None,
        {},
        torch.sigmoid(blk_logit[0].float()).cpu() if blk_logit is not None else None,
    )


@torch.no_grad()
def probe_first_step(
    model: ActionConditionedPredictor,
    z_ctx: torch.Tensor,
    panel: np.ndarray,
    past_actions: np.ndarray | torch.Tensor | None,
) -> tuple[np.ndarray, torch.Tensor]:
    """The blocked head's probability for the first step of each of the K actions of ``panel`` (K, A)
    from the context ``z_ctx`` (C, N, D) and the C-1 context actions ``past_actions`` (zeros in front
    when shorter, all zeros for ``None``, as ``evaluate_sequence``), in one batched model call (S2 §6.1,
    plan ruling D3). The predictor is block-causal, so this equals ``evaluate_sequence(...).blocked[0]``
    for each action at any horizon. Returns the probabilities (K,) float64 and the predicted first
    latents (K, N, D). Draws from no rng."""
    if model.blocked_head is None:
        raise ValueError("the probe needs a blocked head; this checkpoint has none")
    a_dim = model.cfg.action_dim
    pan = torch.as_tensor(np.asarray(panel, np.float32))
    if pan.ndim != 2 or pan.shape[1] != a_dim:
        raise ValueError(f"panel must be (K, {a_dim}), got {tuple(pan.shape)}")
    k = pan.shape[0]
    c, n, d = z_ctx.shape
    past_one = torch.zeros(c - 1, a_dim)
    if past_actions is not None and c > 1:
        pa = (
            past_actions.detach().cpu().float()
            if isinstance(past_actions, torch.Tensor)
            else torch.as_tensor(np.asarray(past_actions, np.float32))
        )[-(c - 1) :]
        past_one[c - 1 - pa.shape[0] :] = pa
    acts = torch.cat([past_one[None].expand(k, c - 1, a_dim), pan[:, None]], 1).to(z_ctx.device)
    pred, _pose, blk_logit = model.rollout_heads(z_ctx[None].expand(k, c, n, d), acts)
    assert blk_logit is not None
    p = torch.sigmoid(blk_logit[:, 0].float()).cpu().numpy().astype(np.float64)
    return p, pred[:, 0]


@torch.no_grad()
def posterior_check(
    model: ActionConditionedPredictor,
    z_ctx: torch.Tensor,
    z_next_last: torch.Tensor,
    action: np.ndarray | torch.Tensor,
    past_actions: np.ndarray | torch.Tensor | None,
    margin: float,
) -> tuple[bool, float, float]:
    """Fix B (S2 §6.4 B, plan D8 step 2): did the executed ``action`` (2,) move the robot or did it stay?

    From the context ``z_ctx`` (C, N, D) and its C-1 context actions ``past_actions`` (zeros in front when
    shorter, all zeros for ``None``, as ``probe_first_step``) the predictor predicts the first next latent twice in
    one batched call: under the commanded ``action`` and under its rotation only ``(0, action[1])``. ``d_cmd`` and
    ``d_rot`` are the mean squares over (N, D) between those predictions and the observed next latent
    ``z_next_last`` (N, D), all in the predictor's normalised latent space. ``stayed`` is ``d_cmd - d_rot > margin``:
    the observation looks more like turning in place than like the commanded move. Returns
    ``(stayed, d_cmd, d_rot)``. Draws from no rng."""
    a_dim = model.cfg.action_dim
    a = (
        action.detach().cpu().float().reshape(-1)
        if isinstance(action, torch.Tensor)
        else torch.as_tensor(np.asarray(action, np.float32)).reshape(-1)
    )
    if a.shape[0] != a_dim:
        raise ValueError(f"action must be ({a_dim},), got {tuple(a.shape)}")
    rot = a.clone()
    rot[0] = 0.0
    pair = torch.stack([a, rot])  # (2, A): the command and its rotation only
    c, n, d = z_ctx.shape
    past_one = torch.zeros(c - 1, a_dim)
    if past_actions is not None and c > 1:
        pa = (
            past_actions.detach().cpu().float()
            if isinstance(past_actions, torch.Tensor)
            else torch.as_tensor(np.asarray(past_actions, np.float32))
        )[-(c - 1) :]
        past_one[c - 1 - pa.shape[0] :] = pa
    acts = torch.cat([past_one[None].expand(2, c - 1, a_dim), pair[:, None]], 1).to(z_ctx.device)
    pred, _pose, _blk = model.rollout_heads(z_ctx[None].expand(2, c, n, d), acts)
    dist = (pred[:, 0].float() - z_next_last.to(pred.device).float()[None]).pow(2).mean((1, 2))
    d_cmd, d_rot = float(dist[0]), float(dist[1])
    return bool(d_cmd - d_rot > float(margin)), d_cmd, d_rot


def to_numpy_actions(seq: torch.Tensor) -> np.ndarray:
    return seq.detach().cpu().numpy().astype(np.float32)
