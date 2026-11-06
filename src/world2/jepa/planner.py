"""Cross-entropy-method planning in latent space (V-JEPA 2-AC style)."""

from __future__ import annotations

from dataclasses import dataclass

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
    seed: int = 0


def latent_distance(pred: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
    """pred (S, H, N, D), goal (N, D) → (S,) mean L2 over tokens of the last predicted step
    plus a small weight on the whole trajectory (so the planner approaches, then stays)."""
    last = (pred[:, -1] - goal[None]).pow(2).mean(dim=(1, 2))
    path = (pred - goal[None, None]).pow(2).mean(dim=(1, 2, 3))
    return last + 0.25 * path


def cem_plan(
    model: ActionConditionedPredictor,
    z_ctx: torch.Tensor,
    z_goal: torch.Tensor,
    cfg: CemConfig,
    prev_actions: torch.Tensor | None = None,
    past_actions: torch.Tensor | None = None,
) -> tuple[torch.Tensor, float]:
    """z_ctx (C,N,D) normalised latents of the context frames; z_goal (N,D). ``prev_actions``
    (≤ H, A) warm-start the sampling mean; ``past_actions`` (C-1, A) are the actions that produced
    the context transitions (zeros when unknown). Returns the best action sequence (H, A) and its
    cost."""
    a_dim = model.cfg.action_dim
    g = torch.Generator(device="cpu").manual_seed(cfg.seed)
    low = torch.as_tensor(cfg.action_low, dtype=torch.float32).expand(a_dim).clone()
    high = torch.as_tensor(cfg.action_high, dtype=torch.float32).expand(a_dim).clone()
    mean = torch.zeros(cfg.horizon, a_dim)
    std = torch.full((cfg.horizon, a_dim), cfg.init_std)
    if prev_actions is not None:
        mean[: prev_actions.shape[0]] = prev_actions.cpu()
    device = z_ctx.device
    best_seq = mean.clone()
    best_cost = float("inf")
    c = z_ctx.shape[0]
    past_one = torch.zeros(c - 1, a_dim)
    if past_actions is not None and c > 1:
        pa = past_actions.detach().cpu().float()[-(c - 1) :]
        past_one[c - 1 - pa.shape[0] :] = pa
    for _ in range(cfg.n_iter):
        samples = torch.minimum(
            torch.maximum(mean[None] + std[None] * torch.randn(cfg.n_samples, cfg.horizon, a_dim, generator=g), low),
            high,
        )
        ctx = z_ctx[None].expand(cfg.n_samples, -1, -1, -1).to(device)
        past = past_one[None].expand(cfg.n_samples, -1, -1)
        acts = torch.cat([past, samples], 1).to(device)
        pred = model.rollout(ctx, acts)
        cost = latent_distance(pred, z_goal.to(device)).cpu() + cfg.action_cost * samples.pow(2).mean(dim=(1, 2))
        elite_idx = torch.argsort(cost)[: cfg.n_elite]
        elite = samples[elite_idx]
        mean = elite.mean(0)
        std = elite.std(0).clamp_min(0.05)
        if float(cost[elite_idx[0]]) < best_cost:
            best_cost = float(cost[elite_idx[0]])
            best_seq = samples[elite_idx[0]].clone()
    return best_seq, best_cost


def to_numpy_actions(seq: torch.Tensor) -> np.ndarray:
    return seq.detach().cpu().numpy().astype(np.float32)
