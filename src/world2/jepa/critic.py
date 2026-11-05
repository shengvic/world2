"""Prediction energy as a plausibility critic: videos whose latents the predictor cannot anticipate
under their recorded actions are implausible (wrong physics, hallucinated motion)."""

from __future__ import annotations

import numpy as np
import torch

from world2.jepa.predictor import ActionConditionedPredictor


@torch.no_grad()
def energy(model: ActionConditionedPredictor, z: torch.Tensor, actions: torch.Tensor, context: int = 2) -> float:
    """z (S,N,D) normalised latents, actions (S,A). Mean one-step prediction error after ``context`` steps."""
    dev = next(model.parameters()).device
    z, actions = z.to(dev), actions.to(dev)
    pred = model(z[None, :-1], actions[None, :-1])[0]
    err = (pred[context - 1 :] - z[context:]).abs().mean()
    return float(err)


def corrupt_latents(
    z: np.ndarray, actions: np.ndarray, mode: str, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Negatives for the critic eval: shuffled time order, reversed time, or wrong actions."""
    if mode == "shuffle":
        perm = rng.permutation(z.shape[0])
        return z[perm], actions
    if mode == "reverse":
        return z[::-1].copy(), actions
    if mode == "wrong_actions":
        return z, rng.uniform(-1, 1, size=actions.shape).astype(np.float32)
    raise ValueError(mode)


def auroc(pos: np.ndarray, neg: np.ndarray) -> float:
    """Area under ROC for scores where *higher* means more anomalous (neg should score higher)."""
    pos = np.asarray(pos, dtype=np.float64)
    neg = np.asarray(neg, dtype=np.float64)
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    wins = (neg[:, None] > pos[None, :]).sum() + 0.5 * (neg[:, None] == pos[None, :]).sum()
    return float(wins / (pos.size * neg.size))
