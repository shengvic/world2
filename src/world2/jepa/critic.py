"""Prediction energy as a plausibility critic: videos whose latents the predictor cannot anticipate
under their recorded actions are implausible (wrong physics, hallucinated motion)."""

from __future__ import annotations

from typing import Any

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


def bootstrap_auroc(
    pos: list[float], neg: list[float], n: int = 1000, seed: int = 0, *, paired: bool = False
) -> dict[str, Any]:
    """``auroc(pos, neg)`` with a 95 % bootstrap interval (percentiles 2.5 and 97.5 of ``n`` resamples).

    ``paired=True`` (the edit critic's possible/impossible pairs: ``pos[i]`` and ``neg[i]`` are one pair) resamples
    both lists jointly by pair index and needs lists of equal length (``ValueError`` otherwise). Unpaired lists are
    each resampled on their own, whatever their lengths; pairing is never inferred from equal length. Every value
    is ``None`` when either list is empty."""
    p = np.asarray(pos, dtype=np.float64)
    q = np.asarray(neg, dtype=np.float64)
    if paired and p.size != q.size:
        raise ValueError(f"bootstrap_auroc: paired lists differ in length ({p.size} pos, {q.size} neg)")
    out: dict[str, Any] = {"auroc": None, "lo": None, "hi": None, "n_pos": int(p.size), "n_neg": int(q.size)}
    if p.size == 0 or q.size == 0:
        return out
    rng = np.random.default_rng(seed)
    stats = np.empty(n, dtype=np.float64)
    for i in range(n):
        if paired:
            k = rng.integers(0, p.size, size=p.size)
            stats[i] = auroc(p[k], q[k])
        else:
            stats[i] = auroc(p[rng.integers(0, p.size, size=p.size)], q[rng.integers(0, q.size, size=q.size)])
    out["auroc"] = auroc(p, q)
    out["lo"] = float(np.percentile(stats, 2.5))
    out["hi"] = float(np.percentile(stats, 97.5))
    return out
