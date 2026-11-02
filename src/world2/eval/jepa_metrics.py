"""Predictor horizon errors vs copy-last, and critic AUROC on corrupted rollouts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from world2.jepa.critic import auroc, corrupt_latents, energy
from world2.jepa.data import LatentWindowDataset
from world2.jepa.predictor import ActionConditionedPredictor
from world2.jepa.train import horizon_curve


def predictor_metrics(
    model: ActionConditionedPredictor, latent_dir: Path, context: int, horizon: int, device: str = "cpu"
) -> dict[str, Any]:
    ds = LatentWindowDataset(latent_dir, context, horizon)
    loader = DataLoader(ds, batch_size=32)
    curve = horizon_curve(model, loader, context, horizon, device)
    return {"n_windows": len(ds), **curve}


def critic_metrics(
    model: ActionConditionedPredictor,
    latent_dir: Path,
    modes: tuple[str, ...] = ("shuffle", "reverse", "wrong_actions"),
    seed: int = 0,
    context: int = 2,
    max_clips: int = 200,
) -> dict[str, Any]:
    ds = LatentWindowDataset(latent_dir, context, 4)
    rng = np.random.default_rng(seed)
    pos: list[float] = []
    negs: dict[str, list[float]] = {m: [] for m in modes}
    for z, a in ds.clips[:max_clips]:
        zt = ds.normalize(torch.from_numpy(z.astype(np.float32)))
        at = torch.from_numpy(a.astype(np.float32))
        pos.append(energy(model, zt, at, context))
        for m in modes:
            zc, ac = corrupt_latents(zt.numpy(), at.numpy(), m, rng)
            negs[m].append(
                energy(
                    model,
                    torch.from_numpy(np.ascontiguousarray(zc)),
                    torch.from_numpy(np.ascontiguousarray(ac)),
                    context,
                )
            )
    out: dict[str, Any] = {"n_clips": len(pos), "energy_real": float(np.mean(pos)) if pos else float("nan")}
    for m in modes:
        out[f"energy_{m}"] = float(np.mean(negs[m])) if negs[m] else float("nan")
        out[f"auroc_{m}"] = auroc(np.array(pos), np.array(negs[m]))
    out["auroc_mean"] = float(np.nanmean([out[f"auroc_{m}"] for m in modes]))
    return out
