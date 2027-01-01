"""Predictor horizon errors vs copy-last, pose-head error on held-out windows, and critic AUROC on
corrupted rollouts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from world2.jepa.critic import auroc, corrupt_latents, energy
from world2.jepa.data import LatentWindowDataset
from world2.jepa.predictor import ActionConditionedPredictor
from world2.jepa.splits import data_signature
from world2.jepa.train import blocked_curve, horizon_curve, pose_curve, split_dataset


def predictor_metrics(
    model: ActionConditionedPredictor,
    latent_dir: Path,
    context: int,
    horizon: int,
    device: str = "cpu",
    norm: dict[str, Any] | None = None,
) -> dict[str, Any]:
    ds = LatentWindowDataset(latent_dir, context, horizon)
    if norm is not None:
        ds.set_normalization(norm)
    loader = DataLoader(ds, batch_size=32)
    curve = horizon_curve(model, loader, context, horizon, device)
    return {"n_windows": len(ds), **curve}


def pose_metrics(
    model: ActionConditionedPredictor,
    latent_dir: Path,
    context: int,
    horizon: int,
    device: str = "cpu",
    rollout_dir: Path | None = None,
    val_frac: float = 0.1,
    seed: int = 0,
    gate_m: float = 0.3,
    split: str = "window",
    norm: dict[str, Any] | None = None,
    val_pool: int | None = None,
) -> dict[str, Any]:
    """Pose-head error (metres / degrees at the horizon, rollout mode) on the held-out windows of the
    training split (same ``val_frac`` / ``seed`` / ``split`` / ``val_pool`` as ``train_predictor``; ``split`` defaults
    to the pre-2026-11-08 window split for checkpoints whose ``train_cfg`` has none). ``gate_ok`` is whether the
    position error at the horizon is below ``gate_m`` (docs/03 M4: the metric planning objective is
    only meaningful when the head is accurate to a fraction of the goal radius)."""
    if model.pose_head is None:
        return {"available": False, "gate_ok": False, "reason": "predictor has no pose head"}
    ds = LatentWindowDataset(latent_dir, context, horizon, rollout_dir=rollout_dir)
    if norm is not None:
        ds.set_normalization(norm)
    if not ds.has_pose:
        return {"available": False, "gate_ok": False, "reason": "no robot poses next to the latents"}
    _train, val = split_dataset(ds, val_frac, seed, split, val_pool)
    curve = pose_curve(model, DataLoader(val, batch_size=32), context, horizon, device)
    err = float(curve["pos_m_at_horizon"])
    return {
        **curve,
        "n_val_windows": len(val),
        "horizon": horizon,
        "gate_m": gate_m,
        "gate_ok": bool(np.isfinite(err) and err < gate_m),
    }


def heldout_metrics(
    model: ActionConditionedPredictor,
    latent_dir: Path,
    context: int,
    horizon: int,
    device: str = "cpu",
    rollout_dir: Path | None = None,
    val_frac: float = 0.1,
    seed: int = 0,
    split: str = "rollout",
    trained_split: str | None = None,
    norm: dict[str, Any] | None = None,
    provenance: dict[str, Any] | None = None,
    val_pool: int | None = None,
) -> dict[str, Any]:
    """Every held-out metric of the predictor — horizon curve vs copy-last, pose head, blocked head —
    under one split protocol (``split`` = ``window`` | ``rollout``, ADR-014), so a plan-eval kernel can
    report the training-time protocol and the by-rollout one side by side. ``seen_in_training`` says
    whether the predictor's own training split (``trained_split``) let it train on windows of the
    rollouts this split holds out: a by-rollout number for a predictor trained with a by-window split
    holds out no rollout the predictor never saw, so only a retrain under ``split: rollout`` gives a
    clean one (``trained_split`` None = the pre-ADR-014 checkpoints, by window)."""
    ds = LatentWindowDataset(latent_dir, context, horizon, rollout_dir=rollout_dir)
    if norm is not None:
        ds.set_normalization(norm)
    _train, val = split_dataset(ds, val_frac, seed, split, val_pool)
    loader = DataLoader(val, batch_size=32)
    val_clips = sorted({ds.index[i][0] for i in val.indices})
    trained = trained_split or "window"
    verified = provenance is not None and provenance.get("data_sha256") == data_signature(ds.clips, ds.names)
    seen: bool | None = True if trained == "window" or trained != split else None
    if verified:
        assert provenance is not None
        seen = bool({ds.names[i] for i in val_clips} & set(provenance["train_rollouts"]))
    independent = bool(
        verified
        and seen is False
        and provenance
        and provenance.get("normalization") == "training_frames"
        and norm
        and norm.get("scope") == "training_frames"
    )
    out: dict[str, Any] = {
        "split": split,
        "n_val_windows": len(val),
        "n_val_rollouts": len(val_clips),
        "n_windows": len(ds),
        "n_rollouts": len(ds.clips),
        "seen_in_training": seen,
        "provenance_verified": verified,
        "independence_verified": independent,
        "horizon": horizon_curve(model, loader, context, horizon, device),
    }
    out["improvement_at_h4"] = out["horizon"]["improvement_at_h"][min(4, horizon) - 1]
    out["pose"] = (
        pose_curve(model, loader, context, horizon, device)
        if model.pose_head is not None and ds.has_pose
        else {"available": False}
    )
    out["blocked"] = (
        blocked_curve(model, loader, context, horizon, device)
        if model.blocked_head is not None and ds.has_blocked
        else {"available": False}
    )
    return out


def blocked_metrics(
    model: ActionConditionedPredictor,
    latent_dir: Path,
    context: int,
    horizon: int,
    device: str = "cpu",
    rollout_dir: Path | None = None,
    val_frac: float = 0.1,
    seed: int = 0,
    gate_auroc: float = 0.8,
    split: str = "window",
    norm: dict[str, Any] | None = None,
    val_pool: int | None = None,
) -> dict[str, Any]:
    """Blocked-step head (ADR-013) on the held-out windows of the training split: AUROC, precision
    and recall at 0.5 in rollout mode (plus teacher-forced). ``gate_ok`` is AUROC ≥ ``gate_auroc``
    (docs/03 M4): below it the planner's dead reckoning should not trust the head."""
    if model.blocked_head is None:
        return {"available": False, "gate_ok": False, "reason": "predictor has no blocked head"}
    ds = LatentWindowDataset(latent_dir, context, horizon, rollout_dir=rollout_dir)
    if norm is not None:
        ds.set_normalization(norm)
    if not ds.has_blocked:
        return {"available": False, "gate_ok": False, "reason": "no blocked labels next to the latents"}
    _train, val = split_dataset(ds, val_frac, seed, split, val_pool)
    curve = blocked_curve(model, DataLoader(val, batch_size=32), context, horizon, device)
    if not curve.get("available"):
        return {**curve, "gate_ok": False, "reason": "no held-out windows"}
    au = float(curve["auroc"])
    return {
        **curve,
        "n_val_windows": len(val),
        "horizon": horizon,
        "gate_auroc": gate_auroc,
        "gate_ok": bool(np.isfinite(au) and au >= gate_auroc),
    }


def critic_metrics(
    model: ActionConditionedPredictor,
    latent_dir: Path,
    modes: tuple[str, ...] = ("shuffle", "reverse", "wrong_actions"),
    seed: int = 0,
    context: int = 2,
    max_clips: int = 200,
    window: int | None = None,
    norm: dict[str, Any] | None = None,
    provenance: dict[str, Any] | None = None,
    rollout_dir: Path | None = None,
) -> dict[str, Any]:
    """Critic AUROC: the predictor's energy on real clips vs corrupted ones. ``window`` scores the
    first ``window`` latent steps of each clip (the predictor's training window, context + horizon)
    instead of the whole 29-step clip the predictor never saw at training (its ``step_pos`` beyond
    the window is untrained; the wrong-action AUROC fell to 0.65 on v8 with whole clips)."""
    # Reconstruct exactly the training dataset before checking its content fingerprint.
    # Critic context/window can differ, but must not change which files enter this check.
    ds = LatentWindowDataset(
        latent_dir,
        int(provenance["context"]) if provenance else context,
        int(provenance["horizon"]) if provenance else 4,
        rollout_dir=rollout_dir,
    )
    if norm is not None:
        ds.set_normalization(norm)
    selected = list(range(len(ds.clips)))
    if provenance is not None:
        if provenance.get("split") != "rollout":
            raise ValueError("independent critic requires rollout-split training")
        if provenance.get("data_sha256") != data_signature(ds.clips, ds.names):
            raise ValueError("critic feature/label fingerprint differs from training")
        if not norm or norm.get("scope") != "training_frames" or provenance.get("normalization") != "training_frames":
            raise ValueError("independent critic requires checkpoint training-frame normalization")
        heldout = set(provenance["val_rollouts"])
        if not heldout or heldout & set(provenance["train_rollouts"]) or not heldout.issubset(ds.names):
            raise ValueError("critic holdout is empty, missing, or overlaps training")
        selected = [i for i, name in enumerate(ds.names) if name in heldout]
    rng = np.random.default_rng(seed)
    pos: list[float] = []
    scored: list[str] = []
    negs: dict[str, list[float]] = {m: [] for m in modes}
    for i in selected[:max_clips]:
        z, a, _p, _b = ds.clips[i]
        if window is not None:
            if z.shape[0] < window:
                continue
            z, a = z[:window], a[:window]
        zt = ds.normalize(torch.from_numpy(z.astype(np.float32)))
        at = torch.from_numpy(a.astype(np.float32))
        pos.append(energy(model, zt, at, context))
        scored.append(ds.names[i])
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
    out: dict[str, Any] = {
        "n_clips": len(pos),
        "rollouts": scored,
        "sampling": "checkpoint_holdout" if provenance else "first_clips",
        "independence_verified": bool(provenance and scored),
        "energy_real": float(np.mean(pos)) if pos else float("nan"),
    }
    for m in modes:
        out[f"energy_{m}"] = float(np.mean(negs[m])) if negs[m] else float("nan")
        out[f"auroc_{m}"] = auroc(np.array(pos), np.array(negs[m]))
    out["auroc_mean"] = float(np.nanmean([out[f"auroc_{m}"] for m in modes])) if pos else float("nan")
    return out
