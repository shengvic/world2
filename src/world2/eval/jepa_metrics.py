"""Predictor horizon errors vs copy-last, pose-head error on held-out windows, and critic AUROC on
corrupted rollouts."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from world2.jepa.critic import auroc, corrupt_latents, energy
from world2.jepa.data import LatentWindowDataset
from world2.jepa.predictor import ActionConditionedPredictor
from world2.jepa.train import blocked_curve, horizon_curve, pose_curve, split_dataset


def predictor_metrics(
    model: ActionConditionedPredictor, latent_dir: Path, context: int, horizon: int, device: str = "cpu"
) -> dict[str, Any]:
    ds = LatentWindowDataset(latent_dir, context, horizon)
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
) -> dict[str, Any]:
    """Pose-head error (metres / degrees at the horizon, rollout mode) on the held-out windows of the
    training split (same ``val_frac`` / ``seed`` / ``split`` as ``train_predictor``; ``split`` defaults
    to the pre-2026-11-08 window split for checkpoints whose ``train_cfg`` has none). ``gate_ok`` is whether the
    position error at the horizon is below ``gate_m`` (docs/03 M4: the metric planning objective is
    only meaningful when the head is accurate to a fraction of the goal radius)."""
    if model.pose_head is None:
        return {"available": False, "gate_ok": False, "reason": "predictor has no pose head"}
    ds = LatentWindowDataset(latent_dir, context, horizon, rollout_dir=rollout_dir)
    if not ds.has_pose:
        return {"available": False, "gate_ok": False, "reason": "no robot poses next to the latents"}
    _train, val = split_dataset(ds, val_frac, seed, split)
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
) -> dict[str, Any]:
    """Every held-out metric of the predictor — horizon curve vs copy-last, pose head, blocked head —
    under one split protocol (``split`` = ``window`` | ``rollout``, ADR-014), so a plan-eval kernel can
    report the training-time protocol and the by-rollout one side by side. ``seen_in_training`` says
    whether the predictor's own training split (``trained_split``) let it train on windows of the
    rollouts this split holds out: a by-rollout number for a predictor trained with a by-window split
    holds out no rollout the predictor never saw, so only a retrain under ``split: rollout`` gives a
    clean one (``trained_split`` None = the pre-ADR-014 checkpoints, by window)."""
    ds = LatentWindowDataset(latent_dir, context, horizon, rollout_dir=rollout_dir)
    _train, val = split_dataset(ds, val_frac, seed, split)
    loader = DataLoader(val, batch_size=32)
    val_clips = sorted({ds.index[i][0] for i in val.indices})
    trained = trained_split or "window"
    out: dict[str, Any] = {
        "split": split,
        "n_val_windows": len(val),
        "n_val_rollouts": len(val_clips),
        "n_windows": len(ds),
        "n_rollouts": len(ds.clips),
        "seen_in_training": trained == "window" or trained != split,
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
    out["val_rollouts"] = [ds.names[c] for c in val_clips]
    out["blocked_transition"] = (
        blocked_transition_metrics(model, loader, context, device)
        if model.blocked_head is not None and ds.has_blocked
        else {"available": False}
    )
    return out


@torch.no_grad()
def blocked_transition_metrics(
    model: ActionConditionedPredictor,
    loader: DataLoader[Any],
    context: int,
    device: str = "cpu",
    threshold: float = 0.5,
    stop_eps: float = 0.1,
) -> dict[str, Any]:
    """The blocked head at the planner's first horizon step, grouped by what the context window
    held (ADR-013 diagnosis, Part H). Rollout mode from ``context`` true steps; the scored step is
    the action of the last context step (label ``b[:, context-1]``). Groups: ``ctx_blocked`` — one
    of the ``context-1`` actions between the context frames was itself blocked (the robot already
    stood still in the window, so the frames repeat); ``ctx_free`` — none was: the approach-then-block
    *transition* the planner meets; ``ctx_stop`` — a commanded stop (|v|, |ω| < ``stop_eps``) in the
    context. A head that scores high on ``all`` but at chance on ``ctx_free`` only recognises a robot
    that is already standing still."""
    from world2.jepa.train import binary_scores

    if model.blocked_head is None:
        return {"available": False}
    model.eval()
    probs, labels, ctx_blocked, ctx_stop = [], [], [], []
    for z, a, _p, b in loader:
        z, a = z.to(device), a.to(device)
        _pred, _pose, logit = model.rollout_heads(z[:, :context], a[:, :context])  # H = 1
        assert logit is not None
        probs.append(torch.sigmoid(logit[:, 0]).cpu().numpy())
        labels.append(b[:, context - 1].numpy())
        if context > 1:
            ctx_blocked.append((b[:, : context - 1] > 0.5).any(dim=1).numpy())
            ctx_stop.append((a[:, : context - 1].abs() < stop_eps).all(dim=2).any(dim=1).cpu().numpy())
        else:
            ctx_blocked.append(np.zeros(z.shape[0], bool))
            ctx_stop.append(np.zeros(z.shape[0], bool))
    model.train()
    if not probs:
        return {"available": False}
    p = np.concatenate(probs).astype(np.float64)
    y = np.concatenate(labels).astype(np.float64) > 0.5
    cb = np.concatenate(ctx_blocked).astype(bool)
    cs = np.concatenate(ctx_stop).astype(bool)

    def group(mask: np.ndarray) -> dict[str, Any]:
        if not mask.any():
            return {"n": 0}
        s = binary_scores(p[mask], y[mask], threshold)
        pos = y & mask
        return {
            "n": int(mask.sum()),
            "n_blocked": int(pos.sum()),
            "auroc": s["auroc"],
            "recall": s["recall"],
            "precision": s["precision"],
            "p_blocked_mean": float(p[pos].mean()) if pos.any() else None,
            "p_free_mean": float(p[~y & mask].mean()) if (~y & mask).any() else None,
        }

    return {
        "available": True,
        "threshold": threshold,
        "all": group(np.ones_like(y)),
        "ctx_free": group(~cb),
        "ctx_blocked": group(cb),
        "ctx_stop": group(cs),
        "ctx_free_no_stop": group(~cb & ~cs),
        "share_blocked_with_ctx_blocked": float((y & cb).sum() / max(1, y.sum())),
    }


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
) -> dict[str, Any]:
    """Blocked-step head (ADR-013) on the held-out windows of the training split: AUROC, precision
    and recall at 0.5 in rollout mode (plus teacher-forced). ``gate_ok`` is AUROC ≥ ``gate_auroc``
    (docs/03 M4): below it the planner's dead reckoning should not trust the head."""
    if model.blocked_head is None:
        return {"available": False, "gate_ok": False, "reason": "predictor has no blocked head"}
    ds = LatentWindowDataset(latent_dir, context, horizon, rollout_dir=rollout_dir)
    if not ds.has_blocked:
        return {"available": False, "gate_ok": False, "reason": "no blocked labels next to the latents"}
    _train, val = split_dataset(ds, val_frac, seed, split)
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
    clip_names: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Critic AUROC: the predictor's energy on real clips vs corrupted ones. ``window`` scores the
    first ``window`` latent steps of each clip (the predictor's training window, context + horizon)
    instead of the whole 29-step clip the predictor never saw at training (its ``step_pos`` beyond
    the window is untrained; the wrong-action AUROC fell to 0.65 on v8 with whole clips).
    ``clip_names`` restricts the clips (the predictor's held-out rollouts, so the critic is scored on
    trajectories it never trained on; the default is the first ``max_clips`` clips)."""
    ds = LatentWindowDataset(latent_dir, context, 4)
    rng = np.random.default_rng(seed)
    pos: list[float] = []
    negs: dict[str, list[float]] = {m: [] for m in modes}
    clips = ds.clips
    if clip_names is not None:
        wanted = set(clip_names)
        clips = [c for c, name in zip(ds.clips, ds.names, strict=True) if name in wanted]
    for z, a, _p, _b in clips[:max_clips]:
        if window is not None:
            if z.shape[0] < window:
                continue
            z, a = z[:window], a[:window]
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
    out: dict[str, Any] = {
        "n_clips": len(pos),
        "clips": "held_out" if clip_names is not None else f"first_{max_clips}",
        "energy_real": float(np.mean(pos)) if pos else float("nan"),
    }
    for m in modes:
        out[f"energy_{m}"] = float(np.mean(negs[m])) if negs[m] else float("nan")
        out[f"auroc_{m}"] = auroc(np.array(pos), np.array(negs[m]))
    out["auroc_mean"] = float(np.nanmean([out[f"auroc_{m}"] for m in modes]))
    return out
