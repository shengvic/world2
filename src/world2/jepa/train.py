"""Train the latent predictor: teacher-forced loss + multi-step rollout loss (+ the auxiliary pose
head's loss + the blocked-step head's BCE); horizon-error eval, pose-head validation error and the
blocked head's AUROC / precision / recall on held-out windows."""

from __future__ import annotations

import math
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from pydantic import BaseModel
from torch.utils.data import DataLoader, Subset

from world2.common.budget import TimeBudget
from world2.common.io import load_torch, save_json, save_torch
from world2.common.log import get_logger
from world2.jepa.critic import auroc
from world2.jepa.data import LatentWindowDataset
from world2.jepa.predictor import ActionConditionedPredictor, PredictorConfig, copy_last_baseline, pose_errors
from world2.jepa.splits import fit_normalization, split_indices, split_provenance, validate_resume

log = get_logger("world2.jepa")


class TrainConfig(BaseModel):
    steps: int = 2000
    batch_size: int = 32
    lr: float = 3e-4
    lr_schedule: Literal["constant", "cosine"] = "constant"  # cosine lowers the rate from lr to 0 over ``steps``
    weight_decay: float = 0.05
    context: int = 4
    horizon: int = 4
    rollout_weight: float = 0.5
    pose_weight: float = 1.0  # weight of the pose head's L1 loss (teacher-forced + rollout); 0 disables it
    blocked_weight: float = 1.0  # weight of the blocked head's BCE (teacher-forced + rollout, ADR-013); 0 disables it
    val_frac: float = 0.1
    split: str = (
        "rollout"  # held-out split by whole rollouts (rollout) or by overlapping windows (window, pre-2026-11-08)
    )
    val_pool: int | None = None  # draw the held-out rollouts from the first N clips; later ones are only trained on
    checkpoint_every: int = 500
    log_every: int = 100
    seed: int = 0
    device: str = "cpu"


def cosine_rate(cfg: TrainConfig, step: int) -> float:
    """The cosine schedule's rate for the update after ``step`` finished ones. It depends on nothing else, so a
    resumed run stays on its curve."""
    return cfg.lr * 0.5 * (1.0 + math.cos(math.pi * step / cfg.steps))


def validate_schedule(checkpoint: dict[str, Any], cfg: TrainConfig) -> None:
    """A cosine run is one curve over ``steps`` from ``lr``. Changing any of the three halfway would join two curves.
    A constant run may still be extended."""
    previous = checkpoint.get("train_cfg", {})
    before = previous.get("lr_schedule", "constant")  # checkpoints from before the setting were constant
    same_curve = all(previous.get(k) == getattr(cfg, k) for k in ("steps", "lr"))
    if before != cfg.lr_schedule or (before == "cosine" and not same_curve):
        raise ValueError("checkpoint learning-rate schedule differs; train in a fresh output directory")


def split_dataset(
    ds: LatentWindowDataset, val_frac: float, seed: int, split: str = "rollout", val_pool: int | None = None
) -> tuple[Subset[Any], Subset[Any]]:
    """Partition windows, requiring disjoint trajectories for a rollout split."""
    train, val = split_indices(ds.index, len(ds.clips), val_frac, seed, split, val_pool)
    return Subset(ds, train), Subset(ds, val)


def losses(
    model: ActionConditionedPredictor,
    z: torch.Tensor,
    a: torch.Tensor,
    context: int,
    rollout_weight: float,
    pose: torch.Tensor | None = None,
    pose_weight: float = 0.0,
    blocked: torch.Tensor | None = None,
    blocked_weight: float = 0.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """z (B,W,N,D) normalised latents, a (B,W,A), pose (B,W,4) relative poses (step 0 = reference),
    blocked (B,W) blocked labels of each step's action. The pose and blocked heads are trained on
    the true latents (teacher-forced, every step) and on the predictor's own rollout (the planner's
    use); the blocked head with BCE on the label (a fraction in [0, 1] per latent step)."""
    use_pose = pose is not None and pose_weight > 0 and model.pose_head is not None
    use_blocked = blocked is not None and blocked_weight > 0 and model.blocked_head is not None
    bce = torch.nn.functional.binary_cross_entropy_with_logits
    pred, pose_pred, blk_pred = model.forward_heads(z[:, :-1], a[:, :-1])
    tf = (pred - z[:, 1:]).abs().mean()
    ro = torch.zeros((), device=z.device)
    pose_tf = torch.zeros((), device=z.device)
    pose_ro = torch.zeros((), device=z.device)
    blk_tf = torch.zeros((), device=z.device)
    blk_ro = torch.zeros((), device=z.device)
    if use_pose:
        assert pose is not None and pose_pred is not None
        pose_tf = (pose_pred - pose[:, 1:]).abs().mean()
    if use_blocked:
        assert blocked is not None and blk_pred is not None
        blk_tf = bce(blk_pred, blocked[:, :-1])
    if rollout_weight > 0:
        zc = z[:, :context]
        steps = z.shape[1] - context
        cur = zc
        errs = []
        perrs = []
        berrs = []
        for k in range(steps):
            out, pk, bk = model.forward_heads(cur, a[:, : cur.shape[1]])
            nxt = out[:, -1:]
            errs.append((nxt - z[:, context + k : context + k + 1]).abs().mean())
            if use_pose:
                assert pose is not None and pk is not None
                perrs.append((pk[:, -1] - pose[:, context + k]).abs().mean())
            if use_blocked:
                assert blocked is not None and bk is not None
                berrs.append(bce(bk[:, -1], blocked[:, context + k - 1]))
            cur = torch.cat([cur, nxt], 1)
        ro = torch.stack(errs).mean()
        if perrs:
            pose_ro = torch.stack(perrs).mean()
        if berrs:
            blk_ro = torch.stack(berrs).mean()
    total = tf + rollout_weight * ro + pose_weight * (pose_tf + pose_ro) + blocked_weight * (blk_tf + blk_ro)
    return total, {
        "teacher_forced": float(tf.detach()),
        "rollout": float(ro.detach()),
        "pose_tf": float(pose_tf.detach()),
        "pose_rollout": float(pose_ro.detach()),
        "blocked_tf": float(blk_tf.detach()),
        "blocked_rollout": float(blk_ro.detach()),
    }


@contextmanager
def _evaluating(model: ActionConditionedPredictor) -> Iterator[None]:
    """Validation runs during training and before planning. Return the predictor in its caller's mode."""
    training = model.training
    model.eval()
    try:
        yield
    finally:
        model.train(training)


@torch.no_grad()
def horizon_curve(
    model: ActionConditionedPredictor, loader: DataLoader[Any], context: int, horizon: int, device: str
) -> dict[str, Any]:
    err = torch.zeros(horizon)
    base = torch.zeros(horizon)
    n = 0
    with _evaluating(model):
        for z, a, _p, _b in loader:
            z, a = z.to(device), a.to(device)
            pred = model.rollout(z[:, :context], a[:, : context + horizon - 1])
            target = z[:, context : context + horizon]
            err += (pred - target).abs().mean(dim=(0, 2, 3)).cpu()
            base += (copy_last_baseline(z[:, :context], horizon) - target).abs().mean(dim=(0, 2, 3)).cpu()
            n += 1
    err /= max(n, 1)
    base /= max(n, 1)
    return {
        "predictor": err.tolist(),
        "copy_last": base.tolist(),
        "improvement_at_h": [(1 - float(e / b)) if b > 0 else 0.0 for e, b in zip(err, base, strict=True)],
    }


@torch.no_grad()
def pose_curve(
    model: ActionConditionedPredictor, loader: DataLoader[Any], context: int, horizon: int, device: str
) -> dict[str, Any]:
    """Pose-head error in the planner's regime: the head's pose of every predicted step (rollout from
    ``context`` true steps) against the true pose, relative to the first context step. ``pos_m`` /
    ``yaw_deg`` are mean errors per horizon step; ``moved_m`` is how far the robot really moved
    (the error of predicting no motion), the trivial baseline."""
    if model.pose_head is None:
        return {"available": False}
    pos = torch.zeros(horizon)
    yaw = torch.zeros(horizon)
    moved = torch.zeros(horizon)
    n = 0
    with _evaluating(model):
        for z, a, p, _b in loader:
            z, a, p = z.to(device), a.to(device), p.to(device)
            _pred, pose = model.rollout_with_pose(z[:, :context], a[:, : context + horizon - 1])
            assert pose is not None
            target = p[:, context : context + horizon]
            e_pos, e_yaw = pose_errors(pose, target)
            pos += e_pos.mean(0).cpu()
            yaw += e_yaw.mean(0).cpu()
            moved += target[..., :2].norm(dim=-1).mean(0).cpu()
            n += 1
    k = max(n, 1)
    return {
        "available": True,
        "pos_m": (pos / k).tolist(),
        "yaw_deg": (yaw / k * 180 / np.pi).tolist(),
        "moved_m": (moved / k).tolist(),
        "pos_m_at_horizon": float(pos[-1] / k),
        "yaw_deg_at_horizon": float(yaw[-1] / k * 180 / np.pi),
    }


def binary_scores(prob: np.ndarray, label: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    """AUROC, precision, recall, F1 and accuracy of probabilities ``prob`` against ``label`` (binarised
    at 0.5; predictions at ``threshold``). AUROC is NaN without both classes."""
    prob = np.asarray(prob, np.float64).reshape(-1)
    y = np.asarray(label, np.float64).reshape(-1) > 0.5
    pred = prob > threshold
    tp = float((pred & y).sum())
    fp = float((pred & ~y).sum())
    fn = float((~pred & y).sum())
    precision = tp / (tp + fp) if tp + fp > 0 else 0.0
    recall = tp / (tp + fn) if tp + fn > 0 else 0.0
    return {
        "auroc": auroc(prob[~y], prob[y]),  # higher score ⇒ blocked: the positives play "neg" in the critic's helper
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0,
        "accuracy": float((pred == y).mean()) if y.size else 0.0,
        "pos_rate": float(y.mean()) if y.size else 0.0,
        "n": int(y.size),
    }


@torch.no_grad()
def blocked_curve(
    model: ActionConditionedPredictor, loader: DataLoader[Any], context: int, horizon: int, device: str
) -> dict[str, Any]:
    """Blocked-head quality in the planner's regime (rollout from ``context`` true steps, the H
    horizon actions scored) and teacher-forced (every step of the window on true latents) on
    held-out windows: AUROC, precision / recall / F1 at 0.5 and the positive rate, plus the AUROC
    per horizon step. Labels are binarised at 0.5 (a step is blocked when most of its frames were)."""
    if model.blocked_head is None:
        return {"available": False}
    probs: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    tf_probs: list[np.ndarray] = []
    tf_labels: list[np.ndarray] = []
    with _evaluating(model):
        for z, a, _p, b in loader:
            z, a, b = z.to(device), a.to(device), b.to(device)
            _pred, _pose, logit = model.rollout_heads(z[:, :context], a[:, : context + horizon - 1])
            assert logit is not None
            probs.append(torch.sigmoid(logit).cpu().numpy())
            labels.append(b[:, context - 1 : context - 1 + horizon].cpu().numpy())
            _pred, _pose, tf_logit = model.forward_heads(z[:, :-1], a[:, :-1])
            assert tf_logit is not None
            tf_probs.append(torch.sigmoid(tf_logit).cpu().numpy())
            tf_labels.append(b[:, :-1].cpu().numpy())
    if not probs:
        return {"available": False}
    pr, lb = np.concatenate(probs, 0), np.concatenate(labels, 0)
    out: dict[str, Any] = {"available": True, **binary_scores(pr, lb)}
    out["auroc_at_h"] = [binary_scores(pr[:, h], lb[:, h])["auroc"] for h in range(pr.shape[1])]
    out["teacher_forced"] = binary_scores(np.concatenate(tf_probs, 0), np.concatenate(tf_labels, 0))
    return out


def train_predictor(
    cfg: TrainConfig,
    pcfg: PredictorConfig,
    latent_dir: Path,
    out_dir: Path,
    budget: TimeBudget | None = None,
    rollout_dir: Path | None = None,
) -> dict[str, Any]:
    budget = budget or TimeBudget.unlimited()
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg.seed)
    ds = LatentWindowDataset(latent_dir, cfg.context, cfg.horizon, rollout_dir=rollout_dir)
    pcfg = pcfg.model_copy(update={"latent_dim": ds.latent_dim, "n_tokens": ds.n_tokens, "action_dim": ds.action_dim})
    pose_weight = cfg.pose_weight if ds.has_pose else 0.0
    if cfg.pose_weight > 0 and not ds.has_pose:
        log.warning("no robot poses next to the latents (no `pose` array, no rollout.npz): pose head untrained")
    blocked_weight = cfg.blocked_weight if ds.has_blocked else 0.0
    if cfg.blocked_weight > 0 and not ds.has_blocked:
        log.warning(
            "no blocked labels next to the latents (no `blocked` array, none in rollout.npz): blocked head untrained"
        )
    elif blocked_weight > 0:
        log.info("blocked labels: %.1f%% of the latent steps are blocked", 100 * ds.blocked_rate())
    train_ds, val_ds = split_dataset(ds, cfg.val_frac, cfg.seed, cfg.split, cfg.val_pool)
    keys = ["split", "seed", "val_frac", "context", "horizon"]
    if cfg.val_pool is not None:  # recorded only when set: checkpoints from before the setting still resume
        keys.append("val_pool")
    provenance = split_provenance(
        ds.clips,
        ds.names,
        ds.index,
        train_ds.indices,
        val_ds.indices,
        {k: getattr(cfg, k) for k in keys},
    )
    checkpoint = load_torch(out_dir / "predictor.pt") if (out_dir / "predictor.pt").exists() else None
    norm = fit_normalization(ds.clips, ds.index, train_ds.indices, ds.window)
    if checkpoint is not None:
        validate_resume(checkpoint, provenance, norm)
        validate_schedule(checkpoint, cfg)
        norm = checkpoint["norm"]
    ds.set_normalization(norm)
    loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, drop_last=len(train_ds) > cfg.batch_size)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size)
    model = ActionConditionedPredictor(pcfg).to(cfg.device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    step = 0
    ckpt = out_dir / "predictor.pt"
    if checkpoint is not None:
        d = checkpoint
        model.load_state_dict(d["state_dict"])
        opt.load_state_dict(d["optimizer"])
        step = int(d["step"])
        log.info("resumed predictor at step %d", step)
    history: list[dict[str, float]] = []

    def save(final: bool = False) -> None:
        save_torch(
            ckpt,
            {
                "state_dict": model.state_dict(),
                "optimizer": opt.state_dict(),
                "step": step,
                "cfg": pcfg.model_dump(),
                "train_cfg": cfg.model_dump(),
                "split_provenance": provenance,
                "pose_trained": pose_weight > 0,
                "blocked_trained": blocked_weight > 0,
                "norm": norm,
            },
        )
        save_json(out_dir / "state.json", {"step": step, "final": final})

    stopped = False
    while step < cfg.steps and not stopped:
        for z, a, p, b in loader:
            z, a, p, b = z.to(cfg.device), a.to(cfg.device), p.to(cfg.device), b.to(cfg.device)
            loss, parts = losses(model, z, a, cfg.context, cfg.rollout_weight, p, pose_weight, b, blocked_weight)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if cfg.lr_schedule == "cosine":
                for group in opt.param_groups:
                    group["lr"] = cosine_rate(cfg, step)
            opt.step()
            step += 1
            if step % cfg.log_every == 0:
                log.info(
                    "step %d loss %.4f tf %.4f ro %.4f pose %.4f/%.4f blocked %.4f/%.4f",
                    step,
                    float(loss.detach()),
                    parts["teacher_forced"],
                    parts["rollout"],
                    parts["pose_tf"],
                    parts["pose_rollout"],
                    parts["blocked_tf"],
                    parts["blocked_rollout"],
                )
                history.append({"step": step, "loss": float(loss.detach()), **parts})
            if step % cfg.checkpoint_every == 0:
                save()
            if step >= cfg.steps or budget.should_stop():
                stopped = step >= cfg.steps or budget.should_stop()
                break
    save(final=step >= cfg.steps)
    curve = horizon_curve(model, val_loader, cfg.context, cfg.horizon, cfg.device)
    pose: dict[str, Any] = (
        pose_curve(model, val_loader, cfg.context, cfg.horizon, cfg.device) if pose_weight > 0 else {"available": False}
    )
    if pose.get("available"):
        log.info(
            "pose head (held-out, h=%d): %.3f m / %.1f° (robot moved %.3f m)",
            cfg.horizon,
            pose["pos_m_at_horizon"],
            pose["yaw_deg_at_horizon"],
            pose["moved_m"][-1],
        )
    blocked: dict[str, Any] = (
        blocked_curve(model, val_loader, cfg.context, cfg.horizon, cfg.device)
        if blocked_weight > 0
        else {"available": False}
    )
    if blocked.get("available"):
        log.info(
            "blocked head (held-out, rollout mode): AUROC %.3f, precision %.2f, recall %.2f at 0.5 "
            "(positive rate %.1f%%, %d steps); teacher-forced AUROC %.3f",
            blocked["auroc"],
            blocked["precision"],
            blocked["recall"],
            100 * blocked["pos_rate"],
            blocked["n"],
            blocked["teacher_forced"]["auroc"],
        )
    metrics = {
        "steps": step,
        "n_windows": len(ds),
        "n_val_windows": len(val_ds),
        "split": cfg.split,
        "split_provenance": provenance,
        "horizon": curve,
        "pose": pose,
        "blocked": blocked,
        "history": history,
        "complete": step >= cfg.steps,
    }
    save_json(out_dir / "metrics.json", metrics)
    return metrics


def load_predictor(path: Path, device: str = "cpu") -> tuple[ActionConditionedPredictor, dict[str, Any]]:
    d = load_torch(path)
    cfg = dict(d["cfg"])
    has_head = any(k.startswith("pose_head.") for k in d["state_dict"])
    cfg["pose_head"] = has_head  # checkpoints from before the pose head load without one
    cfg["blocked_head"] = any(k.startswith("blocked_head.") for k in d["state_dict"])  # likewise (2026-11-08)
    model = ActionConditionedPredictor(PredictorConfig(**cfg))
    model.load_state_dict(d["state_dict"])
    model.to(device).eval()
    return model, d
