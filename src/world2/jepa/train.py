"""Train the latent predictor: teacher-forced loss + multi-step rollout loss (+ the auxiliary pose
head's loss); horizon-error eval and pose-head validation error."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from pydantic import BaseModel
from torch.utils.data import DataLoader, Subset

from world2.common.budget import TimeBudget
from world2.common.io import load_torch, save_json, save_torch
from world2.common.log import get_logger
from world2.jepa.data import LatentWindowDataset
from world2.jepa.predictor import ActionConditionedPredictor, PredictorConfig, copy_last_baseline, pose_errors

log = get_logger("world2.jepa")


class TrainConfig(BaseModel):
    steps: int = 2000
    batch_size: int = 32
    lr: float = 3e-4
    weight_decay: float = 0.05
    context: int = 4
    horizon: int = 4
    rollout_weight: float = 0.5
    pose_weight: float = 1.0  # weight of the pose head's L1 loss (teacher-forced + rollout); 0 disables it
    val_frac: float = 0.1
    checkpoint_every: int = 500
    log_every: int = 100
    seed: int = 0
    device: str = "cpu"


def split_dataset(ds: LatentWindowDataset, val_frac: float, seed: int) -> tuple[Subset[Any], Subset[Any]]:
    rng = np.random.default_rng(seed)
    n = len(ds)
    perm = rng.permutation(n)
    n_val = max(1, int(n * val_frac))
    return Subset(ds, perm[n_val:].tolist()), Subset(ds, perm[:n_val].tolist())


def losses(
    model: ActionConditionedPredictor,
    z: torch.Tensor,
    a: torch.Tensor,
    context: int,
    rollout_weight: float,
    pose: torch.Tensor | None = None,
    pose_weight: float = 0.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """z (B,W,N,D) normalised latents, a (B,W,A), pose (B,W,4) relative poses (step 0 = reference).
    The pose head is trained on the true latents (teacher-forced, every step) and on its own rollout
    (the planner's use)."""
    use_pose = pose is not None and pose_weight > 0 and model.pose_head is not None
    pred, pose_pred = model.forward_with_pose(z[:, :-1], a[:, :-1])
    tf = (pred - z[:, 1:]).abs().mean()
    ro = torch.zeros((), device=z.device)
    pose_tf = torch.zeros((), device=z.device)
    pose_ro = torch.zeros((), device=z.device)
    if use_pose:
        assert pose is not None and pose_pred is not None
        pose_tf = (pose_pred - pose[:, 1:]).abs().mean()
    if rollout_weight > 0:
        zc = z[:, :context]
        steps = z.shape[1] - context
        cur = zc
        errs = []
        perrs = []
        for k in range(steps):
            out, pk = model.forward_with_pose(cur, a[:, : cur.shape[1]])
            nxt = out[:, -1:]
            errs.append((nxt - z[:, context + k : context + k + 1]).abs().mean())
            if use_pose:
                assert pose is not None and pk is not None
                perrs.append((pk[:, -1] - pose[:, context + k]).abs().mean())
            cur = torch.cat([cur, nxt], 1)
        ro = torch.stack(errs).mean()
        if perrs:
            pose_ro = torch.stack(perrs).mean()
    total = tf + rollout_weight * ro + pose_weight * (pose_tf + pose_ro)
    return total, {
        "teacher_forced": float(tf.detach()),
        "rollout": float(ro.detach()),
        "pose_tf": float(pose_tf.detach()),
        "pose_rollout": float(pose_ro.detach()),
    }


@torch.no_grad()
def horizon_curve(
    model: ActionConditionedPredictor, loader: DataLoader[Any], context: int, horizon: int, device: str
) -> dict[str, Any]:
    model.eval()
    err = torch.zeros(horizon)
    base = torch.zeros(horizon)
    n = 0
    for z, a, _p in loader:
        z, a = z.to(device), a.to(device)
        pred = model.rollout(z[:, :context], a[:, : context + horizon - 1])
        target = z[:, context : context + horizon]
        err += (pred - target).abs().mean(dim=(0, 2, 3)).cpu()
        base += (copy_last_baseline(z[:, :context], horizon) - target).abs().mean(dim=(0, 2, 3)).cpu()
        n += 1
    model.train()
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
    model.eval()
    pos = torch.zeros(horizon)
    yaw = torch.zeros(horizon)
    moved = torch.zeros(horizon)
    n = 0
    for z, a, p in loader:
        z, a, p = z.to(device), a.to(device), p.to(device)
        _pred, pose = model.rollout_with_pose(z[:, :context], a[:, : context + horizon - 1])
        assert pose is not None
        target = p[:, context : context + horizon]
        e_pos, e_yaw = pose_errors(pose, target)
        pos += e_pos.mean(0).cpu()
        yaw += e_yaw.mean(0).cpu()
        moved += target[..., :2].norm(dim=-1).mean(0).cpu()
        n += 1
    model.train()
    k = max(n, 1)
    return {
        "available": True,
        "pos_m": (pos / k).tolist(),
        "yaw_deg": (yaw / k * 180 / np.pi).tolist(),
        "moved_m": (moved / k).tolist(),
        "pos_m_at_horizon": float(pos[-1] / k),
        "yaw_deg_at_horizon": float(yaw[-1] / k * 180 / np.pi),
    }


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
    train_ds, val_ds = split_dataset(ds, cfg.val_frac, cfg.seed)
    loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, drop_last=len(train_ds) > cfg.batch_size)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size)
    model = ActionConditionedPredictor(pcfg).to(cfg.device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    step = 0
    ckpt = out_dir / "predictor.pt"
    if ckpt.exists():
        d = load_torch(ckpt)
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
                "pose_trained": pose_weight > 0,
                "norm": {
                    "mean": ds.mean.tolist() if ds.mean is not None else None,
                    "std": ds.std.tolist() if ds.std is not None else None,
                },
            },
        )
        save_json(out_dir / "state.json", {"step": step, "final": final})

    stopped = False
    while step < cfg.steps and not stopped:
        for z, a, p in loader:
            z, a, p = z.to(cfg.device), a.to(cfg.device), p.to(cfg.device)
            loss, parts = losses(model, z, a, cfg.context, cfg.rollout_weight, p, pose_weight)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
            if step % cfg.log_every == 0:
                log.info(
                    "step %d loss %.4f tf %.4f ro %.4f pose %.4f/%.4f",
                    step,
                    float(loss.detach()),
                    parts["teacher_forced"],
                    parts["rollout"],
                    parts["pose_tf"],
                    parts["pose_rollout"],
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
    metrics = {
        "steps": step,
        "n_windows": len(ds),
        "n_val_windows": len(val_ds),
        "horizon": curve,
        "pose": pose,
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
    model = ActionConditionedPredictor(PredictorConfig(**cfg))
    model.load_state_dict(d["state_dict"])
    model.to(device).eval()
    return model, d
