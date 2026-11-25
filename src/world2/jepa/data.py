"""Latent window dataset for predictor training: (z, action, relative pose, blocked) windows."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from world2.common.io import load_json, load_npz
from world2.common.se3 import yaw_from_quat
from world2.jepa.predictor import relative_pose


def poses_from_robot_base(robot_base: np.ndarray, n_steps: int, tubelet: int | None = None) -> np.ndarray:
    """Per-latent-step robot pose (n_steps, 3) = (x, y, yaw) from a rollout's ``robot_base`` (T, 7):
    latent step k is the pose at the first frame of its tubelet (the pose before the step's actions,
    which ``features.encode_rollout`` averages over the same frames)."""
    tb = tubelet or max(1, robot_base.shape[0] // max(n_steps, 1))
    idx = np.minimum(np.arange(n_steps) * tb, robot_base.shape[0] - 1)
    rb = robot_base[idx].astype(np.float64)
    yaw = np.array([yaw_from_quat(q) for q in rb[:, 3:7]])
    return np.stack([rb[:, 0], rb[:, 1], yaw], 1).astype(np.float32)


def blocked_from_frames(blocked: np.ndarray, n_steps: int, tubelet: int | None = None) -> np.ndarray:
    """Per-latent-step blocked label (n_steps,) in [0, 1] from a rollout's per-frame ``blocked``
    flags (T,): the fraction of latent step k's frames (the ones whose actions
    ``features.encode_rollout`` averages into action k) whose move the executor refused. The
    predictor's blocked head is trained on it with BCE; metrics binarise at 0.5."""
    b = np.asarray(blocked).astype(np.float32).reshape(-1)
    tb = tubelet or max(1, b.shape[0] // max(n_steps, 1))
    out = np.zeros(n_steps, np.float32)
    for k in range(n_steps):
        seg = b[k * tb : (k + 1) * tb]
        out[k] = float(seg.mean()) if seg.size else 0.0
    return out


def rollout_poses(rollout_dir: Path, n_steps: int) -> np.ndarray | None:
    """Poses for the latents of ``rollout_dir`` from its ``rollout.npz`` (None when absent)."""
    f = rollout_dir / "rollout.npz"
    if not f.exists():
        return None
    return poses_from_robot_base(load_npz(f)["robot_base"], n_steps)


def rollout_blocked(rollout_dir: Path, n_steps: int) -> np.ndarray | None:
    """Blocked labels for the latents of ``rollout_dir`` from its ``rollout.npz`` (None when the
    rollout or its ``blocked`` array is absent — rollouts before 2026-11-08 have none)."""
    f = rollout_dir / "rollout.npz"
    if not f.exists():
        return None
    d = load_npz(f)
    if "blocked" not in d:
        return None
    return blocked_from_frames(d["blocked"], n_steps)


def normalize_latents(z: torch.Tensor, norm: dict[str, Any] | None) -> torch.Tensor:
    """``(z - mean) / std`` with ``norm``'s per-dimension statistics (lists or tensors); ``z`` if either is absent."""
    if norm is None or norm.get("mean") is None or norm.get("std") is None:
        return z
    mean = torch.as_tensor(norm["mean"], dtype=torch.float32)
    std = torch.as_tensor(norm["std"], dtype=torch.float32)
    return (z - mean) / std


class LatentWindowDataset(Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]):
    """Windows of ``context + horizon`` latent steps. Items are ``(z, action, pose, blocked)`` with
    ``pose`` (window, 4) the pose of every step relative to the window's first step
    (``relative_pose``) and ``blocked`` (window,) the blocked label of every step's action.
    Poses come from the ``pose`` array of each latents file or, when a features artifact predates
    it, from ``<rollout_dir>/<name>/rollout.npz``; ``has_pose`` is False (poses all zero) when
    neither exists. Blocked labels likewise (``blocked`` array, else ``rollout.npz``;
    ``has_blocked`` False and zeros when neither carries them)."""

    def __init__(
        self,
        latent_dir: Path | str,
        context: int = 4,
        horizon: int = 4,
        normalize: bool = True,
        rollout_dir: Path | str | None = None,
    ) -> None:
        self.dir = Path(latent_dir)
        self.context = context
        self.horizon = horizon
        self.window = context + horizon
        norm = load_json(self.dir / "norm.json") if (self.dir / "norm.json").exists() else None
        self.mean = torch.tensor(norm["mean"], dtype=torch.float32) if (norm and normalize) else None
        self.std = torch.tensor(norm["std"], dtype=torch.float32) if (norm and normalize) else None
        self.clips: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        self.names: list[str] = []
        self.index: list[tuple[int, int]] = []
        n_pose = 0
        n_blocked = 0
        for f in sorted(self.dir.glob("*.npz")):
            d = load_npz(f)
            z, a = d["z"], d["action"]
            if z.shape[0] < self.window:
                continue
            pose = d.get("pose")
            if pose is None and rollout_dir is not None:
                pose = rollout_poses(Path(rollout_dir) / f.stem, z.shape[0])
            if pose is None:
                pose = np.zeros((z.shape[0], 3), np.float32)
            else:
                n_pose += 1
            blocked = d.get("blocked")
            if blocked is None and rollout_dir is not None:
                blocked = rollout_blocked(Path(rollout_dir) / f.stem, z.shape[0])
            if blocked is None:
                blocked = np.zeros(z.shape[0], np.float32)
            else:
                n_blocked += 1
            ci = len(self.clips)
            self.clips.append(
                (
                    z,
                    a,
                    pose.astype(np.float32)[: z.shape[0]],
                    np.asarray(blocked, np.float32).reshape(-1)[: z.shape[0]],
                )
            )
            self.names.append(f.stem)
            self.index.extend((ci, s) for s in range(z.shape[0] - self.window + 1))
        if not self.clips:
            raise ValueError(f"no latent clips of length >= {self.window} in {self.dir}")
        self.has_pose = n_pose == len(self.clips)
        self.has_blocked = n_blocked == len(self.clips)
        self.n_tokens = int(self.clips[0][0].shape[1])
        self.latent_dim = int(self.clips[0][0].shape[2])
        self.action_dim = int(self.clips[0][1].shape[1])

    def __len__(self) -> int:
        return len(self.index)

    def blocked_rate(self) -> float:
        """Share of latent steps labelled blocked (> 0.5) over every clip — the positive rate."""
        b = np.concatenate([c[3] for c in self.clips])
        return float((b > 0.5).mean()) if b.size else 0.0

    def set_normalization(self, norm: dict[str, Any]) -> None:
        """Apply training-checkpoint statistics instead of the feature-directory aggregate."""
        self.mean = torch.tensor(norm["mean"], dtype=torch.float32) if norm.get("mean") is not None else None
        self.std = torch.tensor(norm["std"], dtype=torch.float32) if norm.get("std") is not None else None
        if (self.mean is None) != (self.std is None):
            raise ValueError("normalization needs both mean and std")
        if self.mean is not None and self.std is not None:
            if self.mean.shape != (self.latent_dim,) or self.std.shape != (self.latent_dim,):
                raise ValueError("normalization feature dimension does not match latents")
            if not torch.isfinite(self.mean).all() or not torch.isfinite(self.std).all() or (self.std <= 0).any():
                raise ValueError("normalization must be finite with positive std")

    def normalize(self, z: torch.Tensor) -> torch.Tensor:
        return normalize_latents(z, {"mean": self.mean, "std": self.std})

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        ci, s = self.index[i]
        z, a, p, b = self.clips[ci]
        zt = torch.from_numpy(z[s : s + self.window].astype(np.float32))
        at = torch.from_numpy(a[s : s + self.window].astype(np.float32))
        pt = relative_pose(torch.from_numpy(p[s : s + self.window]))
        bt = torch.from_numpy(b[s : s + self.window].astype(np.float32))
        return self.normalize(zt), at, pt, bt
