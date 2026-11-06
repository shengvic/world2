"""Latent window dataset for predictor training: (z, action, relative pose) windows."""

from __future__ import annotations

from pathlib import Path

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


def rollout_poses(rollout_dir: Path, n_steps: int) -> np.ndarray | None:
    """Poses for the latents of ``rollout_dir`` from its ``rollout.npz`` (None when absent)."""
    f = rollout_dir / "rollout.npz"
    if not f.exists():
        return None
    return poses_from_robot_base(load_npz(f)["robot_base"], n_steps)


class LatentWindowDataset(Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]):
    """Windows of ``context + horizon`` latent steps. Items are ``(z, action, pose)`` with ``pose``
    (window, 4) the pose of every step relative to the window's first step (``relative_pose``).
    Poses come from the ``pose`` array of each latents file or, when a features artifact predates
    it, from ``<rollout_dir>/<name>/rollout.npz``; ``has_pose`` is False (poses all zero) when
    neither exists."""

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
        self.clips: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        self.names: list[str] = []
        self.index: list[tuple[int, int]] = []
        n_pose = 0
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
            ci = len(self.clips)
            self.clips.append((z, a, pose.astype(np.float32)[: z.shape[0]]))
            self.names.append(f.stem)
            self.index.extend((ci, s) for s in range(z.shape[0] - self.window + 1))
        if not self.clips:
            raise ValueError(f"no latent clips of length >= {self.window} in {self.dir}")
        self.has_pose = n_pose == len(self.clips)
        self.n_tokens = int(self.clips[0][0].shape[1])
        self.latent_dim = int(self.clips[0][0].shape[2])
        self.action_dim = int(self.clips[0][1].shape[1])

    def __len__(self) -> int:
        return len(self.index)

    def normalize(self, z: torch.Tensor) -> torch.Tensor:
        if self.mean is None or self.std is None:
            return z
        return (z - self.mean) / self.std

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ci, s = self.index[i]
        z, a, p = self.clips[ci]
        zt = torch.from_numpy(z[s : s + self.window].astype(np.float32))
        at = torch.from_numpy(a[s : s + self.window].astype(np.float32))
        pt = relative_pose(torch.from_numpy(p[s : s + self.window]))
        return self.normalize(zt), at, pt
