"""Latent window dataset for predictor training."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from world2.common.io import load_json, load_npz


class LatentWindowDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    def __init__(self, latent_dir: Path | str, context: int = 4, horizon: int = 4, normalize: bool = True) -> None:
        self.dir = Path(latent_dir)
        self.context = context
        self.horizon = horizon
        self.window = context + horizon
        norm = load_json(self.dir / "norm.json") if (self.dir / "norm.json").exists() else None
        self.mean = torch.tensor(norm["mean"], dtype=torch.float32) if (norm and normalize) else None
        self.std = torch.tensor(norm["std"], dtype=torch.float32) if (norm and normalize) else None
        self.clips: list[tuple[np.ndarray, np.ndarray]] = []
        self.index: list[tuple[int, int]] = []
        for f in sorted(self.dir.glob("*.npz")):
            d = load_npz(f)
            z, a = d["z"], d["action"]
            if z.shape[0] < self.window:
                continue
            ci = len(self.clips)
            self.clips.append((z, a))
            self.index.extend((ci, s) for s in range(z.shape[0] - self.window + 1))
        if not self.clips:
            raise ValueError(f"no latent clips of length >= {self.window} in {self.dir}")
        self.n_tokens = int(self.clips[0][0].shape[1])
        self.latent_dim = int(self.clips[0][0].shape[2])
        self.action_dim = int(self.clips[0][1].shape[1])

    def __len__(self) -> int:
        return len(self.index)

    def normalize(self, z: torch.Tensor) -> torch.Tensor:
        if self.mean is None or self.std is None:
            return z
        return (z - self.mean) / self.std

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        ci, s = self.index[i]
        z, a = self.clips[ci]
        zt = torch.from_numpy(z[s : s + self.window].astype(np.float32))
        at = torch.from_numpy(a[s : s + self.window].astype(np.float32))
        return self.normalize(zt), at
