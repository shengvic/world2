"""Initial Gaussians from sparse SfM points (or a random cloud when there are none)."""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from world2.recon.gaussians import GaussianSet


def knn_scale(xyz: np.ndarray, k: int = 4) -> np.ndarray:
    if xyz.shape[0] <= k:
        return np.full(xyz.shape[0], 0.05)
    d, _ = cKDTree(xyz).query(xyz, k=k)
    return np.clip(d[:, 1:].mean(1), 1e-4, None)


def init_from_points(
    xyz: np.ndarray,
    rgb: np.ndarray,
    sh_degree: int = 3,
    opacity: float = 0.1,
    max_points: int | None = None,
    seed: int = 0,
) -> GaussianSet:
    xyz = np.asarray(xyz, dtype=np.float64)
    rgb = np.asarray(rgb, dtype=np.float32)
    if max_points is not None and xyz.shape[0] > max_points:
        sel = np.random.default_rng(seed).choice(xyz.shape[0], max_points, replace=False)
        xyz, rgb = xyz[sel], rgb[sel]
    scale = knn_scale(xyz)
    return GaussianSet.from_points(xyz, rgb, scale, opacity, sh_degree=sh_degree)


def init_random(centre: np.ndarray, extent: float, n: int = 10000, sh_degree: int = 3, seed: int = 0) -> GaussianSet:
    rng = np.random.default_rng(seed)
    xyz = centre + rng.uniform(-extent, extent, size=(n, 3))
    rgb = rng.uniform(0.2, 0.8, size=(n, 3)).astype(np.float32)
    return GaussianSet.from_points(xyz, rgb, extent / 30.0, 0.1, sh_degree=sh_degree)
