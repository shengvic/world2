"""A moving or rotating spherical camera in a textured 5 x 4 x 3 m room. No supplied poses."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from world2.capture.synthetic_clip import write_clip
from world2.common.io import sha256_file

HEIGHT = 1.4


def pose(sample: int, count: int, spin: bool = False) -> tuple[np.ndarray, float]:
    phase = sample * 2 * np.pi / count
    if spin:
        return np.array([0, 0, HEIGHT]), 13.0 * sample
    return np.array([-0.85 * np.cos(phase), 0.55 * np.sin(phase), HEIGHT]), 6.0 * np.sin(phase)


def _room(width: int, textures: list[np.ndarray], eye: np.ndarray, yaw: float) -> np.ndarray:
    """Intersect panoramic rays with the six planes. World axes are right, forward, up."""
    height = width // 2
    lon = ((np.arange(width, dtype=np.float32) + 0.5) / width - 0.5) * (2 * np.pi) + np.deg2rad(yaw).astype(np.float32)
    lat = (0.5 - (np.arange(height, dtype=np.float32) + 0.5) / height) * np.pi
    out = np.empty((height, width, 3), np.uint8)
    for top in range(0, height, 128):
        angle = lat[top : top + 128, None]
        dx, dy, dz = np.broadcast_arrays(np.cos(angle) * np.sin(lon), np.cos(angle) * np.cos(lon), np.sin(angle))
        rays = np.stack([dx, dy, dz])
        lo = np.array([-2.5, -2, 0]) - eye
        hi = np.array([2.5, 2, 3]) - eye
        with np.errstate(divide="ignore"):
            distance = np.where(rays < 0, lo[:, None, None], hi[:, None, None]) / rays
        owner = distance.argmin(axis=0)
        hits = rays * distance.min(axis=0) + eye[:, None, None]
        band = out[top : top + 128]
        for axis in range(3):
            for side in range(2):
                valid = (owner == axis) & ((rays[axis] > 0) == side)
                if not valid.any():
                    continue
                u, v = (hits[i][valid] for i in range(3) if i != axis)
                band[valid] = textures[2 * axis + side][((v + 2.5) * 128).astype(int), ((u + 2.5) * 128).astype(int)]
    return out


def walk_config(
    path: Path,
    *,
    width: int = 1280,
    count: int = 8,
    size: int = 256,
    spin: bool = False,
    repeated: bool = False,
    turn_deg: float | None = None,
    blurred: tuple[int, ...] = (),
) -> dict[str, Any]:
    """Make a seeded MP4, its provenance and a small overlapping layout using real codec and lens geometry."""
    rng = np.random.default_rng(1907)
    textures = []
    for _ in range(6):
        levels = [
            cv2.resize(rng.integers(0, 256, (n, n), dtype=np.uint8), (768, 768), interpolation=cv2.INTER_NEAREST)
            for n in (56, 160, 384)
        ]
        grey = cv2.addWeighted(cv2.addWeighted(levels[0], 0.5, levels[1], 0.5, 0), 0.8, levels[2], 0.2, 0)
        textures.append(cv2.cvtColor(grey, cv2.COLOR_GRAY2BGR))
    if repeated:
        textures = [textures[0]] * 6
    frames = []
    for i in range(count):
        eye, yaw = pose(i, count, spin)
        frame = _room(width, textures, eye, yaw if turn_deg is None else turn_deg * i)
        frames.append(cv2.GaussianBlur(frame, (0, 0), 5.0) if i in blurred else frame)
    write_clip(path, frames, 4)
    return {
        "source": {
            "kind": "video",
            "path": str(path),
            "projection": "equirectangular",
            "provenance": {
                "projection": "equirectangular",
                "export_sha256": sha256_file(path),
                "original_sha256": "a" * 64,
                "note": "Synthetic textured room",
            },
            "target_frames": count,
            "min_sharpness": 0,
            "camera_model": "PINHOLE",
            "rig": "auto",
            "undistort": False,
            "views": {"size": size, "rings": [{"pitch_deg": 0, "count": 6}, {"pitch_deg": -45, "count": 3}]},
        },
        "min_registered_frac": 0.9,
        "preflight": "enforce",
    }
