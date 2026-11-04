"""Pinhole cameras in OpenCV convention (x right, y down, z forward); ``cameras.json`` IO."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from world2.common.io import load_json, save_json
from world2.common.se3 import quat_slerp, quat_to_rotmat, rotmat_to_quat


@dataclass(frozen=True)
class Camera:
    """``x_cam = R @ x_world + t``."""

    name: str
    w: int
    h: int
    fx: float
    fy: float
    cx: float
    cy: float
    R: np.ndarray
    t: np.ndarray

    def __post_init__(self) -> None:
        object.__setattr__(self, "R", np.asarray(self.R, dtype=np.float64).reshape(3, 3))
        object.__setattr__(self, "t", np.asarray(self.t, dtype=np.float64).reshape(3))

    # --- matrices -------------------------------------------------------------------------
    @property
    def K(self) -> np.ndarray:
        return np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1.0]])

    @property
    def viewmat(self) -> np.ndarray:
        T = np.eye(4)
        T[:3, :3] = self.R
        T[:3, 3] = self.t
        return T

    @property
    def c2w(self) -> np.ndarray:
        T = np.eye(4)
        T[:3, :3] = self.R.T
        T[:3, 3] = -self.R.T @ self.t
        return T

    @property
    def position(self) -> np.ndarray:
        return -self.R.T @ self.t

    @property
    def forward(self) -> np.ndarray:
        return self.R[2].copy()

    @property
    def up(self) -> np.ndarray:
        return -self.R[1]

    @property
    def fov_x(self) -> float:
        return float(2 * np.arctan(self.w / (2 * self.fx)))

    # --- projection -----------------------------------------------------------------------
    def to_cam(self, pts: np.ndarray) -> np.ndarray:
        return np.asarray(pts, dtype=np.float64) @ self.R.T + self.t

    def project(self, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """World points (N,3) → pixel coords (N,2) and depths (N,). Points behind get depth<=0."""
        pc = self.to_cam(pts)
        z = pc[:, 2]
        zs = np.where(np.abs(z) < 1e-9, 1e-9, z)
        u = self.fx * pc[:, 0] / zs + self.cx
        v = self.fy * pc[:, 1] / zs + self.cy
        return np.stack([u, v], axis=1), z

    def in_image(self, uv: np.ndarray, margin: float = 0.0) -> np.ndarray:
        return (
            (uv[:, 0] >= -margin) & (uv[:, 0] < self.w + margin) & (uv[:, 1] >= -margin) & (uv[:, 1] < self.h + margin)
        )

    def ray_dirs(self) -> np.ndarray:
        """World-space unit ray directions per pixel (H, W, 3) through pixel centres."""
        ys, xs = np.mgrid[0 : self.h, 0 : self.w]
        d = np.stack(
            [(xs + 0.5 - self.cx) / self.fx, (ys + 0.5 - self.cy) / self.fy, np.ones_like(xs, dtype=np.float64)], -1
        )
        d = d / np.linalg.norm(d, axis=-1, keepdims=True)
        return d @ self.R  # (R^T d^T)^T

    # --- constructors ---------------------------------------------------------------------
    @classmethod
    def look_at(
        cls,
        name: str,
        eye: Sequence[float] | np.ndarray,
        target: Sequence[float] | np.ndarray,
        w: int,
        h: int,
        fov_x_deg: float = 70.0,
        up: Sequence[float] | np.ndarray = (0.0, 0.0, 1.0),
    ) -> Camera:
        eye_v = np.asarray(eye, dtype=np.float64)
        f = np.asarray(target, dtype=np.float64) - eye_v
        f = f / np.linalg.norm(f)
        upv = np.asarray(up, dtype=np.float64)
        r = np.cross(f, upv)
        if np.linalg.norm(r) < 1e-6:  # looking straight up/down
            r = np.cross(f, np.array([1.0, 0.0, 0.0]))
        r = r / np.linalg.norm(r)
        d = np.cross(f, r)  # y axis points down
        R = np.stack([r, d, f], axis=0)
        t = -R @ eye_v
        fx = w / (2 * np.tan(np.radians(fov_x_deg) / 2))
        return cls(name, w, h, fx, fx, w / 2, h / 2, R, t)

    @classmethod
    def from_c2w(cls, name: str, c2w: np.ndarray, K: np.ndarray, w: int, h: int) -> Camera:
        c2w = np.asarray(c2w, dtype=np.float64)
        R = c2w[:3, :3].T
        t = -R @ c2w[:3, 3]
        return cls(name, w, h, float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2]), R, t)

    def transformed(self, T: np.ndarray) -> Camera:
        """The same camera after the world is moved by the 4x4 rigid or similarity transform ``T``
        (``x_new = s·R·x + t``). Camera-frame depths are rescaled by ``s`` too, so pixels are unchanged."""
        A = np.asarray(T, dtype=np.float64)[:3, :3]
        t = np.asarray(T, dtype=np.float64)[:3, 3]
        s = float(abs(np.linalg.det(A)) ** (1.0 / 3.0))
        R = A / s
        R_new = self.R @ R.T
        return self.with_pose(R_new, s * self.t - R_new @ t)

    def with_pose(self, R: np.ndarray, t: np.ndarray, name: str | None = None) -> Camera:
        return replace(self, R=np.asarray(R), t=np.asarray(t), name=name or self.name)

    def resized(self, scale: float) -> Camera:
        w = max(1, int(round(self.w * scale)))
        h = max(1, int(round(self.h * scale)))
        sx, sy = w / self.w, h / self.h
        return replace(self, w=w, h=h, fx=self.fx * sx, fy=self.fy * sy, cx=self.cx * sx, cy=self.cy * sy)

    # --- serialisation --------------------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "w": self.w,
            "h": self.h,
            "fx": self.fx,
            "fy": self.fy,
            "cx": self.cx,
            "cy": self.cy,
            "R": self.R.tolist(),
            "t": self.t.tolist(),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Camera:
        return cls(
            d["name"],
            int(d["w"]),
            int(d["h"]),
            float(d["fx"]),
            float(d["fy"]),
            float(d["cx"]),
            float(d["cy"]),
            np.asarray(d["R"]),
            np.asarray(d["t"]),
        )


def save_cameras(path: Path | str, cams: Iterable[Camera]) -> None:
    save_json(path, [c.to_dict() for c in cams])


def load_cameras(path: Path | str) -> list[Camera]:
    return [Camera.from_dict(d) for d in load_json(path)]


def interpolate_cameras(keys: Sequence[Camera], n: int, name_prefix: str = "path") -> list[Camera]:
    """Smooth path through key cameras: slerp on rotation, linear on position, n frames in total."""
    if len(keys) == 1:
        return [replace(keys[0], name=f"{name_prefix}_{i:05d}") for i in range(n)]
    out: list[Camera] = []
    segs = len(keys) - 1
    quats = [rotmat_to_quat(k.R) for k in keys]
    poss = [k.position for k in keys]
    for i in range(n):
        s = i / max(n - 1, 1) * segs
        j = min(int(np.floor(s)), segs - 1)
        u = s - j
        q = quat_slerp(quats[j], quats[j + 1], u)
        p = (1 - u) * poss[j] + u * poss[j + 1]
        R = quat_to_rotmat(q)
        out.append(keys[0].with_pose(R, -R @ p, name=f"{name_prefix}_{i:05d}"))
    return out
