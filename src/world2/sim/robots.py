"""Robots: builtin differential-drive base (kinematic mocap body) and MuJoCo Menagerie attachment."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from world2.proxy.compile_mjcf import DIFFDRIVE_SIZE
from world2.proxy.program import RobotSpec
from world2.recon.gaussians import GaussianSet
from world2.render.mesh2splat import box_to_gaussians


@dataclass
class DiffDriveController:
    max_v: float = 0.8
    max_w: float = 1.8
    k_heading: float = 2.5
    slow_radius: float = 0.6

    def command(self, pos: np.ndarray, yaw: float, target: np.ndarray) -> tuple[float, float]:
        d = np.asarray(target)[:2] - np.asarray(pos)[:2]
        dist = float(np.linalg.norm(d))
        if dist < 1e-6:
            return 0.0, 0.0
        heading = float(np.arctan2(d[1], d[0]))
        err = (heading - yaw + np.pi) % (2 * np.pi) - np.pi
        w = float(np.clip(self.k_heading * err, -self.max_w, self.max_w))
        v = self.max_v * min(1.0, dist / self.slow_radius) * max(0.0, np.cos(err))
        return float(v), w

    @staticmethod
    def integrate(pos: np.ndarray, yaw: float, v: float, w: float, dt: float) -> tuple[np.ndarray, float]:
        yaw2 = yaw + w * dt
        mid = yaw + 0.5 * w * dt
        p = np.asarray(pos, dtype=np.float64).copy()
        p[0] += v * np.cos(mid) * dt
        p[1] += v * np.sin(mid) * dt
        return p, float((yaw2 + np.pi) % (2 * np.pi) - np.pi)


def robot_gaussians(robot: RobotSpec, spacing: float = 0.06, mode: str = "object") -> GaussianSet:
    """Splats of the builtin base in the robot's local frame (origin on the floor)."""
    sx, sy, sz = DIFFDRIVE_SIZE
    colour = np.array([0.2, 0.2, 0.25]) if mode != "proxy" else np.array([0.95, 0.58, 0.26])
    base = box_to_gaussians(
        np.array([sx, sy, sz]), np.array([0, 0, sz / 2]), np.array([1, 0, 0, 0.0]), colour, spacing, object_id=-2
    )
    head_col = np.array([0.9, 0.3, 0.2]) if mode != "proxy" else colour
    head = box_to_gaussians(
        np.array([0.12, 0.12, 0.1]),
        np.array([0.15, 0, sz + 0.05]),
        np.array([1, 0, 0, 0.0]),
        head_col,
        spacing,
        object_id=-2,
    )
    return GaussianSet.concat([base, head])


def menagerie_xml_path(name: str) -> Path:
    """Resolve a MuJoCo Menagerie model to its scene XML (downloads on first use) [verify]."""
    import mujoco_menagerie as mm  # type: ignore[import-not-found]

    robot = mm.get(name)
    for attr in ("path", "resolve", "download"):
        fn = getattr(robot, attr, None)
        if callable(fn):
            try:
                p = fn()
                p = Path(p)
                if p.is_dir():
                    scene = p / (robot.default_scene or robot.default_model)
                    return scene
                return p
            except TypeError:
                continue
    raise RuntimeError(f"cannot resolve menagerie model {name!r}; check mujoco_menagerie API")


def attach_menagerie(scene_xml: str, name: str, pos: np.ndarray, yaw: float, prefix: str = "r/") -> str:
    """Attach a Menagerie robot to the compiled scene via MjSpec and return the merged XML [verify]."""
    import mujoco

    from world2.common.se3 import quat_from_yaw

    spec = mujoco.MjSpec.from_string(scene_xml)
    child = mujoco.MjSpec.from_file(str(menagerie_xml_path(name)))
    frame = spec.worldbody.add_frame(pos=np.asarray(pos, dtype=np.float64), quat=quat_from_yaw(yaw))
    spec.attach(child, prefix=prefix, frame=frame)
    return str(spec.to_xml())
