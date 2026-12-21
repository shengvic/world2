"""Analytic SimRoom panoramas and direct pinholes, independent of the S6 extraction math.

World +Y is the zero yaw direction, +X is right and +Z is up. Both cameras cast
their own rays into the actual SimRoom boxes. Continuous wall and floor patterns
expose orientation errors even in directions without a visible object.
"""

from __future__ import annotations

import math

import numpy as np

from world2.capture.synthetic import simroom_program
from world2.capture.synthetic_clip import _slab
from world2.common.camera import Camera
from world2.common.se3 import quat_to_rotmat

EYE = np.array([0.21, 0.12, 1.44])


def _cast(directions: np.ndarray, eye: np.ndarray = EYE) -> np.ndarray:
    program = simroom_program()
    x0, x1, y0, y1 = program.room.bounds()
    height = program.room.ceiling_height
    half = np.array([(x1 - x0) / 2, (y1 - y0) / 2, height / 2])
    origin = eye - (np.array([x0, y0, 0]) + half)
    rays = np.ascontiguousarray(directions.reshape(-1, 3).T)
    _, depth = _slab(origin, rays, half)
    wall = np.argmax(np.abs((origin[:, None] + rays * depth) / half[:, None]), axis=0)
    colors = np.array([[0.60, 0.74, 0.85], [0.90, 0.70, 0.46], [0.48, 0.51, 0.61]])[wall]
    for obj in program.objects:
        local = quat_to_rotmat(np.asarray(obj.pose.quat)).T
        entry, leave = _slab(local @ (eye - obj.pose.pos), local @ rays, np.array(obj.bbox_size()) / 2)
        hit = (entry > 0) & (entry <= leave) & (entry < depth)
        depth[hit] = entry[hit]
        colors[hit] = obj.color
    x, y, z = eye[:, None] + rays * depth
    light = 0.73 + 0.14 * np.sin(11 * x + 7 * z) + 0.12 * np.cos(13 * y - 9 * z)
    return np.rint(colors * (255 * light[:, None])).astype(np.uint8).reshape(directions.shape)


def room_sphere(width: int = 4096, *, eye: np.ndarray = EYE) -> np.ndarray:
    height = width // 2
    lon = ((np.arange(width) + 0.5) / width - 0.5) * math.tau
    lat = (0.5 - (np.arange(height) + 0.5) / height) * math.pi
    result = np.empty((height, width, 3), np.uint8)
    for start in range(0, height, 32):
        rows = slice(start, start + 32)
        clat = np.cos(lat[rows, None])
        result[rows] = _cast(
            np.stack(np.broadcast_arrays(clat * np.sin(lon), clat * np.cos(lon), np.sin(lat[rows, None])), -1), eye
        )
    return result


def direct_camera(yaw: float, pitch: float, size: int = 960) -> np.ndarray:
    heading = math.radians(yaw)
    elevation = math.radians(pitch)
    target = EYE + np.array(
        [math.sin(heading) * math.cos(elevation), math.cos(heading) * math.cos(elevation), math.sin(elevation)]
    )
    cam = Camera.look_at("reference", EYE, target, size, size, fov_x_deg=90)
    return np.concatenate([_cast(block) for block in np.array_split(cam.ray_dirs(), 8)])


def psnr(actual: np.ndarray, reference: np.ndarray) -> float:
    mse = float(np.mean(np.square(actual.astype(np.float64) - reference)))
    return math.inf if mse == 0 else 10 * math.log10(255**2 / mse)
