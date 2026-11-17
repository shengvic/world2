"""The golden conventions fixture (S5-R5, S5-A4): one asymmetric scene whose numbers pin the camera and
box-corner conventions for Python and for the browser viewer's tests.

Everything is synthetic (the SimRoom program poses plus one tilted pose); no real data is involved.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from world2.capture.synthetic import simroom_program
from world2.common.camera import Camera
from world2.common.se3 import quat_normalize, quat_to_rotmat
from world2.proxy.program import box_corners

FIXTURE_SCHEMA = "world2.viewer-conventions/1"

_FRAME = {
    "world": "z-up, floor at z=0, metres",
    "camera": "OpenCV: x right, y down, z forward; x_cam = R @ x_world + t",
    "quaternion": "wxyz",
    "pixel": "continuous, origin at the image's top-left corner; the centre of pixel (0, 0) is (0.5, 0.5)",
    "corner_order": "box_corners: local (+-1, +-1, +-1) * size / 2; z=-1 face first, then z=+1; "
    "(-,-), (+,-), (+,+), (-,+) within a face",
}

# a tilted box: not a pure yaw, so a swapped axis or quaternion order changes its corners
_TILTED = {"id": 100, "name": "tilted_box", "size": [0.6, 0.35, 0.2], "pos": [0.35, -1.15, 0.9]}
_TILTED_QUAT = [0.9, 0.25, -0.3, 0.2]

_LOCAL_POINTS = [[0.11, -0.07, 0.05], [-0.13, 0.09, -0.04], [0.02, 0.06, 0.08]]

_POINTS_WORLD = [
    [0.7, 1.3, 0.45],
    [-1.4, 0.8, 1.1],
    [2.1, -0.6, 0.3],
    [-0.9, -1.7, 0.75],
    [1.6, 1.9, 1.25],
    [-2.3, 1.7, 0.2],
    [0.4, -0.35, 1.6],
    [2.6, 0.45, 0.85],
    [-0.2, 0.15, 0.55],
    [1.2, -1.3, 1.05],
]


def _cameras() -> list[Camera]:
    a = Camera.look_at("cam_a", eye=[0.8, -3.9, 1.7], target=[-0.2, 0.6, 0.7], w=160, h=100, fov_x_deg=62.0)
    a = Camera("cam_a", 160, 100, 141.5, 126.0, 83.25, 41.5, a.R, a.t)
    b = Camera.look_at("cam_b", eye=[-2.7, 2.1, 1.3], target=[1.2, -0.4, 0.6], w=128, h=96, fov_x_deg=75.0)
    roll = np.radians(14.0)  # rolled about the optical axis
    rz = np.array([[np.cos(roll), -np.sin(roll), 0.0], [np.sin(roll), np.cos(roll), 0.0], [0.0, 0.0, 1.0]])
    eye = -b.R.T @ b.t
    r2 = rz @ b.R
    b = Camera("cam_b", 128, 96, 97.0, 108.5, 58.75, 52.0, r2, -r2 @ eye)
    return [a, b]


def make_conventions_fixture() -> dict[str, Any]:
    program = simroom_program()
    objs: list[dict[str, Any]] = []
    for o in program.objects:
        objs.append({"id": o.id, "name": o.name, "size": list(o.shape.size), "pos": list(o.pose.pos),
                     "quat": list(o.pose.quat)})  # fmt: skip
    objs.append({**_TILTED, "quat": [float(x) for x in quat_normalize(np.asarray(_TILTED_QUAT))]})
    for d in objs:
        d["corners_world"] = box_corners(np.asarray(d["size"]), np.asarray(d["pos"]), np.asarray(d["quat"])).tolist()
    points_local = []
    for d in objs:
        local = np.asarray(_LOCAL_POINTS) * (np.asarray(d["size"]) / 0.4)
        world = local @ quat_to_rotmat(np.asarray(d["quat"])).T + np.asarray(d["pos"])
        points_local.append({"object_id": d["id"], "local": local.tolist(), "world": world.tolist()})
    cams = _cameras()
    pts = np.asarray(_POINTS_WORLD, dtype=np.float64)
    pixels = {}
    for c in cams:
        uv, z = c.project(pts)
        pixels[c.name] = {"uv": uv.tolist(), "depth": z.tolist()}
    return {
        "schema": FIXTURE_SCHEMA,
        "program_sha": program.sha(),
        "frame": dict(_FRAME),
        "cameras": [c.to_dict() for c in cams],
        "points_world": pts.tolist(),
        "objects": objs,
        "points_local": points_local,
        "pixels": pixels,
    }
