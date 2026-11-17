"""Camera paths for rollouts: orbit, dolly, robot follow / first-person, freeze-time orbits."""

from __future__ import annotations

import numpy as np

from world2.common.camera import Camera


def orbit_path(
    centre: np.ndarray,
    radius: float,
    height: float,
    n: int,
    w: int,
    h: int,
    fov_x_deg: float = 70.0,
    start_deg: float = 0.0,
    sweep_deg: float = 360.0,
) -> list[Camera]:
    cams = []
    c = np.asarray(centre, dtype=np.float64)
    for i in range(n):
        a = np.radians(start_deg + sweep_deg * i / max(n, 1))
        eye = np.array([c[0] + radius * np.cos(a), c[1] + radius * np.sin(a), height])
        cams.append(Camera.look_at(f"orbit_{i:05d}", eye, c, w, h, fov_x_deg))
    return cams


def dolly_path(
    p0: np.ndarray, p1: np.ndarray, lookat: np.ndarray, n: int, w: int, h: int, fov_x_deg: float = 70.0
) -> list[Camera]:
    cams = []
    for i in range(n):
        u = i / max(n - 1, 1)
        eye = (1 - u) * np.asarray(p0, dtype=np.float64) + u * np.asarray(p1, dtype=np.float64)
        cams.append(Camera.look_at(f"dolly_{i:05d}", eye, lookat, w, h, fov_x_deg))
    return cams


FOLLOW_UP_M = 1.2  # m: the follow camera's eye above the robot base


def follow_camera(
    robot_pos: np.ndarray,
    yaw: float,
    w: int,
    h: int,
    back: float = 1.8,
    up: float = FOLLOW_UP_M,
    fov_x_deg: float = 70.0,
    name: str = "follow",
) -> Camera:
    p = np.asarray(robot_pos, dtype=np.float64)
    eye = np.array([p[0] - back * np.cos(yaw), p[1] - back * np.sin(yaw), p[2] + up])
    target = np.array([p[0] + 0.5 * np.cos(yaw), p[1] + 0.5 * np.sin(yaw), p[2] + 0.4])
    return Camera.look_at(name, eye, target, w, h, fov_x_deg)


def first_person_camera(
    robot_pos: np.ndarray,
    yaw: float,
    w: int,
    h: int,
    height: float = 0.6,
    forward: float = 0.2,
    pitch_deg: float = -8.0,
    fov_x_deg: float = 80.0,
    name: str = "first",
) -> Camera:
    p = np.asarray(robot_pos, dtype=np.float64)
    eye = np.array([p[0] + forward * np.cos(yaw), p[1] + forward * np.sin(yaw), p[2] + height])
    pitch = np.radians(pitch_deg)
    d = np.array([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), np.sin(pitch)])
    return Camera.look_at(name, eye, eye + d, w, h, fov_x_deg)


def fixed_camera(
    eye: np.ndarray, target: np.ndarray, w: int, h: int, fov_x_deg: float = 70.0, name: str = "fixed"
) -> Camera:
    return Camera.look_at(name, eye, target, w, h, fov_x_deg)
