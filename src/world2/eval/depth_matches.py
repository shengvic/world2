"""Match a candidate map render to an observed image and solve for a planar camera correction (ADR-059).

The only geometry available to the fit is the candidate camera and its render. The camera height,
pitch, roll and intrinsics stay fixed. The reference camera belongs to the evaluator.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import cv2
import numpy as np
from scipy.optimize import least_squares

from world2.common.camera import Camera
from world2.common.io import check_valid_pixels

if TYPE_CHECKING:
    from world2.render.backend import RenderOutput


@dataclass(frozen=True)
class DepthSearch:
    """Settings written to the localization record and resume key."""

    version: int = 2
    iterations: int = 6
    features: int = 2048
    contrast: float = 0.005
    ratio: float = 0.8
    min_alpha: float = 0.5
    min_depth_m: float = 0.1
    min_inliers: int = 6
    inlier_px: float = 5.0
    loss_scales_px: tuple[float, ...] = (10.0, 2.0)
    xy_m: float = 0.3  # total search half-width per axis from the original estimate
    yaw_deg: float = 15.0
    retry_xy_m: float = 0.15
    retry_near_fraction: float = 0.1  # check almost stationary translations against other map views
    min_gain: float = 0.001


@dataclass(frozen=True)
class Features:
    uv: np.ndarray
    descriptors: np.ndarray
    valid: np.ndarray | None = None


def features(rgb: np.ndarray, cfg: DepthSearch, valid: np.ndarray | None = None) -> Features | None:
    mask = None
    if valid is not None:
        check_valid_pixels(valid, rgb.shape[:2])
        rgb = np.where(valid[..., None], rgb, 0)
        mask = valid.astype(np.uint8) * 255
    gray = cv2.cvtColor((np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    sift = cv2.SIFT.create(nfeatures=cfg.features, contrastThreshold=cfg.contrast)
    keys, descriptors = sift.detectAndCompute(gray, mask)
    if descriptors is None or len(keys) < cfg.min_inliers:
        return None
    return Features(np.array([k.pt for k in keys]), descriptors, valid)


def _mutual(source: Features, target: Features, ratio: float) -> np.ndarray:
    """Require the nearest-neighbour ratio test in both directions and count each location once."""
    matcher = cv2.BFMatcher(cv2.NORM_L2)

    def pairs(a: Features, b: Features) -> dict[int, int]:
        matches = matcher.knnMatch(a.descriptors, b.descriptors, k=2)
        return {m.queryIdx: m.trainIdx for m, n in matches if m.distance < ratio * n.distance}

    reverse = pairs(target, source)
    indices = [(i, j) for i, j in pairs(source, target).items() if reverse.get(j) == i]
    if not indices:
        return np.empty((0, 2), dtype=int)
    both = np.array(indices)
    # SIFT may assign several orientations to the same point.
    return both[np.unique(source.uv[both[:, 0]], axis=0, return_index=True)[1]]


def _fit(
    cam: Camera,
    source: np.ndarray,
    depth: np.ndarray,
    observed: np.ndarray,
    shift: np.ndarray,
    cfg: DepthSearch,
) -> tuple[np.ndarray, int]:
    """Fit total (dx, dy, dyaw) from the start. The current camera already includes `shift`.

    SIFT centres are at integer pixel indices. The map projects to pixel centres at i + 0.5.
    Rendered depth is axial Z, so back-project with unnormalised rays. Row vectors multiplied
    by Rz(delta) undo the camera's world yaw before projection through the current camera.
    """
    principal = np.array([cam.cx, cam.cy])
    focal = np.array([cam.fx, cam.fy])
    rays = np.column_stack(((source + 0.5 - principal) / focal, np.ones(len(source))))
    relative = (rays * depth[:, None]) @ cam.R

    def residual(p: np.ndarray) -> np.ndarray:
        dx, dy, angle = p - shift
        c, s = math.cos(angle), math.sin(angle)
        rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        xyz = (relative - [dx, dy, 0.0]) @ rz @ cam.R.T
        predicted = xyz[:, :2] / np.maximum(xyz[:, 2:], 1e-6) * focal + principal
        return (predicted - (observed + 0.5)).ravel()

    bound = np.array([cfg.xy_m, cfg.xy_m, math.radians(cfg.yaw_deg)])
    p = shift
    for scale in cfg.loss_scales_px:
        p = least_squares(residual, p, bounds=(-bound, bound), loss="soft_l1", f_scale=scale, max_nfev=40).x
    inliers = np.linalg.norm(residual(p).reshape(-1, 2), axis=1) <= cfg.inlier_px
    return p, int(inliers.sum())


def propose(
    cam: Camera, view: RenderOutput, target: Features, shift: np.ndarray, cfg: DepthSearch
) -> tuple[np.ndarray | None, int, int]:
    """Propose a bounded shift with counts of usable pairs and inliers. Abstain if support is weak."""
    source = features(view.rgb, cfg, target.valid)
    if source is None:
        return None, 0, 0
    i, j = _mutual(source, target, cfg.ratio).T
    cols, rows = np.rint(source.uv[i]).astype(int).T
    inside = (cols >= 0) & (cols < cam.w) & (rows >= 0) & (rows < cam.h)
    at = rows[inside], cols[inside]
    z, alpha = view.depth[at], view.alpha[at]
    valid = np.isfinite(z) & (z >= cfg.min_depth_m) & np.isfinite(alpha) & (alpha >= cfg.min_alpha)
    n = int(valid.sum())
    if n < cfg.min_inliers:
        return None, n, 0
    uv, obs = source.uv[i[inside][valid]], target.uv[j[inside][valid]]
    p, count = _fit(cam, uv, z[valid], obs, shift, cfg)
    return (p if count >= cfg.min_inliers else None), n, count
