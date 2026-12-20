"""Bounded-memory spherical preflight. Test whether one camera rotation explains a pair of panoramas."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from world2.capture.ingest import frame_sharpness
from world2.capture.panorama import CutView, cut_views
from world2.capture.rig import rotation
from world2.capture.settings import CaptureRejected, CaptureSettings
from world2.capture.views import drop_view, sampled_indices


@dataclass(frozen=True)
class _Features:
    xy: np.ndarray
    bearings: np.ndarray
    descriptors: np.ndarray


@dataclass
class Walk:
    sampled: int = 0
    retained: int = 0
    blurred: int = 0
    masked: list[float] = field(default_factory=list)
    sharpness: list[float] = field(default_factory=list)
    clipped: list[float] = field(default_factory=list)
    residuals: list[float | None] = field(default_factory=list)
    loop: bool = False


def _features(view: CutView, walk: Walk) -> _Features | None:
    grey = cv2.cvtColor(view.image, cv2.COLOR_BGR2GRAY)
    valid = view.valid
    # A Laplacian touches the adjacent pixels. Clear exclusions before computing descriptors as well.
    interior = cv2.erode(valid.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    if not interior.any():
        return None
    grey[~valid] = 0
    walk.sharpness.append(float(cv2.Laplacian(grey, cv2.CV_64F)[interior].var()))
    walk.clipped.append(float(np.mean((grey[valid] <= 5) | (grey[valid] >= 250))))
    sift = cv2.SIFT_create(nfeatures=600)  # type: ignore[attr-defined]
    keys, desc = sift.detectAndCompute(grey, interior.astype(np.uint8) * 255)
    if desc is None or len(keys) < 8:
        return None
    xy = np.array([k.pt for k in keys], dtype=np.float64) + 0.5
    rays = np.column_stack(((xy - [view.cx, view.cy]) / view.fx, np.ones(len(xy))))
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    return _Features(xy, rays @ rotation(view.yaw_deg, view.pitch_deg), desc)


def _matches(a: _Features, b: _Features) -> tuple[np.ndarray, np.ndarray] | None:
    """A ratio test, then geometric verification within a pinhole pair, before pooling directions."""
    raw = cv2.BFMatcher(cv2.NORM_L2).knnMatch(a.descriptors, b.descriptors, k=2)
    good = [(p.queryIdx, p.trainIdx) for p, q in raw if p.distance < 0.75 * q.distance]
    if len(good) < 12:
        return None
    i, j = np.asarray(good).T
    _, mask = cv2.findFundamentalMat(a.xy[i], b.xy[j], cv2.FM_RANSAC, 1.5, 0.999)
    if mask is None or mask.sum() < max(12, len(i) * 0.5):
        return None
    use = mask.ravel().astype(bool)
    return a.bearings[i[use]], b.bearings[j[use]]


def _motion(a: dict[float, _Features], b: dict[float, _Features], min_matches: int) -> float | None:
    """A turn in a repetitive room can match the wrong wall in the same or an adjacent sensor."""
    nearby = []
    shifts: dict[float, list[tuple[np.ndarray, np.ndarray]]] = {}
    for yaw, start in a.items():
        order = sorted(b, key=lambda k: abs((k - yaw + 180) % 360 - 180))
        matched = False
        for i, other in enumerate(order):
            match = _matches(start, b[other])
            if match is None:
                continue
            if i < 3 and not matched:
                nearby.append(match)
                matched = True
            # Pool one cyclic shift at a time. A mask can leave holes, so use the actual yaw.
            shift = round((other - yaw) % 360, 8)
            shifts.setdefault(shift, []).append(match)
    # Retain the local overlap requirement. Also try the best supported rotation across the
    # entire ring, so repeated texture cannot pick a different wall for each direction.
    local_fit = _rotation_residual(nearby, min_matches)
    if local_fit is None:
        return None
    strongest = max(shifts.values(), key=lambda groups: sum(len(x) for x, _ in groups))
    full_fit = _rotation_residual(strongest, min_matches)
    return min(local_fit, full_fit) if full_fit is not None else local_fit


def _rotation_residual(groups: list[tuple[np.ndarray, np.ndarray]], min_matches: int) -> float | None:
    """Robust rotation-only fit on calibrated rays. A turn can produce very large raw pixel displacement."""
    if len(groups) < 2 or sum(len(left) for left, _ in groups) < min_matches:
        return None
    x = np.concatenate([left for left, _ in groups])
    y = np.concatenate([right for _, right in groups])
    keep = np.ones(len(x), dtype=bool)
    for _ in range(3):
        u, _, vt = np.linalg.svd(x[keep].T @ y[keep])
        rot = u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt
        angles = np.rad2deg(np.arccos(np.clip(np.sum((x @ rot) * y, axis=1), -1, 1)))
        keep = angles <= np.quantile(angles, 0.75)
    return float(np.median(angles))


def scan_walk(path: Path, settings: CaptureSettings, min_matches: int) -> Walk:
    """Use the same sample IDs and masks as capture. Keep features for the first and previous positions."""
    walk = Walk()
    first = previous = None
    cap = cv2.VideoCapture(str(path))
    try:
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        schedule = set(sampled_indices(count, settings.target_frames))
        for frame in range(count):
            if not cap.grab():
                raise CaptureRejected("Incomplete video. Re-export the stitched walk.")
            if frame not in schedule:
                continue
            ok, panorama = cap.retrieve()
            if not ok or panorama is None:
                raise CaptureRejected("Incomplete panorama. Re-export the stitched walk.")
            walk.sampled += 1
            blurred = frame_sharpness(panorama) < settings.min_sharpness
            walk.blurred += int(blurred)
            current = {}
            retained = False
            for view in cut_views(panorama, settings.views, settings.mask):
                fraction = view.masked_frac
                walk.masked.append(fraction)
                if blurred or drop_view(fraction, settings.mask):
                    continue
                retained = True
                if view.pitch_deg != 0:
                    continue
                features = _features(view, walk)
                if features is not None and walk.sharpness[-1] >= settings.min_sharpness:
                    current[view.yaw_deg] = features
            walk.retained += int(retained)
            # Keep a gap when a panorama is dropped. Its neighbours were never adjacent samples.
            if first is None:
                first = current
            if previous is not None:
                walk.residuals.append(_motion(previous, current, min_matches))
            previous = current
        if first and previous and len(schedule) > 2:
            walk.loop = _motion(first, previous, min_matches) is not None
    finally:
        cap.release()
    return walk
