"""Camera accuracy after a proper Sim(3) alignment, using matched image names."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from world2.common.camera import Camera


def pose_error(predicted: Sequence[Camera], truth: Sequence[Camera]) -> dict[str, Any]:
    """Median centre error (metres) and orientation error (degrees), after Umeyama alignment.

    Cameras use world-to-camera R/t. Fit a positive scale, proper rotation, and
    translation on camera centres; apply the same rotation to camera orientations.
    At least three non-collinear matched centres are needed. Report registration
    coverage separately: a low error on a partial reconstruction is not full coverage.
    """
    pred = {c.name: c for c in predicted}
    gt = {c.name: c for c in truth}
    if len(pred) != len(predicted) or len(gt) != len(truth):
        raise ValueError("duplicate camera names")
    names = sorted(pred.keys() & gt.keys())
    if len(names) < 3:
        raise ValueError("pose accuracy requires at least three matched cameras")
    for cam in [pred[n] for n in names] + [gt[n] for n in names]:
        if not np.isfinite(cam.R).all() or not np.isfinite(cam.t).all():
            raise ValueError("camera poses must be finite")
        if not np.allclose(cam.R @ cam.R.T, np.eye(3), atol=1e-5) or not np.isclose(np.linalg.det(cam.R), 1):
            raise ValueError("camera orientations must be proper rotations")
    x = np.stack([-pred[n].R.T @ pred[n].t for n in names])
    y = np.stack([-gt[n].R.T @ gt[n].t for n in names])
    xc, yc = x - x.mean(0), y - y.mean(0)
    if np.linalg.matrix_rank(xc) < 2 or np.linalg.matrix_rank(yc) < 2:
        raise ValueError("matched camera centres must be non-collinear")
    u, singular, vt = np.linalg.svd(yc.T @ xc / len(names))
    signs = np.ones(3)
    signs[-1] = 1 if np.linalg.det(u @ vt) > 0 else -1
    rotation = (u * signs) @ vt
    scale = float((singular * signs).sum() / np.mean(np.sum(xc**2, axis=1)))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("alignment requires a finite positive scale")
    translation = y.mean(0) - scale * rotation @ x.mean(0)
    aligned = scale * (x @ rotation.T) + translation
    distances = np.linalg.norm(aligned - y, axis=1)
    angles = []
    for name in names:
        r_aligned = pred[name].R @ rotation.T
        cos_angle = (np.trace(r_aligned @ gt[name].R.T) - 1) / 2
        angles.append(float(np.degrees(np.arccos(np.clip(cos_angle, -1, 1)))))
    median_m, median_deg = float(np.median(distances)), float(np.median(angles))
    return {
        "n_matched": len(names),
        "n_truth": len(truth),
        "registered_fraction": len(names) / len(truth),
        "translation_m": median_m,
        "rotation_deg": median_deg,
        "translation_gate_m": 0.02,
        "rotation_gate_deg": 1.0,
        "gate_ok": median_m < 0.02 and median_deg < 1.0,
        "scale": scale,
        "rotation": rotation.tolist(),
        "translation": translation.tolist(),
        "per_camera": [
            {"name": name, "translation_m": float(distances[i]), "rotation_deg": angles[i]}
            for i, name in enumerate(names)
        ],
    }
