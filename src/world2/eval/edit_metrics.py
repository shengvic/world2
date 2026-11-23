"""Edit measurements (S3 §5.5, rulings 11, 12, 21, 28): locality PSNR outside the proxy-geometry mask, hole
fraction, residue left inside an old box and the renderer's row-order diagnostic.

Pixel metrics read in-memory float renders in [0, 1], never an encoded clip.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any

import cv2
import numpy as np
import torch

from world2.common.camera import Camera
from world2.proxy.program import SceneProgram
from world2.recon.gaussians import GaussianSet
from world2.render.backend import SplatRenderer
from world2.render.edit_clips import reorder_rows_last

LOCALITY_MIN_DB = 40.0  # [estimate], spec §5.5
DILATE_FRAC = 0.03  # [estimate]
PSNR_CAP_DB = 100.0
HOLE_ALPHA = 0.5
RESIDUE_SHRINK = 0.10
RESIDUE_WARN = 0.10  # [estimate]


def psnr(a: np.ndarray, b: np.ndarray, mask: np.ndarray | None = None) -> float | None:
    """PSNR (max 1.0) over every pixel *not* in ``mask`` (H, W), all channels; capped at 100 dB (zero MSE → 100).

    ``None`` when no pixel is left.
    """
    x = np.asarray(a, dtype=np.float64)
    y = np.asarray(b, dtype=np.float64)
    if mask is not None:
        keep = ~np.asarray(mask, dtype=bool)
        x, y = x[keep], y[keep]
    if x.size == 0:
        return None
    mse = float(np.mean((x - y) ** 2))
    if mse <= 0.0:
        return PSNR_CAP_DB
    return float(min(PSNR_CAP_DB, -10.0 * math.log10(mse)))


def dilate(masks: np.ndarray, frac: float = DILATE_FRAC) -> np.ndarray:
    """Each (H, W) mask dilated by a square kernel of radius ``ceil(frac × hypot(w, h))`` px (ruling 11)."""
    m = np.asarray(masks, dtype=bool)
    if m.ndim == 2:
        return dilate(m[None], frac)[0]
    if m.shape[0] == 0:
        return m.copy()
    h, w = m.shape[1:3]
    r = int(math.ceil(frac * math.hypot(w, h)))
    kernel = np.ones((2 * r + 1, 2 * r + 1), np.uint8)
    return np.stack([cv2.dilate(v.astype(np.uint8), kernel) > 0 for v in m])


def locality_psnr(
    rgb_before: np.ndarray, rgb_after: np.ndarray, masks: np.ndarray, *, threshold_db: float = LOCALITY_MIN_DB
) -> dict[str, Any]:
    """Per-view PSNR outside ``masks`` (already dilated), its min, median and worst view (ruling 12).

    A view with no pixel outside its mask is ``None`` and skipped; ``pass`` is ``min >= threshold_db``, or
    ``None`` when every view is ``None``.
    """
    per_view = [psnr(b, a, m) for b, a, m in zip(rgb_before, rgb_after, masks, strict=True)]
    vals = [(v, i) for i, v in enumerate(per_view) if v is not None]
    if not vals:
        return {
            "per_view": per_view,
            "min": None,
            "median": None,
            "worst_view": None,
            "threshold_db": float(threshold_db),
            "pass": None,
        }
    worst, worst_i = min(vals)
    return {
        "per_view": per_view,
        "min": float(worst),
        "median": float(np.median([v for v, _ in vals])),
        "worst_view": int(worst_i),
        "threshold_db": float(threshold_db),
        "pass": bool(worst >= threshold_db),
    }


def hole_fraction(mask_before_obj: np.ndarray, alpha_after: np.ndarray) -> float | None:
    """Share of the old objects' pixels (undilated before mask) whose after alpha is below 0.5.

    ``None`` when the before mask is empty (an add-only edit).
    """
    m = np.asarray(mask_before_obj, dtype=bool)
    n = int(m.sum())
    if n == 0:
        return None
    return float((np.asarray(alpha_after)[m] < HOLE_ALPHA).sum() / n)


def _inside_mass(splats: GaussianSet, centre: np.ndarray, R: np.ndarray, half: np.ndarray) -> float:
    means = splats.means.detach().cpu().double().numpy()
    local = (means - centre) @ R  # world → object frame (R columns are the object axes)
    inside = np.all(np.abs(local) < half, axis=1)
    if not inside.any():
        return 0.0
    opac = splats.opacities.detach().cpu().double().numpy()
    return float(opac[inside].sum())


def residue_ratio(
    splats_before: GaussianSet,
    splats_after: GaussianSet,
    before: SceneProgram,
    ids: Iterable[int],
    *,
    threshold: float = RESIDUE_WARN,
) -> dict[str, Any]:
    """Opacity mass left strictly inside each old box shrunk by 10 %, after over before (ruling 28).

    Every Gaussian counts, whatever its label. A zero denominator (or an ID not in ``before``) gives ``None``;
    ``measurable`` is whether any ratio exists, and ``warn`` is ``max > threshold`` or ``None`` when not measured.
    """
    b = {o.id: o for o in before.objects}
    per_id: dict[str, float | None] = {}
    for oid in sorted({int(i) for i in ids}):
        obj = b.get(oid)
        if obj is None:
            per_id[str(oid)] = None
            continue
        T = obj.pose.matrix()
        half = np.asarray(obj.bbox_size(), dtype=np.float64) / 2 * (1.0 - RESIDUE_SHRINK)
        den = _inside_mass(splats_before, T[:3, 3], T[:3, :3], half)
        num = _inside_mass(splats_after, T[:3, 3], T[:3, :3], half)
        per_id[str(oid)] = None if den <= 0.0 else num / den
    vals = [v for v in per_id.values() if v is not None]
    mx = max(vals) if vals else None
    return {
        "per_id": per_id,
        "max": mx,
        "measurable": bool(vals),
        "warn": None if mx is None else bool(mx > threshold),
        "threshold": float(threshold),
    }


def order_check_psnr_db(splats: GaussianSet, oid: int, cams: list[Camera], renderer: SplatRenderer) -> float:
    """Min over ``cams`` of the PSNR between a render of ``splats`` and of the same rows with ``oid``'s moved last.

    Same Gaussians, row order only: anything below 100 dB is the renderer's order dependence among depth ties.
    """
    if not cams:
        raise ValueError("order_check_psnr_db: no cameras")
    moved = reorder_rows_last(splats, oid)
    worst = PSNR_CAP_DB
    with torch.no_grad():
        for cam in cams:
            a = renderer.render(splats, cam).rgb
            b = renderer.render(moved, cam).rgb
            v = psnr(np.asarray(a), np.asarray(b))
            worst = min(worst, PSNR_CAP_DB if v is None else v)
    return float(worst)
