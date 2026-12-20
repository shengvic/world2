"""Re-localisation of a dead-reckoned pose estimate against the observed frame, using the explicit
world as the map (ADR-014): render the scene at a small grid of candidate poses around the estimate
and keep the candidate whose render matches the observation best (photometric, on downsampled frames).

The search is coarse-to-fine: a 3 × 3 × 3 grid over (x, y, yaw) at ``xy_m`` / ``yaw_deg`` steps
around the estimate, then the same grid at a third of the step around the best candidate, so
≈ 54 renders pull an estimate that is off by up to ``xy_m`` / ``yaw_deg`` back to within the fine
step (0.1 m / 5° with the defaults). The caller supplies the renderer, so the same search runs on
the splat (the eval's observation sensor) or on the proxy render."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from world2.common.io import check_valid_pixels


@dataclass
class RelocConfig:
    every: int = 5  # re-localise after every ``every``-th planner step (0 disables)
    xy_m: float = 0.3  # coarse grid half-width and step in x / y (metres)
    yaw_deg: float = 15.0  # coarse grid half-width and step in yaw (degrees)
    steps: int = 3  # candidates per axis per pass (odd: the estimate itself is a candidate)
    refine: bool = True  # second pass at a third of the step around the coarse best
    downsample: int = 2  # compare frames pooled by this factor (robust to small misalignments)
    min_gain: float = 0.0  # only move the estimate when the match improves by this share of the score


def downsample(frame: np.ndarray, factor: int) -> np.ndarray:
    """Area-average an (H, W[, C]) uint8/float frame by ``factor`` (crops the remainder) → float32."""
    f = np.asarray(frame, dtype=np.float32)
    if factor <= 1:
        return f
    h, w = f.shape[0] // factor * factor, f.shape[1] // factor * factor
    f = f[:h, :w]
    if f.ndim == 2:
        return f.reshape(h // factor, factor, w // factor, factor).mean(axis=(1, 3))
    return f.reshape(h // factor, factor, w // factor, factor, f.shape[2]).mean(axis=(1, 3))


def photometric_score(a: np.ndarray, b: np.ndarray, *, valid: np.ndarray | None = None) -> float:
    """Mean absolute difference of two frames of the same shape (lower = better match)."""
    if valid is not None:
        check_valid_pixels(valid, a.shape[:2])
        a, b = a[valid], b[valid]
    return float(np.abs(np.asarray(a, np.float32) - np.asarray(b, np.float32)).mean())


def candidate_grid(est: np.ndarray, xy_m: float, yaw_rad: float, steps: int) -> list[np.ndarray]:
    """``steps³`` poses (x, y, yaw) on a grid of half-width ``xy_m`` / ``yaw_rad`` around ``est``
    (offsets in the world frame; the estimate itself is included when ``steps`` is odd)."""
    offs = np.linspace(-1.0, 1.0, max(1, int(steps))) if steps > 1 else np.zeros(1)
    out = []
    for dx in offs * xy_m:
        for dy in offs * xy_m:
            for dyaw in offs * yaw_rad:
                out.append(np.array([est[0] + dx, est[1] + dy, est[2] + dyaw], np.float64))
    return out


def relocalize(
    observed: np.ndarray,
    est: np.ndarray,
    render: Callable[[np.ndarray], np.ndarray],
    cfg: RelocConfig | None = None,
    *,
    valid: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Pull the pose estimate ``est`` = (x, y, yaw) toward the pose whose render matches
    ``observed`` (H, W, 3 uint8) best. ``render(pose)`` returns the frame the sensor would see from
    ``pose`` (same size as ``observed``). Returns the corrected pose and a record: the score of the
    estimate and of the result, the shift applied (m, deg) and the number of renders."""
    cfg = cfg or RelocConfig()
    support = None
    if valid is not None:
        check_valid_pixels(valid, observed.shape[:2])
        observed = np.where(valid[..., None], observed, 0)
        # No partially observed blocks. Match downsample's cropping at the right and bottom.
        support = downsample(~valid, cfg.downsample) == 0
        if not support.any():
            raise ValueError("No valid support after pooling")
    obs = downsample(observed, cfg.downsample)
    est = np.asarray(est, np.float64).copy()
    n_renders = 0

    def score(pose: np.ndarray) -> float:
        nonlocal n_renders
        n_renders += 1
        rendered = render(pose)
        if valid is not None:
            rendered = np.where(valid[..., None], rendered, 0)
        return photometric_score(obs, downsample(rendered, cfg.downsample), valid=support)

    s_est = score(est)
    best, s_best = est.copy(), s_est
    xy, yaw = cfg.xy_m, np.radians(cfg.yaw_deg)
    passes = [(xy, yaw)] + ([(xy / 3.0, yaw / 3.0)] if cfg.refine else [])
    for xy_k, yaw_k in passes:
        centre = best.copy()
        for cand in candidate_grid(centre, xy_k, yaw_k, cfg.steps):
            if np.allclose(cand, est):
                continue  # already scored
            s = score(cand)
            if s < s_best - 1e-9:
                best, s_best = cand, s
    gain = (s_est - s_best) / max(s_est, 1e-9)
    moved = gain > cfg.min_gain and not np.allclose(best, est)
    out = best if moved else est
    dyaw = (out[2] - est[2] + np.pi) % (2 * np.pi) - np.pi
    out[2] = (out[2] + np.pi) % (2 * np.pi) - np.pi
    return out, {
        **({"n_valid_pixels": int(support.sum())} if support is not None else {}),
        "score_est": s_est,
        "score_best": s_best if moved else s_est,
        "shift_m": float(np.linalg.norm(out[:2] - est[:2])),
        "shift_deg": float(np.degrees(abs(dyaw))),
        "n_renders": n_renders,
        "moved": bool(moved),
    }
