"""Metric scale from the camera height: which cameras' median height above the floor the prior divides.

A COLMAP reconstruction has no metric scale. The proxy stage fits the floor and scales the world so the
cameras' median height above it equals `proxy.camera_height_m`. A capture of several clips held at
different heights (S4 §5: chest, above the head, below the knee) names the clip the prior is measured on
with `proxy.camera_height_clip`; the clips come from the capture's `frames/meta.json`. Pure functions,
numpy and the standard library only.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np


def _clip_heights(heights: Mapping[str, float], clip: Mapping[str, Any]) -> list[float]:
    return [float(heights[n]) for n in clip.get("names", []) if n in heights]


def clip_camera_heights(heights: Mapping[str, float], clips: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """One row per clip, in order: the clip's registered cameras and their height above the floor.

    `heights` maps a camera name to its height. A clip whose frames have no camera gives `n_cameras: 0`
    and `None` heights.
    """
    rows: list[dict[str, Any]] = []
    for clip in clips:
        zs = _clip_heights(heights, clip)
        rows.append(
            {
                "name": str(clip["name"]),
                "n_cameras": len(zs),
                "median_height_m": float(np.median(zs)) if zs else None,
                "min_height_m": min(zs) if zs else None,
                "max_height_m": max(zs) if zs else None,
            }
        )
    return rows


def metric_scale_height(
    heights: Mapping[str, float], clips: Sequence[Mapping[str, Any]] | None, camera_height_clip: str | None
) -> float:
    """The camera height the metric-scale prior divides: the median over every camera, or over one clip's.

    `camera_height_clip` unset keeps the median over all cameras (the value before the key existed). Set,
    it names a clip of `clips`; a missing clip list, an unknown name or a clip without a registered
    camera raises `ValueError`.
    """
    if camera_height_clip is None:
        return float(np.median(np.array(list(heights.values()), dtype=np.float64)))
    if not clips:
        raise ValueError(
            f"proxy.camera_height_clip is {camera_height_clip!r} but the capture's frames/meta.json lists no clips"
        )
    clip = next((c for c in clips if c.get("name") == camera_height_clip), None)
    if clip is None:
        names = ", ".join(str(c.get("name")) for c in clips)
        raise ValueError(f"proxy.camera_height_clip {camera_height_clip!r} is not a clip of the capture: {names}")
    zs = _clip_heights(heights, clip)
    if not zs:
        raise ValueError(f"proxy.camera_height_clip {camera_height_clip!r}: no frame of that clip has a camera")
    return float(np.median(np.array(zs, dtype=np.float64)))


__all__ = ["clip_camera_heights", "metric_scale_height"]
