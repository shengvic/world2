"""Rollout → viewer track ``world2.viewer-track/1`` (ruling 8): an exact copy, nothing resampled.

Every float is the float64 value of the recorded float32 number, so ``np.float32(track[k])`` gives
back the ``rollout.npz`` array bit for bit.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from world2.sim.rollout import Rollout

TRACK_SCHEMA = "world2.viewer-track/1"
ROLLOUT_FILES = ("rollout.npz", "cameras.json", "meta.json")


def rollout_dirs(stage_dir: Path) -> list[Path]:
    """``<stage_dir>/rollouts/r*/`` in name order, keeping folders that hold a complete rollout."""
    root = Path(stage_dir) / "rollouts"
    if not root.is_dir():
        return []
    return sorted(
        (d for d in root.glob("r*") if d.is_dir() and all((d / f).is_file() for f in ROLLOUT_FILES)),
        key=lambda d: d.name,
    )


def _f64(a: np.ndarray) -> list[Any]:
    out: list[Any] = np.asarray(a).astype(np.float64).tolist()
    return out


def rollout_to_track(ro: Rollout) -> dict[str, Any]:
    return {
        "schema": TRACK_SCHEMA,
        "t": _f64(ro.t),
        "object_ids": [int(i) for i in ro.object_ids],
        "obj_pose": _f64(ro.obj_pose),
        "robot_base": _f64(ro.robot_base),
        "action": _f64(ro.action),
        "blocked": [bool(b) for b in ro.blocked_flags()],
        "cameras": [c.to_dict() for c in ro.cameras],
        "events": json.loads(json.dumps(ro.events)),
        "meta": json.loads(json.dumps(ro.meta)),
    }


def write_track(path: Path, track: dict[str, Any]) -> None:
    """Compact, key-sorted JSON (byte-stable for the same rollout)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(track, sort_keys=True, separators=(",", ":"), allow_nan=False))
