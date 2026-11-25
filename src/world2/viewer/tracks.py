"""Rollout → viewer track ``world2.viewer-track/1`` (ruling 8): an exact copy, nothing resampled.

Every float is the float64 value of the recorded float32 number, so ``np.float32(track[k])`` gives
back the ``rollout.npz`` array bit for bit.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from world2.common.io import load_json
from world2.common.log import get_logger
from world2.proxy.program import SceneProgram
from world2.sim.rollout import Rollout
from world2.viewer.guard import BundleError
from world2.viewer.programs import accepted_program_hashes, match_program

TRACK_SCHEMA = "world2.viewer-track/1"
ROLLOUT_FILES = ("rollout.npz", "cameras.json", "meta.json")


def rollout_dirs(stage_dir: Path) -> list[Path]:
    """``<stage_dir>/rollouts/r*/`` in name order, keeping folders that hold a complete rollout. A folder that lacks
    one of ``ROLLOUT_FILES`` is left out and named in a warning, so it does not vanish from the bundle unseen."""
    root = Path(stage_dir) / "rollouts"
    if not root.is_dir():
        return []
    kept = []
    for d in sorted((d for d in root.glob("r*") if d.is_dir()), key=lambda d: d.name):
        missing = [f for f in ROLLOUT_FILES if not (d / f).is_file()]
        if missing:
            get_logger("world2.viewer").warning(
                "rollout %s (%s) is skipped: it lacks %s", d.name, d, ", ".join(missing)
            )
        else:
            kept.append(d)
    return kept


def attach_tracks(dirs: list[Path], program: SceneProgram, what: str = "proxy program") -> list[tuple[Path, str, str]]:
    """Match each rollout folder to ``program`` by the ``program_sha`` its ``meta.json`` records (rulings 8–9).

    Returns ``(folder, recorded hash, form)`` per folder; a folder with no recorded hash, or one that matches no
    accepted hash of ``program``, is a ``BundleError``. ``what`` names the program in that message.
    """
    out = []
    for d in dirs:
        recorded = load_json(d / "meta.json").get("program_sha")
        if not recorded:
            raise BundleError(f"rollout {d.name} ({d}): program_sha is missing in meta.json; it cannot be matched")
        form = match_program(str(recorded), program)
        if form is None:
            accepted = ", ".join(f"{f}={s}" for f, s in accepted_program_hashes(program).items())
            raise BundleError(
                f"rollout {d.name} ({d}) records program_sha {recorded}, which matches no accepted hash of the "
                f"{what} ({accepted})"
            )
        out.append((d, str(recorded), form))
    return out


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
    """Compact, key-sorted JSON (byte-stable for the same rollout); a NaN or infinity is refused, naming the field."""
    try:
        text = json.dumps(track, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except ValueError as e:
        bad = [k for k in sorted(track) if not _finite_json(track[k])]
        field = bad[0] if bad else "a field"
        raise BundleError(f"rollout {path.stem}: {field} holds a non-finite value") from e
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def _finite_json(value: object) -> bool:
    try:
        json.dumps(value, allow_nan=False)
    except ValueError:
        return False
    return True
