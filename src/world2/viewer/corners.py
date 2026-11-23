"""Expected box-corner pixels for the S5-A9 geometry check (ruling 20).

Each program box, at the recorded object pose of frame k (objects the rollout does not track keep their program
pose), goes through frame k's recorded camera with ``Camera.project``. The browser test compares these pixels with
the corners the viewer actually draws (``__world2.boxCornersPx()``).

Frames: ``n`` evenly spaced targets, each moved forward to the next frame (after the previous pick) that has at least
one corner in front of the camera and inside the image. Every corner left out is listed with its reason.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from world2.common.camera import Camera
from world2.common.io import load_json
from world2.proxy.program import SceneProgram, box_corners

REASONS = ("behind_camera", "outside_image")
REPORT_SCHEMA = "world2.viewer-corners/1"


class CornersError(ValueError):
    """The report cannot be made: too few qualifying frames, or a file the bundle should have is missing."""


class UnknownRolloutError(CornersError):
    """The rollout is not in the bundle (the command exits 2; any other ``CornersError`` exits 1)."""


def _object_corners(program: SceneProgram, track: dict[str, Any], k: int) -> list[tuple[int, np.ndarray]]:
    poses = {int(i): track["obj_pose"][k][j] for j, i in enumerate(track["object_ids"])}
    out: list[tuple[int, np.ndarray]] = []
    for o in program.objects:
        if o.id in poses:
            p = np.asarray(poses[o.id], dtype=np.float64)
            out.append((o.id, box_corners(np.asarray(o.bbox_size()), p[:3], p[3:])))
        else:
            out.append((o.id, o.corners()))
    return out


def frame_corners(
    program: SceneProgram, track: dict[str, Any], k: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """(compared, excluded) corners of frame k: ``{id, k, px, depth}`` and ``{frame, id, k, reason}``."""
    cam = Camera.from_dict(track["cameras"][k])
    compared: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    for oid, pts in _object_corners(program, track, k):
        uv, z = cam.project(pts)
        inside = cam.in_image(uv)
        for c in range(pts.shape[0]):
            if z[c] <= 0:
                excluded.append({"frame": k, "id": oid, "k": c, "reason": "behind_camera"})
            elif not inside[c]:
                excluded.append({"frame": k, "id": oid, "k": c, "reason": "outside_image"})
            else:
                compared.append({"id": oid, "k": c, "px": [float(uv[c, 0]), float(uv[c, 1])], "depth": float(z[c])})
    return compared, excluded


def select_frames(program: SceneProgram, track: dict[str, Any], n: int) -> list[int]:
    """Up to n distinct, increasing frames that each compare at least one corner (fewer when the track runs out)."""
    T = len(track["t"])
    picks: list[int] = []
    for i in range(n):
        target = (i * (T - 1)) // (n - 1) if n > 1 else 0
        k = max(target, picks[-1] + 1 if picks else 0)
        while k < T and not frame_corners(program, track, k)[0]:
            k += 1
        if k >= T:
            break
        picks.append(k)
    return picks


def _need_file(path: Path) -> None:
    if not path.is_file():
        raise CornersError(f"{path.name} is missing from the bundle ({path}); is this a viewer bundle folder?")


def corners_report(bundle: Path, rollout: str, n: int) -> dict[str, Any]:
    """The expected-pixel report for ``n`` frames of one bundle rollout; raises CornersError when it cannot."""
    bundle = Path(bundle)
    _need_file(bundle / "bundle.json")
    entries = {e["name"]: e for e in load_json(bundle / "bundle.json")["rollouts"]}
    if rollout not in entries:
        raise UnknownRolloutError(f"rollout {rollout!r} is not in the bundle (has {sorted(entries)})")
    _need_file(bundle / "program.json")
    _need_file(bundle / entries[rollout]["file"])
    program = SceneProgram.load(bundle / "program.json")
    track = load_json(bundle / entries[rollout]["file"])
    frames = select_frames(program, track, n)
    if len(frames) < n:
        raise CornersError(
            f"only {len(frames)} of {n} frames have an in-image corner in front of the camera "
            f"({len(track['t'])} frames in {rollout})"
        )
    out_frames: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    for k in frames:
        compared, ex = frame_corners(program, track, k)
        out_frames.append({"frame": k, "camera": track["cameras"][k], "corners": compared})
        excluded.extend(ex)
    return {
        "schema": REPORT_SCHEMA,
        "rollout": rollout,
        "program_sha": program.sha(),
        "frames": out_frames,
        "excluded": excluded,
    }
