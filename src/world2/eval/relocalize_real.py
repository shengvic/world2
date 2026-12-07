"""Re-localisation on real photos (S4 §6.7): the planar search of ``relocalize`` (ADR-014), run from a start
moved off a held-out frame's COLMAP pose, against that frame's real image, with the splat as the map.

Three arms run on the same frames and the same start offsets:

* ``real`` — the real image, the start is the reference moved 0.10–0.25 m and 5–12° in the plane;
* ``control_rendered`` — the render at the reference instead of the real image, same start (the search itself);
* ``control_no_offset`` — the real image, the start is the reference (how far the real image pulls the pose).

The renderer is passed in, so this module imports no GPU stack; the stage ``reloc_real`` supplies the splat."""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from world2.common.camera import Camera
from world2.eval.relocalize import RelocConfig, relocalize

SCHEMA = "world2.real-reloc/1"
ARMS = ("real", "control_rendered", "control_no_offset")
ONE_STEP_M, ONE_STEP_DEG = 0.1, 5.0  # the resolution of the default search (a third of 0.3 m / 15°)

Frame = tuple[str, np.ndarray, Camera]


@dataclass(frozen=True)
class RealRelocConfig:
    seed: int = 0  # start offsets
    offset_m: tuple[float, float] = (0.10, 0.25)  # start distance from the reference, uniform
    offset_deg: tuple[float, float] = (5.0, 12.0)  # start yaw magnitude from the reference, uniform, random sign
    min_frames: int = 10  # fewer held-out frames: status "too_few_frames", no arm runs
    fine: bool = True  # a second search from the result at a finer grid
    fine_xy_m: float = 0.1
    fine_yaw_deg: float = 5.0
    gain_offset: bool = False  # fit every observed image to the reference render (gain and offset per channel)


def planar_pose(cam: Camera) -> np.ndarray:
    """(x, y, yaw) of ``cam``: the centre's x and y, and the heading of the optical axis in the floor plane."""
    f = cam.R[2]  # Rᵀ·[0, 0, 1]: the optical axis in the world
    c = cam.position
    return np.array([c[0], c[1], math.atan2(f[1], f[0])], dtype=np.float64)


def pose_from_planar(p: np.ndarray, ref: Camera) -> Camera:
    """``ref`` turned about world z to yaw ``p[2]`` and moved to (``p[0]``, ``p[1]``); height, pitch, roll,
    intrinsics and size stay. ``pose_from_planar(planar_pose(c), c)`` is ``c``."""
    p = np.asarray(p, dtype=np.float64)
    ref_p = planar_pose(ref)
    if np.array_equal(p, ref_p):
        return ref
    d = float(p[2] - ref_p[2])
    c, s = math.cos(d), math.sin(d)
    rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    R = ref.R @ rz.T  # every camera axis turned by ``rz`` in the world
    centre = np.array([p[0], p[1], ref.position[2]], dtype=np.float64)
    return ref.with_pose(R, -R @ centre)


def start_offsets(n: int, cfg: RealRelocConfig) -> np.ndarray:
    """(n, 3) offsets (dx, dy, dyaw [rad]): distance uniform in ``offset_m`` along a uniform direction, yaw
    magnitude uniform in ``offset_deg`` with a random sign; seeded by ``cfg.seed``."""
    rng = np.random.default_rng(cfg.seed)
    dist = rng.uniform(cfg.offset_m[0], cfg.offset_m[1], n)
    ang = rng.uniform(0.0, 2.0 * math.pi, n)
    yaw = np.radians(rng.uniform(cfg.offset_deg[0], cfg.offset_deg[1], n)) * rng.choice([-1.0, 1.0], n)
    return np.stack([dist * np.cos(ang), dist * np.sin(ang), yaw], axis=1)


def planar_error(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Distance in the plane (m) and yaw difference wrapped to [0, 180] (deg) between two planar poses."""
    m = math.hypot(float(a[0] - b[0]), float(a[1] - b[1]))
    deg = abs(math.degrees((float(a[2] - b[2]) + math.pi) % (2.0 * math.pi) - math.pi))
    return m, deg


def fit_gain_offset(observed: np.ndarray, target: np.ndarray) -> np.ndarray:
    """``observed`` mapped by one gain and one offset per channel, fitted to ``target`` by least squares."""
    x = np.asarray(observed, dtype=np.float64)
    y = np.asarray(target, dtype=np.float64)
    if x.shape != y.shape:
        raise ValueError(f"observed {x.shape} and target {y.shape} differ in shape")
    out = np.empty_like(x)
    for ch in range(x.shape[-1]):
        xc, yc = x[..., ch], y[..., ch]
        var = float(((xc - xc.mean()) ** 2).mean())
        gain = float(((xc - xc.mean()) * (yc - yc.mean())).mean()) / var if var > 1e-12 else 0.0
        out[..., ch] = gain * xc + (yc.mean() - gain * xc.mean())
    return out


def _summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    pos = [r["position_m"] for r in rows]
    rot = [r["rotation_deg"] for r in rows]
    return {
        "median_position_m": float(np.median(pos)),
        "worst_position_m": float(max(pos)),
        "median_rotation_deg": float(np.median(rot)),
        "worst_rotation_deg": float(max(rot)),
        "per_frame": rows,
    }


def record_config(cfg: RealRelocConfig) -> dict[str, Any]:
    """The ``config`` of the record: ``cfg`` with the coarse and (if on) the fine search settings."""
    coarse = RelocConfig()
    fine = RelocConfig(xy_m=cfg.fine_xy_m, yaw_deg=cfg.fine_yaw_deg) if cfg.fine else None
    return {**asdict(cfg), "reloc": asdict(coarse), "reloc_fine": asdict(fine) if fine else None}


def _arm_summaries(rows: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    arms = {arm: _summary(rows[arm]) for arm in ARMS}
    near = [r for r in rows["control_no_offset"]
            if r["position_m"] <= ONE_STEP_M + 1e-9 and r["rotation_deg"] <= ONE_STEP_DEG + 1e-9]  # fmt: skip
    arms["control_no_offset"]["within_one_step_share"] = len(near) / len(rows["control_no_offset"])
    return arms


def run_real_reloc(
    frames: list[Frame],
    render: Callable[[Camera], np.ndarray],
    cfg: RealRelocConfig | None = None,
    should_stop: Callable[[], bool] | None = None,
    done: Mapping[str, Mapping[str, Any]] | None = None,
    on_frame: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """The three arms on ``frames`` (name, image, reference camera); ``render(camera)`` is the splat's RGB at a
    camera, the same size as the images. Returns the ``world2.real-reloc/1`` record.

    The frames run one after another. ``should_stop()`` (the stage's time budget) is asked before each frame that
    still has to run; once it answers yes no further frame starts. ``done`` is a checkpoint of an earlier run on
    the same frames and settings, ``{str(index): {"name": frame name, "rows": {arm: row}}}``: a frame found there
    under its own name is not searched again, its rows are taken as they are. ``on_frame(checkpoint)`` is called
    after each frame searched here with the checkpoint of every frame done so far, in that form, for the caller
    to write. The start offsets are drawn for all frames at once, as before, so a resumed run gives the record an
    uninterrupted run gives (``seconds`` aside).

    A record that covers every frame has status ``ok`` and ``n_done == n_frames``. One that does not (the budget
    stopped it) has status ``partial``, ``arms`` empty and both medians ``None`` (so the S4 gates read pending),
    and keeps what it measured under ``partial_arms`` (the arm summaries over the ``n_done`` frames done)."""
    cfg = cfg or RealRelocConfig()
    started = time.perf_counter()
    config = record_config(cfg)
    coarse = RelocConfig(**config["reloc"])
    fine = RelocConfig(**config["reloc_fine"]) if config["reloc_fine"] else None
    out: dict[str, Any] = {
        "schema": SCHEMA,
        "status": "ok",
        "n_frames": len(frames),
        "frames": [name for name, _, _ in frames],
        "config": config,
    }
    if len(frames) < max(cfg.min_frames, 1):
        out.update(status="too_few_frames", n_done=0, arms={}, median_position_m=None, median_rotation_deg=None)
        out["seconds"] = time.perf_counter() - started
        return out

    checkpoint: dict[str, Any] = {
        str(i): {"name": str(entry["name"]), "rows": {arm: dict(entry["rows"][arm]) for arm in ARMS}}
        for i, entry in (done or {}).items()
        if i.isdigit() and int(i) < len(frames) and entry.get("name") == frames[int(i)][0]
    }
    stopped = False
    for i, ((name, image, ref), off) in enumerate(zip(frames, start_offsets(len(frames), cfg), strict=True)):
        if str(i) in checkpoint or stopped:
            continue
        if should_stop is not None and should_stop():
            stopped = True
            continue
        ref_p = planar_pose(ref)
        rendered_ref = np.asarray(render(ref))

        def render_planar(p: np.ndarray, ref: Camera = ref) -> np.ndarray:
            return render(pose_from_planar(p, ref))

        frame_rows: dict[str, dict[str, Any]] = {}
        for arm in ARMS:
            observed = rendered_ref if arm == "control_rendered" else image
            if cfg.gain_offset:
                observed = fit_gain_offset(observed, rendered_ref)
            start = ref_p if arm == "control_no_offset" else ref_p + off
            pose, rec = relocalize(observed, start, render_planar, coarse)
            n_renders = int(rec["n_renders"])
            if fine is not None:
                pose, rec = relocalize(observed, pose, render_planar, fine)
                n_renders += int(rec["n_renders"])
            m, deg = planar_error(pose, ref_p)
            start_m, start_deg = planar_error(start, ref_p)
            frame_rows[arm] = {
                "name": name, "position_m": m, "rotation_deg": deg,
                "start_position_m": start_m, "start_rotation_deg": start_deg, "n_renders": n_renders,
            }  # fmt: skip
        checkpoint[str(i)] = {"name": name, "rows": frame_rows}
        if on_frame is not None:
            on_frame(checkpoint)

    order = sorted(checkpoint, key=int)
    rows = {arm: [checkpoint[i]["rows"][arm] for i in order] for arm in ARMS}
    out["n_done"] = len(order)
    if len(order) < len(frames):
        out.update(status="partial", arms={}, median_position_m=None, median_rotation_deg=None)
        out["partial_arms"] = _arm_summaries(rows) if order else {}
        out["seconds"] = time.perf_counter() - started
        return out
    arms = _arm_summaries(rows)
    out["arms"] = arms
    out["median_position_m"] = arms["real"]["median_position_m"]
    out["median_rotation_deg"] = arms["real"]["median_rotation_deg"]
    out["seconds"] = time.perf_counter() - started
    return out
