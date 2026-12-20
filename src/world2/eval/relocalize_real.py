"""Re-localisation on real photos (S4 §6.7). Search a planar start against a held-out image
with a splat map, using depth matches (ADR-059) or the original photometric grid (ADR-014).

Three arms run on the same frames and the same start offsets:

* ``real`` — the real image, the start is the reference moved 0.10–0.25 m and 5–12° in the plane;
* ``control_rendered`` — the render at the reference instead of the real image, same start (the search itself);
* ``control_no_offset`` — the real image, the start is the reference (how far the real image pulls the pose).

The renderer is passed in, so this module imports no GPU stack; the stage ``reloc_real`` supplies the splat.

The stage resumes from ``real-reloc.progress.json`` only when the checkpoint was made on the same inputs: its key
(:func:`progress_key`) holds a SHA-256 of every observed image and camera exactly as the search receives them, of the
proxy's ``splats.pt`` and ``scene_program.json``, and the settings that shape them (:func:`checkpoint_problem` says
why a checkpoint is not used)."""

from __future__ import annotations

import hashlib
import json
import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from world2.common.camera import Camera
from world2.common.io import check_valid_pixels
from world2.eval.depth_matches import DepthSearch, features, propose
from world2.eval.gates import sha256_file
from world2.eval.relocalize import RelocConfig, photometric_score, relocalize

if TYPE_CHECKING:
    from world2.render.backend import RenderOutput

SCHEMA = "world2.real-reloc/1"
PROGRESS_SCHEMA = "world2.real-reloc-progress/2"
LEGACY_PROGRESS_SCHEMAS = ("world2.real-reloc-progress/1",)  # keyed on frame names and settings, not on inputs
RECON_KEYS = ("downscale", "max_image_side")  # the recon settings that pick and scale the held-out images
SOURCE_MANIFEST = "recon manifest"
SOURCE_REPOSITORY = "repository config (producing artifact not found)"
RENDERER_KEYS = ("eps2d", "near", "packed")  # renderer attributes that change the rendered image
ROW_NUMBERS = ("position_m", "rotation_deg", "start_position_m", "start_rotation_deg")
ARMS = ("real", "control_rendered", "control_no_offset")
ONE_STEP_M, ONE_STEP_DEG = 0.1, 5.0  # the resolution of the default search (a third of 0.3 m / 15°)

Frame = tuple[str, np.ndarray, Camera]
DEPTH_SEARCH = DepthSearch()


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
    search: str = "grid"


def validation_indices(n: int, max_frames: int, *, exclude_evenly_spaced: int = 0) -> list[int]:
    """Apply the original evenly spaced draw to the remaining validation frames.

    Excluding the size of a previous draw reserves a disjoint check on the same split.
    Indices in both records refer to the original split.
    """
    if type(exclude_evenly_spaced) is not int or exclude_evenly_spaced < 0:
        raise ValueError("exclude_evenly_spaced must be a non-negative frame count")

    def draw(pool: list[int], count: int) -> list[int]:
        if 0 < count < len(pool):
            return [pool[int(i)] for i in np.linspace(0, len(pool) - 1, count).round()]
        return pool

    pool = list(range(n))
    if exclude_evenly_spaced:
        excluded = set(draw(pool, exclude_evenly_spaced))
        pool = [i for i in pool if i not in excluded]
    return draw(pool, max_frames)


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


def fit_gain_offset(observed: np.ndarray, target: np.ndarray, *, valid: np.ndarray | None = None) -> np.ndarray:
    """``observed`` mapped by one gain and one offset per channel, fitted to ``target`` by least squares."""
    x = np.asarray(observed, dtype=np.float64)
    y = np.asarray(target, dtype=np.float64)
    if x.shape != y.shape:
        raise ValueError(f"observed {x.shape} and target {y.shape} differ in shape")
    if valid is not None:
        check_valid_pixels(valid, x.shape[:2])
        corrected = np.zeros_like(x)
        corrected[valid] = fit_gain_offset(x[valid], y[valid])
        return corrected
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
    """Record only active settings. Keep the original grid checkpoint key compatible."""
    settings = asdict(cfg)
    if cfg.search == "sift_depth":
        if cfg.gain_offset:
            raise ValueError("sift_depth cannot use gain_offset fitted to the reference render")
        for k in ("fine", "fine_xy_m", "fine_yaw_deg"):
            del settings[k]
        return {**settings, "sift_depth": asdict(DEPTH_SEARCH)}
    if cfg.search != "grid":
        raise ValueError(f"unknown real-photo search {cfg.search!r}")
    del settings["search"]
    coarse = RelocConfig()
    fine = RelocConfig(xy_m=cfg.fine_xy_m, yaw_deg=cfg.fine_yaw_deg) if cfg.fine else None
    return {**settings, "reloc": asdict(coarse), "reloc_fine": asdict(fine) if fine else None}


def _rgb(view: np.ndarray | RenderOutput) -> np.ndarray:
    return view if isinstance(view, np.ndarray) else np.clip(view.rgb, 0.0, 1.0)


def localize_depth(
    observed: np.ndarray,
    start: Camera,
    render: Callable[[Camera], np.ndarray | RenderOutput],
    *,
    valid: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Refit correspondences after each accepted move. Score a fresh render against the observation.

    Only the starting camera is supplied, even when the observation itself is a rendered control.
    The start remains a valid answer if matches run out or an update fails verification.
    """
    cfg = DEPTH_SEARCH
    origin = planar_pose(start)
    shift = np.zeros(3)
    renders, accepted, retries = 0, 0, 0
    trace: list[dict[str, int]] = []

    def draw(cam: Camera) -> RenderOutput:
        nonlocal renders
        view = render(cam)
        if isinstance(view, np.ndarray):
            raise ValueError("sift_depth requires a map render with RGB, depth and alpha")
        renders += 1
        return view

    current = draw(start)
    initial = score = photometric_score(observed, _rgb(current), valid=valid)
    target = features(observed, cfg, valid)

    def fit(at: np.ndarray, view: RenderOutput) -> tuple[float, np.ndarray, RenderOutput] | None:
        assert target is not None
        proposal, pairs, inliers = propose(pose_from_planar(origin + at, start), view, target, at, cfg)
        trace.append({"matches": pairs, "inliers": inliers})
        if proposal is None:
            return None
        proposed_view = draw(pose_from_planar(origin + proposal, start))
        new_score = photometric_score(observed, _rgb(proposed_view), valid=valid)
        return new_score, proposal, proposed_view

    def needs_retry(first: tuple[float, np.ndarray, RenderOutput] | None) -> bool:
        if first is None:
            return True
        cost, proposal, _ = first
        if cost == 0.0 or cost >= initial * (1 - cfg.min_gain):
            return False
        # A good yaw correction can hide almost no translation. A large translation
        # can also fit the wrong surface when only a few matches agree. For either
        # ambiguity, let the original solution compete with independent map views.
        travel = float(np.linalg.norm(proposal[:2]))
        return (
            2 * trace[0]["inliers"] < trace[0]["matches"]
            or travel < cfg.retry_near_fraction * cfg.xy_m
            or travel >= cfg.xy_m
            or math.isclose(travel, cfg.xy_m)
        )

    for step in range(cfg.iterations):
        if target is None or score == 0.0:
            break
        best = fit(shift, current)
        if step == 0 and trace[0]["matches"] and needs_retry(best):
            # A nearby map view can reveal additional matches. Only a verified fit can move
            # the camera. Every fit uses the same bounds relative to the original start.
            d = cfg.retry_xy_m
            for dx, dy in ((d, 0.0), (-d, 0.0), (0.0, d), (0.0, -d)):
                retries += 1
                probe = np.array([dx, dy, 0.0])
                trial = fit(probe, draw(pose_from_planar(origin + probe, start)))
                if trial is not None and (best is None or trial[0] < best[0]):
                    best = trial
        if best is None or not best[0] < score * (1 - cfg.min_gain):
            break
        score, shift, current = best
        accepted += 1
    return origin + shift, {
        "n_renders": renders,
        "accepted": accepted,
        "retries": retries,
        "initial_score": initial,
        "final_score": score,
        "trace": trace,
    }


def _arm_summaries(rows: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    arms = {arm: _summary(rows[arm]) for arm in ARMS}
    near = [r for r in rows["control_no_offset"]
            if r["position_m"] <= ONE_STEP_M + 1e-9 and r["rotation_deg"] <= ONE_STEP_DEG + 1e-9]  # fmt: skip
    arms["control_no_offset"]["within_one_step_share"] = len(near) / len(rows["control_no_offset"])
    return arms


def run_real_reloc(
    frames: list[Frame],
    render: Callable[[Camera], np.ndarray | RenderOutput],
    cfg: RealRelocConfig | None = None,
    should_stop: Callable[[], bool] | None = None,
    done: Mapping[str, Mapping[str, Any]] | None = None,
    on_frame: Callable[[dict[str, Any]], None] | None = None,
    *,
    validity: Mapping[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """The three arms on ``frames`` (name, image, reference camera). The render is the same size as the
    image. The grid also accepts RGB alone. Returns the ``world2.real-reloc/1`` record.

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
    coarse = RelocConfig(**config["reloc"]) if config.get("reloc") else None
    fine = RelocConfig(**config["reloc_fine"]) if config.get("reloc_fine") else None
    out: dict[str, Any] = {
        "schema": SCHEMA,
        "status": "ok",
        "n_frames": len(frames),
        "frames": [name for name, _, _ in frames],
        "config": config,
    }
    if validity is not None:
        if len(validity) != len(frames) or set(validity) != set(out["frames"]):
            raise ValueError("Expected exactly one validity mask per frame")
        for name, image, _ in frames:
            check_valid_pixels(validity[name], image.shape[:2])
        out["valid_pixels"] = {key: int(mask.sum()) for key, mask in validity.items()}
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
        valid = None if validity is None else validity[name]
        ref_p = planar_pose(ref)
        rendered_ref = _rgb(render(ref))

        def render_planar(p: np.ndarray, ref: Camera = ref) -> np.ndarray:
            return _rgb(render(pose_from_planar(p, ref)))

        frame_rows: dict[str, dict[str, Any]] = {}
        for arm in ARMS:
            observed = rendered_ref if arm == "control_rendered" else image
            if cfg.gain_offset:
                observed = (
                    fit_gain_offset(observed, rendered_ref)
                    if valid is None
                    else fit_gain_offset(observed, rendered_ref, valid=valid)
                )
            start = ref_p if arm == "control_no_offset" else ref_p + off
            if cfg.search == "sift_depth":
                pose, rec = localize_depth(observed, pose_from_planar(start, ref), render, valid=valid)
                n_renders = int(rec["n_renders"])
            else:
                pose, rec = relocalize(observed, start, render_planar, coarse, valid=valid)
                n_renders = int(rec["n_renders"])
                if fine is not None:
                    pose, rec = relocalize(observed, pose, render_planar, fine, valid=valid)
                    n_renders += int(rec["n_renders"])
            m, deg = planar_error(pose, ref_p)
            start_m, start_deg = planar_error(start, ref_p)
            frame_rows[arm] = {
                "name": name, "position_m": m, "rotation_deg": deg,
                "start_position_m": start_m, "start_rotation_deg": start_deg, "n_renders": n_renders,
            }  # fmt: skip
            if valid is not None:
                frame_rows[arm]["n_valid_pixels"] = rec.get("n_valid_pixels", int(valid.sum()))
            if cfg.search == "sift_depth":
                frame_rows[arm]["alignment"] = {k: v for k, v in rec.items() if k != "n_renders"}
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


# --- resume integrity: what a checkpoint was made on --------------------------------------------------------------


def array_sha256(a: np.ndarray) -> str:
    """SHA-256 over an array's dtype, shape and C-order bytes."""
    arr = np.ascontiguousarray(a)
    digest = hashlib.sha256(f"{arr.dtype.str}|{arr.shape}|".encode())
    digest.update(arr.tobytes())
    return digest.hexdigest()


def camera_sha256(cam: Camera) -> str:
    """SHA-256 over a camera exactly as used: name, size, ``fx fy cx cy``, ``R`` and ``t`` (as float64)."""
    digest = hashlib.sha256(f"{cam.name}|{int(cam.w)}|{int(cam.h)}|".encode())
    digest.update(np.asarray([cam.fx, cam.fy, cam.cx, cam.cy], dtype=np.float64).tobytes())
    digest.update(np.ascontiguousarray(cam.R, dtype=np.float64).tobytes())
    digest.update(np.ascontiguousarray(cam.t, dtype=np.float64).tobytes())
    return digest.hexdigest()


def frame_fingerprint(name: str, image: np.ndarray, cam: Camera) -> dict[str, Any]:
    """One frame as the search receives it: the observed image (dtype, shape and bytes) and the camera (after the
    world transform and the image scale). Hashes, dtype and shape only: no pixel value."""
    arr = np.asarray(image)
    return {
        "name": str(name),
        "image_sha256": array_sha256(arr),
        "image_dtype": arr.dtype.str,
        "image_shape": [int(s) for s in arr.shape],
        "camera_sha256": camera_sha256(cam),
    }


def input_fingerprint(frames: Sequence[Frame], splats: Path, program: Path) -> dict[str, Any]:
    """What a run reads: each frame (:func:`frame_fingerprint`), and the SHA-256 of the proxy's ``splats.pt`` and
    ``scene_program.json`` (its ``world_T_recon`` moves the reference poses)."""
    return {
        "splats_sha256": sha256_file(Path(splats)),
        "scene_program_sha256": sha256_file(Path(program)),
        "frames": [frame_fingerprint(name, image, cam) for name, image, cam in frames],
    }


def renderer_settings(renderer: Any) -> dict[str, Any]:
    """The renderer's attributes that change the rendered image (``RENDERER_KEYS``), those it has."""
    out: dict[str, Any] = {}
    for k in RENDERER_KEYS:
        v = getattr(renderer, k, None)
        if isinstance(v, bool | int | float | str):
            out[k] = v
    return out


def _recon_values(cfg: Any, defaults: Mapping[str, Any]) -> dict[str, Any] | None:
    """``downscale`` and ``max_image_side`` of a recon config (``defaults`` where the config leaves one out, as
    ``ReconConfig`` fills it); ``None`` when the config is not a mapping or a value is not usable."""
    if not isinstance(cfg, Mapping):
        return None
    ds = cfg.get("downscale", defaults.get("downscale"))
    side = cfg.get("max_image_side", defaults.get("max_image_side"))
    if isinstance(ds, bool) or not isinstance(ds, int | float) or not math.isfinite(ds) or ds <= 0:
        return None
    if side is not None and (isinstance(side, bool) or not isinstance(side, int | float) or side != int(side)):
        return None
    return {"downscale": float(ds), "max_image_side": None if side is None else int(side)}


def effective_recon_settings(
    manifest: Mapping[str, Any] | None,
    repository: Mapping[str, Any],
    defaults: Mapping[str, Any],
    proxy_manifest: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """The recon settings that pick and scale the held-out images (``RECON_KEYS``), and the warnings to log.

    Read from the producing recon run's ``manifest`` (its ``config`` is the config the recon stage ran with) when
    one is given and states them (``source`` ``recon manifest``, with its ``commit`` and ``status``); otherwise from
    the ``repository`` config, with a warning. When both are read and differ, ``repository`` and
    ``differs_from_repository`` record it. When the proxy's manifest names a recon input of another commit than
    ``manifest``, ``proxy_recon_commit`` records it (the recon found may not be the one the splat came from)."""
    warnings: list[str] = []
    repo = _recon_values(repository, defaults)
    if repo is None:
        raise ValueError("the repository's recon config has no usable downscale / max_image_side")
    used = _recon_values(manifest.get("config"), defaults) if manifest is not None else None
    if manifest is None or used is None:
        source = SOURCE_REPOSITORY if manifest is None else "repository config (recon manifest states no settings)"
        warnings.append(
            f"no producing recon artifact states its settings; the held-out split and image scale follow the "
            f"{source}: downscale {repo['downscale']}, max_image_side {repo['max_image_side']}"
        )
        return {**repo, "source": source}, warnings
    out: dict[str, Any] = {**used, "source": SOURCE_MANIFEST}
    out["recon_commit"] = manifest.get("commit")
    out["recon_status"] = manifest.get("status")
    differ = [k for k in RECON_KEYS if used[k] != repo[k]]
    if differ:
        out["repository"] = repo
        out["differs_from_repository"] = differ
        warnings.append(
            f"the recon run used {', '.join(f'{k} {used[k]}' for k in differ)}; the repository config says "
            f"{', '.join(f'{k} {repo[k]}' for k in differ)}; the recon run's settings are used"
        )
    inputs = (proxy_manifest or {}).get("inputs")
    inputs = inputs if isinstance(inputs, list) else []
    proxy_recon = next((i for i in inputs if isinstance(i, Mapping) and i.get("stage") == "recon"), None)
    if proxy_recon is not None and proxy_recon.get("commit") != manifest.get("commit"):
        out["proxy_recon_commit"] = proxy_recon.get("commit")
        warnings.append(
            f"the proxy was made from a recon of commit {proxy_recon.get('commit')}, the recon manifest found is of "
            f"commit {manifest.get('commit')}"
        )
    return out, warnings


def progress_key(
    scene: str,
    renderer: Mapping[str, Any],
    config: Mapping[str, Any],
    settings: Mapping[str, Any],
    inputs: Mapping[str, Any],
) -> dict[str, Any]:
    """The key of ``real-reloc.progress.json`` (``world2.real-reloc-progress/2``), as JSON reads it back: the scene,
    the renderer (``kind`` and :func:`renderer_settings`), the record ``config`` (:func:`record_config`), the
    effective ``settings`` (recon settings, ``max_frames``, ``n_held_out``, ``frame_indices``), the frame names and
    the :func:`input_fingerprint`. A checkpoint is used only under an equal key."""
    key = {
        "schema": PROGRESS_SCHEMA,
        "scene": scene,
        "renderer": dict(renderer),
        "config": dict(config),
        "settings": dict(settings),
        "frames": [str(f["name"]) for f in inputs["frames"]],
        "inputs": dict(inputs),
    }
    return dict(json.loads(json.dumps(key)))


def _label(v: Any) -> str:
    return str(v)[:60]


def key_differences(prev: Any, key: Any, path: str = "") -> list[str]:
    """The fields (dotted paths, in ``key``'s order) where ``prev`` differs from ``key``; names, never values."""
    if isinstance(key, Mapping):
        if not isinstance(prev, Mapping):
            return [path or "key"]
        out: list[str] = []
        for k in key:
            p = f"{path}.{k}" if path else str(k)
            out += [f"{p} (missing)"] if k not in prev else key_differences(prev[k], key[k], p)
        out += [f"{path + '.' if path else ''}{_label(k)} (unexpected)" for k in prev if k not in key]
        return out
    if isinstance(key, list):
        if not isinstance(prev, list):
            return [path]
        if len(prev) != len(key):
            return [f"{path} (length {len(prev)}, now {len(key)})"]
        out = []
        for i, (a, b) in enumerate(zip(prev, key, strict=True)):
            name = b.get("name") if isinstance(b, Mapping) else None
            out += key_differences(a, b, f"{path}[{i}: {name}]" if isinstance(name, str) else f"{path}[{i}]")
        return out
    same = prev == key and isinstance(prev, bool) == isinstance(key, bool)
    return [] if same else [path]


def _row_problem(row: Any, name: str) -> str | None:
    if not isinstance(row, Mapping):
        return "not an object"
    if row.get("name") != name:
        return "names another frame"
    for k in ROW_NUMBERS:
        v = row.get(k)
        if isinstance(v, bool) or not isinstance(v, int | float) or not math.isfinite(v) or v < 0:
            return f"{k} is not a non-negative number"
    n = row.get("n_renders")
    if isinstance(n, bool) or not isinstance(n, int) or n < 0:
        return "n_renders is not a non-negative integer"
    return None


def frames_problem(frames: Any, names: Sequence[str]) -> str | None:
    """Why a checkpoint's ``frames`` block is not what :func:`run_real_reloc` reads (``{str(index): {"name": frame
    name, "rows": {arm: row}}}`` over ``names``), or ``None``."""
    if not isinstance(frames, Mapping):
        return "not an object"
    for k, entry in frames.items():
        if not (isinstance(k, str) and k.isascii() and k.isdigit() and k == str(int(k)) and int(k) < len(names)):
            return f"entry {_label(k)!r} is not a frame index"
        if not isinstance(entry, Mapping) or entry.get("name") != names[int(k)]:
            return f"entry {k} is not frame {names[int(k)]}"
        rows = entry.get("rows")
        if not isinstance(rows, Mapping):
            return f"entry {k} has no rows"
        for arm in ARMS:
            problem = _row_problem(rows.get(arm), names[int(k)])
            if problem is not None:
                return f"entry {k}, arm {arm}: {problem}"
    return None


def checkpoint_problem(prev: Any, key: Mapping[str, Any]) -> str | None:
    """Why the checkpoint ``prev`` (a parsed ``real-reloc.progress.json``) may not be resumed under ``key``
    (:func:`progress_key`), or ``None`` when it may: not an object, no key, a legacy or unknown schema, the first
    fields whose value differs (inputs or settings), or a malformed ``frames`` block. Names fields, never values."""
    if not isinstance(prev, Mapping):
        return "not a checkpoint (no JSON object)"
    pk = prev.get("key")
    if not isinstance(pk, Mapping):
        return "no key"
    schema = pk.get("schema")
    if schema != key["schema"]:
        if schema in LEGACY_PROGRESS_SCHEMAS:
            return f"legacy schema {schema}: its key holds no input fingerprint"
        return f"schema {_label(schema)!r}, not {key['schema']}"
    diff = key_differences(pk, key)
    if diff:
        more = f" (and {len(diff) - 3} more)" if len(diff) > 3 else ""
        return "made on other inputs or settings: " + ", ".join(diff[:3]) + more
    problem = frames_problem(prev.get("frames"), key["frames"])
    return f"malformed frames block: {problem}" if problem is not None else None


def load_checkpoint(path: Path, key: Mapping[str, Any]) -> tuple[dict[str, Any], str | None]:
    """The ``frames`` of the checkpoint at ``path`` and ``None`` when it may be resumed under ``key``; otherwise
    ``{}`` and why not (:func:`checkpoint_problem`; an unreadable file too). Reads only."""
    try:
        prev = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        return {}, f"unreadable ({type(e).__name__})"
    problem = checkpoint_problem(prev, key)
    return (dict(prev["frames"]), None) if problem is None else ({}, problem)
