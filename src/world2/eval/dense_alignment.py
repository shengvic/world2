"""The committed dense depth-alignment profile and its runner (M3.depth_alignment; ADR-024, spec S1 §6.2).

`configs/validation/synthetic-dense.yaml` holds the protocol. `run_dense_alignment` reads it from the
repository and renders its views twice, once at the renderer's own default smoothing and once at the
profile's `renderer_eps2d`, scoring each view against the exact ray/box reference. Nothing here takes
a value that can change the profile: `check_overrides` refuses a stage config that names a profile key.
"""

from __future__ import annotations

import hashlib
import inspect
from collections.abc import Mapping
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from world2.common.camera import Camera
from world2.common.io import save_json

PROFILE_PATH = "configs/validation/synthetic-dense.yaml"
SCHEMA = "world2.dense_profile/1"
PROFILE_KEYS = (
    "schema", "name", "scene", "simroom", "remove_robots", "spacing", "textured", "renderer_eps2d", "views",
    "n_views", "depth_gate_m",
)  # fmt: skip
SIMROOM_KEYS = (
    "width",
    "depth",
    "height",
    "image_w",
    "image_h",
    "fov_x_deg",
    "n_ring",
    "n_corner",
    "objects",
    "layout",
)
VIEW_KEYS = ("pose", "camera_stride", "moved_objects")
MOVED_KEYS = ("id", "pos", "quat")

Moved = dict[int, tuple[np.ndarray, np.ndarray]]


@dataclass(frozen=True)
class DenseProfile:
    path: str  # repository-relative
    sha256: str  # of the committed file's bytes
    values: dict[str, Any]


def _keys(entry: Any, keys: tuple[str, ...], where: str) -> dict[str, Any]:
    if not isinstance(entry, dict):
        raise ValueError(f"{where}: expected a mapping")
    unknown, missing = sorted(set(entry) - set(keys)), [k for k in keys if k not in entry]
    if unknown or missing:
        raise ValueError(f"{where}: unknown keys {unknown}, missing keys {missing}")
    return entry


def load_profile(repo_root: Path, rel: str = PROFILE_PATH) -> DenseProfile:
    """The profile file at `repo_root/rel`, checked key by key, with the SHA-256 of its bytes."""
    if Path(rel).is_absolute() or ".." in Path(rel).parts:
        raise ValueError(f"profile path must be repository-relative: {rel}")
    raw = (Path(repo_root) / rel).read_bytes()
    values = _keys(yaml.safe_load(raw.decode("utf-8")), PROFILE_KEYS, rel)
    if values["schema"] != SCHEMA:
        raise ValueError(f"{rel}: schema must be {SCHEMA}")
    _keys(values["simroom"], SIMROOM_KEYS, f"{rel}: simroom")
    if not isinstance(values["views"], list) or not values["views"]:
        raise ValueError(f"{rel}: views must be a non-empty list")
    for i, group in enumerate(values["views"]):
        _keys(group, VIEW_KEYS, f"{rel}: views[{i}]")
        for j, moved in enumerate(group["moved_objects"]):
            _keys(moved, MOVED_KEYS, f"{rel}: views[{i}].moved_objects[{j}]")
    n = len(profile_views(values))
    if values["n_views"] != n:
        raise ValueError(f"{rel}: n_views is {values['n_views']} but the view groups give {n}")
    return DenseProfile(rel, hashlib.sha256(raw).hexdigest(), values)


def _spec(values: Mapping[str, Any]) -> Any:
    from world2.capture.synthetic import SimRoomSpec

    return SimRoomSpec(**values["simroom"])


def profile_views(values: Mapping[str, Any]) -> list[tuple[str, Camera, Moved]]:
    """(pose name, camera, moved objects) of every view, in the profile's order."""
    from world2.capture.synthetic import simroom_cameras

    cameras = simroom_cameras(_spec(values))
    views: list[tuple[str, Camera, Moved]] = []
    for group in values["views"]:
        moved = {
            int(m["id"]): (np.asarray(m["pos"], dtype=float), np.asarray(m["quat"], dtype=float))
            for m in group["moved_objects"]
        }
        views.extend((str(group["pose"]), cam, moved) for cam in cameras[:: int(group["camera_stride"])])
    return views


def profile_keys(values: Mapping[str, Any]) -> set[str]:
    """Every key the profile sets, nested ones included (the keys an override must not name)."""
    keys = set(values)
    keys |= set(values["simroom"])
    for group in values["views"]:
        keys |= set(group)
    return keys


def _leaves(cfg: Mapping[str, Any], prefix: str = "") -> list[str]:
    """Dotted keys of the leaves of `cfg` (an empty mapping counts as a leaf)."""
    out: list[str] = []
    for key, value in cfg.items():
        dotted = f"{prefix}{key}"
        out.extend(_leaves(value, f"{dotted}.") if isinstance(value, Mapping) and value else [dotted])
    return out


def check_overrides(cfg: Mapping[str, Any], keys: set[str]) -> None:
    """Raise if the stage config (scene metadata aside) names a profile key at any depth."""
    for dotted in _leaves({k: v for k, v in cfg.items() if k != "scene_meta"}):
        if any(segment in keys for segment in dotted.split(".")):
            raise ValueError(
                f"stage config names profile key {dotted!r}; the dense profile is read only from "
                f"{PROFILE_PATH} (ADR-024)"
            )


def _version(package: str) -> str | None:
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return None


def _default_eps2d() -> float:
    from world2.render.backend import get_renderer

    return float(inspect.signature(get_renderer).parameters["eps2d"].default)


def _score(
    assets: Any, views: list[tuple[str, Camera, Moved]], program: Any, renderer: Any, eps2d: float, gate_m: float
) -> dict[str, Any]:
    from world2.eval.render_alignment import alignment_metrics, reference_frame
    from world2.render.compositor import compose

    per_view: list[dict[str, Any]] = []
    for pose, cam, moved in views:
        frame = compose(assets, moved, None, cam, renderer, modes=("depth", "seg"))
        assert frame.depth is not None and frame.seg is not None
        depth, seg = reference_frame(program, cam, moved)
        row = alignment_metrics(frame.depth, frame.seg, depth, seg)
        median = row["median_depth_error_m"]
        per_view.append({"pose": pose, "camera": cam.name, **row, "pass": median is not None and median < gate_m})
    medians = [v["median_depth_error_m"] for v in per_view]
    ious = [iou for v in per_view for iou in v["object_iou"].values()]
    return {
        "eps2d": eps2d,
        "pass_views": sum(1 for v in per_view if v["pass"]),
        # a view with no finite median leaves the worst undefined: the gate reads it as missing (pending)
        "worst_view_median_m": max(medians) if medians and all(m is not None for m in medians) else None,
        "min_object_iou": min(ious) if ious else None,
        "per_view": per_view,
    }


def run_dense_alignment(
    out: Path, repo_root: Path, overrides: list[str] | None = None, renderer_kind: str = "auto"
) -> dict[str, Any]:
    """Render the committed profile at the default and the profile smoothing; write `out/metrics.json`.

    `overrides` records the stage-config keys that differed from the committed configuration; the
    acceptance report counts the run only when it is empty. `renderer_kind` picks the backend
    (auto: gsplat when available, else the CPU renderer) and is not a profile value.
    """
    from world2.capture.synthetic import simroom_program
    from world2.kaggle.artifacts import git_commit
    from world2.render.backend import GsplatRenderer, get_renderer
    from world2.render.compositor import SceneAssets

    profile = load_profile(repo_root)
    values = profile.values
    program = simroom_program(_spec(values))
    if values["remove_robots"]:
        program.robots = []
    views = profile_views(values)
    default_eps, dense_eps = _default_eps2d(), float(values["renderer_eps2d"])
    renderers = {
        "default": get_renderer(renderer_kind, eps2d=default_eps),
        "dense": get_renderer(renderer_kind, eps2d=dense_eps),
    }
    on_gpu = isinstance(renderers["dense"], GsplatRenderer)
    assets = SceneAssets.from_program(program, spacing=float(values["spacing"]), textured=bool(values["textured"]))
    if on_gpu:
        assets = assets.to("cuda")
    gate_m = float(values["depth_gate_m"])
    metrics: dict[str, Any] = {
        "profile": {"path": profile.path, "sha256": profile.sha256, "values": values},
        "overrides": list(overrides or []),
        "commit": git_commit(),
        "renderer": {"class": type(renderers["dense"]).__name__, "kind": renderer_kind},
        "device": "cuda" if on_gpu else "cpu",
        "versions": {name: _version(name) for name in ("torch", "numpy", "gsplat")},
        "n_views": len(views),
    }
    for block, eps in (("default", default_eps), ("dense", dense_eps)):
        metrics[block] = _score(assets, views, program, renderers[block], eps, gate_m)
    if on_gpu:
        import torch

        metrics["gpu"] = torch.cuda.get_device_name(0)
    Path(out).mkdir(parents=True, exist_ok=True)
    save_json(Path(out) / "metrics.json", metrics)
    return metrics
