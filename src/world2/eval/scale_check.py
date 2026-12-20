"""Private S6 measurements. The tape enters only after the height-based similarity is fixed."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from world2.capture.registration import MIN_ANGLE_DEG, spread_result
from world2.capture.views import Group, capture_views, read_masked_frame
from world2.common.camera import Camera, load_cameras
from world2.common.io import finite_report, load_json, sha256_file
from world2.proxy.metric_scale import metric_scale_height


def _number(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


@dataclass(frozen=True)
class HeightScale:
    camera_height_m: float
    reconstruction_height: float

    @property
    def metres_per_unit(self) -> float:
        if not all(_number(v) and v > 0 for v in (self.camera_height_m, self.reconstruction_height)):
            raise ValueError("A measured height and a positive reconstructed height are required.")
        return self.camera_height_m / self.reconstruction_height


def height_alignment(
    cameras: list[Camera], points: np.ndarray, camera_height_m: float
) -> tuple[np.ndarray, HeightScale]:
    """Sparse rehearsal equivalent of proxy floor alignment. Independent of all tape values and pixel marks."""
    from world2.proxy.planes import fit_floor, floor_alignment

    positions = np.stack([c.position for c in cameras])
    up = np.mean([c.up for c in cameras], axis=0)
    plane = fit_floor(points, up, above=positions, support=points)
    floor = floor_alignment(plane)
    heights = {c.name: float(floor[2, :3] @ c.position + floor[2, 3]) for c in cameras}
    evidence = HeightScale(camera_height_m, metric_scale_height(heights, None, None))
    return np.diag([evidence.metres_per_unit] * 3 + [1.0]) @ floor, evidence


@dataclass(frozen=True)
class Mark:
    frame: str
    xy: tuple[float, float]
    group: Group


@dataclass(frozen=True)
class LengthObservation:
    name: str
    metres: float | None
    a: tuple[Mark, ...]
    b: tuple[Mark, ...]
    scale: HeightScale | None
    unit: str | None = "m"


@dataclass(frozen=True)
class ScaleResult:
    observation: LengthObservation
    status: str
    reason: str
    estimated_m: float | None = None
    scale_error: float | None = None


def _triangulate(marks: tuple[Mark, ...], cameras: dict[str, Camera], metres_per_unit: float) -> np.ndarray:
    """Least squares intersection of calibrated rays, followed by cheirality and reprojection checks."""
    if len({m.group for m in marks}) < 2:
        raise ValueError("Mark each endpoint from at least two different panorama centres.")
    directions, centres = [], []
    for mark in marks:
        camera = cameras.get(mark.frame)
        if camera is None or camera.name + ".jpg" != mark.frame:
            raise ValueError("A marked frame has no registered camera.")
        if (
            not np.isfinite(camera.viewmat).all()
            or not np.isfinite(camera.K).all()
            or min(camera.fx, camera.fy) <= 0
            or not np.allclose(camera.R.T @ camera.R, np.eye(3), atol=1e-7)
            or np.linalg.det(camera.R) <= 0
        ):
            raise ValueError("Invalid registered pose or calibration.")
        xy = np.asarray(mark.xy, dtype=float)
        if xy.shape != (2,) or not camera.in_image(xy[None])[0]:
            raise ValueError("Marks must lie inside the original camera frame.")
        ray = camera.R.T @ np.linalg.solve(camera.K, np.r_[xy, 1.0])
        directions.append(ray / np.linalg.norm(ray))
        centres.append(camera.position)
    d = np.stack(directions)
    c = np.stack(centres)
    if not any(
        a.group != b.group
        and np.linalg.norm(c[i] - c[j]) * metres_per_unit > 0.02 + 1e-12
        and abs(d[i] @ d[j]) <= math.cos(math.radians(MIN_ANGLE_DEG))
        for i, a in enumerate(marks)
        for j, b in enumerate(marks[:i])
    ):
        raise ValueError("The endpoint has insufficient translation or parallax.")
    normal = np.eye(3) - d[:, :, None] * d[:, None, :]
    point = np.linalg.solve(normal.sum(axis=0), (normal @ c[:, :, None]).sum(axis=0)[:, 0])
    for mark in marks:
        projected, depth = cameras[mark.frame].project(point[None])
        error = float(np.linalg.norm(projected[0] - mark.xy))
        if depth[0] <= 0 or not np.isfinite(error) or error > 2:
            raise ValueError("Endpoint behind a camera or more than 2 px from a mark.")
    return point


def check_length(observation: LengthObservation, cameras: dict[str, Camera], world_T_recon: np.ndarray) -> ScaleResult:
    """Measure the frozen reconstruction. Invalid evidence stays pending, including missing units or scale."""
    ref = observation.metres
    if observation.unit != "m" or ref is None or not _number(ref) or ref <= 0:
        return ScaleResult(observation, "pending", "Record an independent positive reference in metres.")
    if observation.scale is None:
        return ScaleResult(observation, "pending", "Missing measured camera height or floor alignment.")
    try:
        transform = np.asarray(world_T_recon, dtype=np.float64)
        if transform.shape != (4, 4) or not np.isfinite(transform).all() or not np.allclose(transform[3], [0, 0, 0, 1]):
            raise ValueError("Invalid world transform.")
        rot = transform[:3, :3] / observation.scale.metres_per_unit
        if not np.allclose(rot.T @ rot, np.eye(3), atol=1e-7) or np.linalg.det(rot) <= 0:
            raise ValueError("Transform disagrees with the measured camera height.")
        if len({m.group[0] for m in (*observation.a, *observation.b)}) != 1:
            raise ValueError("Use marks from one verified export.")
        xyz = np.stack(
            [
                _triangulate(endpoint, cameras, observation.scale.metres_per_unit)
                for endpoint in (observation.a, observation.b)
            ]
        )
        a, b = xyz @ transform[:3, :3].T + transform[:3, 3]
        estimate = float(np.linalg.norm(a - b))
        if not np.isfinite(estimate) or estimate <= 0:
            raise ValueError("The two endpoints do not define a finite positive length.")
    except (ValueError, np.linalg.LinAlgError) as exc:
        return ScaleResult(observation, "pending", str(exc))
    error = abs(estimate - ref) / ref
    status = "pass" if error <= 0.10 + 1e-12 else "miss"
    return ScaleResult(observation, status, "Held-out length compared with tape.", estimate, error)


def check_capture_length(
    capture: Path, record: dict[str, Any], world_T_recon: np.ndarray, scale: HeightScale | None
) -> ScaleResult:
    """Bind a private S6 §6.1 record to verified source IDs, support, actual mask pixels and solved cameras."""
    manifest = load_json(capture / "manifest.json")
    diagnostics = manifest.get("diagnostics", {})
    registration = diagnostics.get("registration", {})
    index = capture_views(capture, projection="equirectangular")
    assert index is not None
    if manifest.get("status") != "done" or index.source.export_sha256 != registration.get("export_sha256"):
        raise ValueError("Missing matching capture and registration evidence.")
    for name in ("cameras.json", "views.json"):
        if sha256_file(capture / name) != diagnostics.get("spherical_files", {}).get(name):
            raise ValueError("The solved capture has changed since registration.")
    cameras = {c.name + ".jpg": c for c in load_cameras(capture / "cameras.json")}

    def marks(key: str) -> tuple[Mark, ...]:
        out = []
        for m in record.get(key) or []:
            name = m["frame"]
            x, y = m["xy"]
            if not _number(x) or not _number(y) or name not in cameras or name not in index.frames:
                raise ValueError("Invalid endpoint observation.")
            group = index.group(name)
            if group[1] not in registration["solved_ids"]:
                raise ValueError("A marked panorama lacks translated support.")
            if not cameras[name].in_image(np.array([[x, y]]))[0]:
                raise ValueError("A mark is outside the frame.")
            _, valid = read_masked_frame(capture / "frames", index, name)
            if not valid[int(y), int(x)]:
                raise ValueError("A mark is masked.")
            out.append(Mark(name, (x, y), group))
        return tuple(out)

    value = record.get("metres")
    name = str(record.get("name", ""))
    ref = float(value) if value is not None and _number(value) else None
    unit = record.get("unit", "m" if ref is not None else None)
    try:
        observation = LengthObservation(name, ref, marks("a"), marks("b"), scale, unit)
    except (KeyError, ValueError, TypeError):
        return ScaleResult(
            LengthObservation(name, ref, (), (), scale, unit),
            "pending",
            "Check the endpoint marks, camera support and valid pixels.",
        )
    return check_length(observation, cameras, world_T_recon)


@dataclass(frozen=True)
class Opening:
    name: str
    estimated_m: float | None = None
    taped_m: float | None = None
    uncertainty_m: float | None = None
    required_m: float | None = None
    edges_visible: bool | None = None
    pose_verified: bool | None = None
    grid_verified: bool | None = None
    route_found: bool | None = None


@dataclass(frozen=True)
class OpeningResult:
    opening: Opening
    status: str
    reason: str
    absolute_error_m: float | None = None
    lower_bound_m: float | None = None
    physical_clearance: bool = False


def check_opening(opening: Opening, length: ScaleResult, *, poses_supported: bool = True) -> OpeningResult:
    """Apply only to a simulated route. Required width must reflect the actual grid and inflation."""
    model, tape = opening.estimated_m, opening.taped_m
    if model is None or tape is None or not all(_number(x) and x > 0 for x in (model, tape)):
        return OpeningResult(opening, "unresolved", "Missing an independent width comparison.")
    error = abs(model - tape)
    margin, required = opening.uncertainty_m, opening.required_m
    if (
        margin is None
        or not _number(margin)
        or margin < 0
        or required is None
        or not _number(required)
        or required <= 0
    ):
        return OpeningResult(opening, "unresolved", "Missing uncertainty or effective required width.", error)
    lower = min(model, tape) - margin
    if length.status != "pass":
        reason = "The independent length check is unresolved or missed."
    elif not poses_supported:
        reason = "The independent fallback lacks verified multi-view spread."
    elif error > 0.02 + 1e-12:
        reason = "Absolute opening width error exceeds 2 cm."
    elif not all(
        v is True for v in (opening.edges_visible, opening.pose_verified, opening.grid_verified, opening.route_found)
    ):
        reason = "Verify both edges, camera pose, grid alignment and the actual simulated route."
    elif lower <= required + 1e-12:
        reason = "The conservative lower bound does not clear the effective required width."
    else:
        return OpeningResult(opening, "supported", "Evidence supports this simulated route only.", error, lower)
    return OpeningResult(opening, "unresolved", reason, error, lower)


def scene_measurements(capture: Path, proxy: Path | None, config: dict[str, Any]) -> dict[str, Any]:
    """Private evaluation only. Check both revision identities before using the proxy's height calibration."""
    from dataclasses import asdict

    transform, scale = np.eye(4), None
    if proxy is not None:
        manifest = load_json(proxy / "manifest.json")
        saved = manifest.get("diagnostics", {}).get("height_scale")
        if saved and manifest.get("status") == "done":
            if saved["capture_sha256"] != sha256_file(capture / "manifest.json"):
                raise ValueError("Height evidence is from another capture.")
            program = proxy / "scene_program.json"
            if saved["program_sha256"] != sha256_file(program):
                raise ValueError("Height evidence is from another scene program.")
            transform = np.asarray(load_json(program)["world_T_recon"])
            scale = HeightScale(saved["camera_height_m"], saved["reconstruction_height"])
    length = check_capture_length(capture, config.get("scale_check") or {}, transform, scale)
    capture_record = load_json(capture / "manifest.json")
    registration = capture_record["diagnostics"]["registration"]
    spread = registration.get("median_spread")
    metric = None if scale is None or spread is None else scale.metres_per_unit * spread
    openings = [Opening(**entry) for entry in config.get("opening_checks", [])]
    if len({o.name for o in openings if o.name.strip()}) != len(openings):
        raise ValueError("Give each opening a distinct name.")
    spread = spread_result(metric, registration["supported_multi_view_groups"])
    supported = capture_record["metrics"]["rig"] == "rig" or spread == "pass"
    checked = [check_opening(o, length, poses_supported=supported) for o in openings]
    status = (
        "pending" if not checked else "supported" if all(o.status == "supported" for o in checked) else "unresolved"
    )
    return finite_report(
        {
            "length": asdict(length),
            "median_spread_m": metric,
            "spread_status": spread,
            "multi_view_groups": registration["multi_view_groups"],
            "supported_multi_view_groups": registration["supported_multi_view_groups"],
            "opening_status": status,
            "openings": [asdict(o) for o in checked],
        }
    )
