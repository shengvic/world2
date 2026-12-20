"""Registration gates. S4 counts flat images. S6 counts translated source panoramas in one model."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from world2.capture.sparse_model import SparseModel
    from world2.capture.views import ViewIndex
    from world2.common.camera import Camera


def registration_report(
    ingested: list[str],
    registered: list[str],
    model_sizes: list[int],
    mean_reproj_error: float | None,
    min_registered_frac: float,
    clips: Sequence[Mapping[str, Any]] | None = None,
    image_reproj_error: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """``ingested``: frame stems ``ingest`` wrote (``meta["names"]``); ``registered``: camera names of the model.

    ``clips`` (the ``clips`` list of a multi-clip ``meta.json``) adds ``per_clip`` in clip order; ``passed`` and
    ``registered_frac`` stay the overall figures. ``image_reproj_error`` gives each clip's mean over its
    registered frames (``None`` when none has a value).
    """
    reg = set(registered)
    frac = len(reg) / len(ingested) if ingested else 0.0
    report: dict[str, Any] = {
        "registered_frac": frac,
        "n_ingested": len(ingested),
        "n_registered": len(reg),
        "n_models": len(model_sizes),
        "model_sizes": sorted((int(s) for s in model_sizes), reverse=True),
        "unregistered": sorted(n for n in ingested if n not in reg),
        "mean_reproj_error": None if mean_reproj_error is None else float(mean_reproj_error),
        "min_registered_frac": float(min_registered_frac),
        # Nothing registered never passes, whatever the threshold (the earlier rule was `registered > 0`).
        "passed": bool(reg) and frac >= min_registered_frac,
    }
    if clips is not None:
        report["per_clip"] = [_clip_registration(clip, reg, image_reproj_error or {}) for clip in clips]
    return report


def _clip_registration(clip: Mapping[str, Any], reg: set[str], errors: Mapping[str, float]) -> dict[str, Any]:
    names = list(clip["names"])
    placed = [n for n in names if n in reg]
    values = [float(errors[n]) for n in placed if n in errors]
    return {
        "name": str(clip["name"]),
        "n_ingested": len(names),
        "n_registered": len(placed),
        "registered_frac": len(placed) / len(names) if names else 0.0,
        "mean_reproj_error": sum(values) / len(values) if values else None,
    }


def lost_stretches(unregistered: list[str]) -> list[str]:
    """Contiguous runs of numeric frame names as ``"00003–00007"``, or a single name, in the given order."""
    runs: list[list[str]] = []
    for name in unregistered:
        last = runs[-1][-1] if runs else None
        if last is not None and name.isdigit() and last.isdigit() and int(name) == int(last) + 1:
            runs[-1].append(name)
        else:
            runs.append([name])
    return [r[0] if len(r) == 1 else f"{r[0]}–{r[-1]}" for r in runs]


def rejection_message(report: dict[str, Any]) -> str:
    sizes = ", ".join(str(s) for s in report["model_sizes"]) or "none"
    lost = ", ".join(lost_stretches(report["unregistered"])) or "none"
    message = (
        f"capture rejected: COLMAP registered {report['registered_frac']:.2f} of the ingested frames "
        f"({report['n_registered']} of {report['n_ingested']}) in its largest model, below "
        f"min_registered_frac {report['min_registered_frac']:g}; it made {report['n_models']} models "
        f"(sizes: {sizes}). Lost frames: {lost}. No automatic retry; try, in order: "
        "1) matcher: exhaustive; 2) a higher target_frames; 3) the spare take."
    )
    for clip in report.get("per_clip", []):
        message += f"\n{clip['name']}: {clip['n_registered']} of {clip['n_ingested']} frames registered"
    return message


# S6 diagnostics [estimate]. The angle matches the mapper's final triangulation filter.
MIN_TRACKS = 8
MIN_ANGLE_DEG = 1.5


@dataclass(frozen=True)
class GroupReport:
    export_sha256: str
    n_ingested: int
    n_registered: int
    registered_frac: float
    min_registered_frac: float
    passed: bool
    solved_ids: list[int]
    per_panorama: list[dict[str, Any]]
    per_view: dict[str, dict[str, Any]]
    reprojection_by_yaw: dict[str, dict[str, Any]]
    multi_view_groups: int
    supported_multi_view_groups: int
    max_spread: float | None
    median_spread: float | None
    median_spread_m: float | None
    metres_per_unit: float | None
    spread_status: str
    spread_unit: str = "reconstruction units"


def _translated_views(index: ViewIndex, model: SparseModel, cams: dict[str, Camera]) -> set[str]:
    """Connect source groups through observed 3D tracks. Two projections of an inferred pose do not count."""
    from scipy.sparse import csr_matrix, triu

    names = sorted(cams)
    parents = [index.group(name)[1] for name in names]
    points = model.points_xyz
    observations = []
    for name in names:
        cam = cams[name]
        ids = np.unique(model.observations.get(cam.name, np.array([], dtype=np.int64)))
        if ids.dtype.kind not in "iu" or (ids.size and (ids[0] < 0 or ids[-1] >= len(points))):
            raise ValueError("Invalid observation index")
        xy, z = cam.project(points[ids])
        observations.append(ids[cam.in_image(xy) & (z > 0)])
    if not observations:
        return set()
    # Propose pairs by sparse track co-occurrence. Check parallax on the actual common points.
    columns = np.concatenate(observations)
    offsets = np.cumsum([0, *map(len, observations)])
    incidence = csr_matrix((np.ones(len(columns), np.int32), columns, offsets), shape=(len(names), len(points)))
    common = triu(incidence @ incidence.T, k=1, format="coo")
    graph: dict[int, set[int]] = {}
    linked: set[int] = set()
    for i, j, count in zip(common.row, common.col, common.data, strict=True):
        a, b = parents[i], parents[j]
        if a == b or count < MIN_TRACKS:
            continue
        xyz = points[np.intersect1d(observations[i], observations[j], assume_unique=True)]
        u = xyz - cams[names[i]].position
        v = xyz - cams[names[j]].position
        norm = np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1)
        # Exclude nearly antiparallel rays too. No absolute baseline threshold before scale is available.
        if np.sum(np.abs((u * v).sum(axis=1)) < norm * np.cos(np.deg2rad(MIN_ANGLE_DEG))) < MIN_TRACKS:
            continue
        graph.setdefault(a, set()).add(b)
        graph.setdefault(b, set()).add(a)
        linked.update((i, j))
    largest: set[int] = set()
    while graph:
        component: set[int] = set()
        stack = [min(graph)]
        while stack:
            parent = stack.pop()
            component.add(parent)
            stack.extend(graph.pop(parent, set()) - component)
        if len(component) > len(largest):
            largest = component
    return {names[i] for i in linked if parents[i] in largest}


def _check_pose(index: ViewIndex, camera: Camera) -> None:
    k = index.intrinsics
    if (
        not np.isfinite(camera.t).all()
        or not np.allclose(camera.R.T @ camera.R, np.eye(3), atol=1e-7)
        or not np.isclose(np.linalg.det(camera.R), 1)
        or (camera.w, camera.h) != (index.layout.size, index.layout.size)
        or not np.allclose((camera.fx, camera.fy, camera.cx, camera.cy), (k.fx, k.fy, k.cx, k.cy), rtol=1e-10)
    ):
        raise ValueError("Invalid spherical pose or changed calibration")


def spread_result(metric: float | None, supported_multi: int) -> str:
    """Diagnostic for the independent fallback. A single common frame cannot qualify a walk."""
    if metric is None or supported_multi < 2:
        return "pending"
    return "pass" if metric <= 0.02 + 1e-12 else "miss"


def summarize_groups(
    index: ViewIndex, model: SparseModel, metres_per_unit: float | None, *, min_registered_frac: float = 0.9
) -> GroupReport:
    """Use the frozen sample schedule as denominator. Spread is each posed group's diameter, before the median."""
    # Check mutable lists and dictionaries again before assigning credit to a source identity.
    index = index.model_validate(index.model_dump(mode="json", by_alias=True))
    if metres_per_unit is not None and (not np.isfinite(metres_per_unit) or metres_per_unit <= 0):
        raise ValueError("Expected a finite, positive measured scale")
    cams = {cam.name + ".jpg": cam for cam in model.cameras}
    if len(cams) != len(model.cameras) or not cams.keys() <= index.frames.keys():
        raise ValueError("Unknown or duplicate spherical camera")
    for cam in cams.values():
        _check_pose(index, cam)
    translated = _translated_views(index, model, cams)
    solved_ids = []
    spreads = []
    supported_multi = 0
    groups = []
    views = {}
    # Per-yaw means weight each view with measured reprojections equally. Leave unobserved directions explicit.
    by_yaw: dict[str, list[float]] = {}
    for sample, p in enumerate(index.panoramas):
        retained, posed, supported = [], [], []
        centres = []
        for direction, (yaw, pitch) in enumerate(index.layout.angles()):
            name = f"p{sample:06d}_v{direction:02d}.jpg"
            errors = by_yaw.setdefault(f"{yaw:g}", [])
            error = None
            if name in index.skipped:
                state: str = index.skipped[name].reason
            else:
                retained.append(direction)
                state = "unregistered"
                if name in cams:
                    cam = cams[name]
                    centres.append(cam.position)
                    posed.append(direction)
                    state = "posed"
                    if name in translated:
                        supported.append(direction)
                        state = "supported"
                    error = model.image_reproj_error.get(cam.name)
                    if error is not None:
                        errors.append(error)
            views[name] = {"status": state, "yaw_deg": yaw, "pitch_deg": pitch, "reprojection_px": error}
        spread = None
        if len(centres) > 1:
            array = np.stack(centres)
            spread = float(np.max(np.linalg.norm(array[:, None] - array, axis=2)))
            spreads.append(spread)
            supported_multi += int(bool(supported))
        if supported:
            solved_ids.append(p.frame_index)
        status = "supported" if supported else ("unsupported" if posed else "unregistered")
        groups.append(
            {
                "frame_index": p.frame_index,
                "status": status if retained else p.status,
                "retained": retained,
                "posed": posed,
                "supported": supported,
                "spread": spread,
            }
        )
    median = float(np.median(spreads)) if spreads else None
    metric = median * metres_per_unit if metres_per_unit is not None and median is not None else None
    fraction = len(solved_ids) / len(groups)
    return GroupReport(
        export_sha256=index.source.export_sha256,
        n_ingested=len(groups),
        n_registered=len(solved_ids),
        registered_frac=fraction,
        min_registered_frac=min_registered_frac,
        passed=bool(solved_ids) and fraction >= min_registered_frac,
        solved_ids=solved_ids,
        per_panorama=groups,
        per_view=views,
        reprojection_by_yaw={
            yaw: {"views": len(errors), "mean_px": float(np.mean(errors)) if errors else None}
            for yaw, errors in by_yaw.items()
        },
        multi_view_groups=len(spreads),
        supported_multi_view_groups=supported_multi,
        max_spread=max(spreads, default=None),
        median_spread=median,
        median_spread_m=metric,
        metres_per_unit=metres_per_unit,
        spread_status=spread_result(metric, supported_multi),
    )


def best_group_model(reports: Mapping[int, GroupReport]) -> int:
    """Prefer more supported parents, breaking ties by original COLMAP index. Never pool separate models."""
    return max(reports, key=lambda k: (reports[k].n_registered, -k))
