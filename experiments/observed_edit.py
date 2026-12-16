"""Identify the original pilot object and freeze a second, photographically identifiable edit.

Run via python -m experiments.observed_edit. This is an offline diagnostic on the original
living_room v3. Only the survey can supply physical labels. No coordinates go into the aggregate.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np

from experiments import single_room as sr
from experiments.mask_support import observations
from world2.common.camera import Camera, load_cameras
from world2.common.io import load_json, save_json_strict, sha256_file
from world2.proxy.lift import LiftResult
from world2.proxy.program import SceneProgram
from world2.proxy.refine import GeometricRefiner, box_silhouette, mask_iou
from world2.recon.gaussians import GaussianSet
from world2.sim.occupancy import OccupancyGrid, coverage_grid, occupancy_from_program
from world2.sim.planner import segment_free

TARGET = 20
CAMERA_SHA = "7eccd68575961adebb6d31ae01b608c7a8848a33c1c21986dd48b82b60a76be0"
SPLAT_SHA = "60438700c4d2d08998323cd4ffaddf17580465b9e64fc02e86da5ea6988a2583"


def members(lift: LiftResult, saved: np.ndarray, target: int) -> list[tuple[str, int]]:
    """Require all and only the saved target points. Group numbers can differ on replay."""
    ids = np.unique(lift.object_ids[saved == target])
    if len(ids) != 1 or ids[0] < 0 or not np.array_equal(lift.object_ids == ids[0], saved == target):
        raise ValueError(f"cannot establish target {target} identity")
    return lift.groups[int(ids[0])].members


def near_border(mask: np.ndarray) -> bool:
    """A pixel of the mask is in the outermost one percent on any edge."""
    y, x = np.nonzero(mask)
    if not len(y):
        raise ValueError("empty mask")
    h, w = mask.shape
    return bool(min(y.min() / h, x.min() / w, (h - 1 - y.max()) / h, (w - 1 - x.max()) / w) < 0.01)


def inspect_targets(proxy: Path, capture: Path, p: SceneProgram, gs: GaussianSet) -> dict[str, Any]:
    cfg = load_json(proxy / "manifest.json")["config"]
    cameras, views, lift = observations(capture, proxy, p, gs, cfg)
    cam = {c.name: c for c in cameras}
    saved = gs.object_ids.cpu().numpy()
    results = {}
    for oid in [sr.TARGET, TARGET]:
        o = p.object_by_id(oid)
        masks = GeometricRefiner()._targets(members(lift, saved, oid), {v.name: v for v in views})
        scores = []
        for name, mask in masks.items():
            box = box_silhouette(cam[name], np.asarray(o.bbox_size()), np.asarray(o.pose.pos), o.pose.yaw)
            scores.append(0.0 if box is None else mask_iou(mask, box))
        results[str(oid)] = {
            "points": int((saved == oid).sum()),
            "observations": len(masks),
            "within_one_percent_of_edge": sum(near_border(m) for m in masks.values()),
            "mean_iou_all_observations": float(np.mean(scores)),
            "iou_at_least_half": sum(score >= 0.5 for score in scores),
            "max_iou": max(scores),
        }
    return results


def direct(grid: OccupancyGrid, a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Separate invalid endpoints from obstructions in the interior of a segment."""
    valid = ~(grid.occupied[tuple(a.T)] | grid.occupied[tuple(b.T)])
    free = np.zeros_like(valid)
    for i in np.flatnonzero(valid):
        free[i] = segment_free(grid, tuple(map(int, a[i])), tuple(map(int, b[i])))
    return valid, free


def transitions(before: tuple[np.ndarray, np.ndarray], after: tuple[np.ndarray, np.ndarray]) -> dict[str, int]:
    va, a = before
    vb, b = after
    return {
        "valid_in_both": int((va & vb).sum()),
        "pass_before": int(a.sum()),
        "pass_after": int(b.sum()),
        "closes": int((a & ~b).sum()),
        "closes_with_valid_endpoints": int((a & ~b & vb).sum()),
        "opens": int((~a & b).sum()),
        "opens_with_valid_endpoints": int((~a & b & va).sum()),
    }


def corridors(p: SceneProgram, q: SceneProgram, points: np.ndarray, camera: Camera) -> tuple[np.ndarray, np.ndarray]:
    """Form the local comparison domain before evaluating the four inflated grids."""
    raw = coverage_grid(p, points, resolution=sr.CELL, min_frac=0.005)
    mid = (np.array(p.object_by_id(TARGET).pose.pos) + np.array(q.object_by_id(TARGET).pose.pos))[:2] / 2
    cells = raw.free_cells()
    xy = raw.origin + (cells[:, ::-1] + 0.5) * sr.CELL
    local = np.linalg.norm(xy - mid, axis=1) <= 2.25
    xy, cells = xy[local], cells[local]
    uv, z = camera.project(np.column_stack((xy, np.zeros(len(xy)))))
    uv /= [camera.w, camera.h]
    # Projection into the image gives a locator. It cannot establish visibility or clearance.
    keep = (uv > 0.03).all(1) & (uv < 0.97).all(1) & (z > 0.05)
    boxes = [sr.obstacles(x) for x in (p, q)]
    for state in boxes:
        keep &= sr.clearance(state, xy, xy) > 0.4
    xy, cells = xy[keep], cells[keep]
    i, j = np.triu_indices(len(cells), 1)
    length2 = np.square(cells[i] - cells[j]).sum(1) * sr.CELL**2
    ok = (length2 >= 1 - 1e-10) & (length2 <= 9 + 1e-10)
    i, j = i[ok], j[ok]
    distances = np.array([sr.clearance(state, xy[i], xy[j]) for state in boxes])
    return np.stack([cells[i], cells[j]], axis=1), distances


def layer_counts(
    original: OccupancyGrid, coverage: OccupancyGrid, geometry: OccupancyGrid, pairs: np.ndarray
) -> dict[str, int]:
    """Dilation distributes over union. Verify the exact grid before separating its two causes."""
    for part in (coverage, geometry):
        if part.resolution != original.resolution or not np.array_equal(part.origin, original.origin):
            raise ValueError("different grid frames")
    if not np.array_equal(original.occupied, coverage.occupied | geometry.occupied):
        raise ValueError("layer union differs from the measured grid")
    vetoes = []
    for grid in (coverage, geometry):
        valid, free = direct(grid, pairs[:, 0], pairs[:, 1])
        if not valid.all():
            raise ValueError("need valid endpoints to explain an interior blockage")
        vetoes.append(~free)
    a, b = vetoes
    return {
        "coverage_only": int((a & ~b).sum()),
        "geometry_only": int((~a & b).sum()),
        "both": int((a & b).sum()),
        "neither": int((~a & ~b).sum()),
    }


def compare(
    p: SceneProgram, q: SceneProgram, points: np.ndarray, camera: Camera, root: Path
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    pairs, distances = corridors(p, q, points, camera)
    before, after = distances
    grids = {name: [sr.grid(scene, points, *spec) for scene in (p, q)] for name, spec in sr.CUTS.items()}
    ref = grids["c3b"][0]
    avoid = set()
    for panel in ("pilot", "common", "challenge"):
        path = root / panel / "panel.json"
        old = load_json(path)
        if old["programs"][0] != p.sha() or old["splats"] != SPLAT_SHA or old["target"] != sr.TARGET:
            raise ValueError("different reference reconstruction or earlier target")
        if sha256_file(path) != load_json(path.parent / "summary.json")["panel_sha256"]:
            raise ValueError("earlier panel changed")
        for row in old["cases"]:
            avoid.add(tuple(ref.world_to_cell(np.array(row[k])) for k in ("start", "goal")))
    results = {key: [direct(grid, pairs[:, 0], pairs[:, 1]) for grid in arm] for key, arm in grids.items()}
    (a0, c0), (a1, c1) = results["c3b"]
    (b0, h0), (b1, h1) = results["height"]
    valid = a0 & a1 & b0 & b1
    clear = (before > 0.40) & (after > 0.40)
    closes = (before > 0.40) & (after < 0.30)
    blocked = (before < 0.30) & (after < 0.30)
    deny = ~(c0 | c1 | h0 | h1)
    # These disjoint groups were chosen after inspecting predictions, before any field readings.
    strata = {
        "different": valid & clear & ~c0 & ~c1 & h0 & h1,
        "grid_closes": valid & clear & c0 & ~c1 & h0 & ~h1,
        "box_closes": valid & closes & deny,
        "both_clear": valid & clear & c0 & c1 & h0 & h1,
        "both_blocked": valid & blocked & deny,
        "both_decline": valid & clear & deny,
    }
    ix = np.concatenate([np.flatnonzero(m) for m in strata.values()])
    selected = sr.select_pairs(pairs[ix], [k for k, m in strata.items() for _ in range(int(m.sum()))], avoid)
    if set(selected) != set(strata):
        raise ValueError("incomplete survey strata")
    cases = []
    for group, chosen in sorted(selected.items()):
        for i, (a, b) in enumerate(chosen, 1):
            for arm in grids.values():
                for grid in arm:
                    if segment_free(grid, a, b) != segment_free(grid, b, a):
                        raise ValueError("survey answer depends on direction")
            cases.append(
                dict(
                    case=f"{group}-{i}",
                    group=group,
                    start=ref.cell_to_world(a).tolist(),
                    goal=ref.cell_to_world(b).tolist(),
                )
            )
    weak = coverage_grid(p, points, resolution=sr.CELL, min_frac=sr.CUTS["c3b"][0]).inflated(sr.RADIUS)
    geom = [occupancy_from_program(scene, sr.CELL, inflate=sr.RADIUS) for scene in (p, q)]
    interior = valid & c0 & ~c1
    return cases, {
        "pairs": len(pairs),
        "valid_all_grids_both_states": int(
            np.logical_and.reduce([m[0] for arm in results.values() for m in arm]).sum()
        ),
        "valid_c3b_height_both_states": int(valid.sum()),
        "strata_on_valid_subset": {k: int(m.sum()) for k, m in strata.items()},
        "straight": {k: transitions(*arm) for k, arm in results.items()},
        "c3b_closes_with_continuous_clearance_over_40cm": int((c0 & ~c1 & clear).sum()),
        "c3b_before_on_valid_box_closures": layer_counts(ref, weak, geom[0], pairs[valid & closes]),
        "c3b_after_on_valid_grid_closures": layer_counts(grids["c3b"][1], weak, geom[1], pairs[interior]),
        "post_edit_box_distance_on_valid_grid_closures_m": {
            "min": float(after[interior].min()),
            "median": float(np.median(after[interior])),
            "max": float(after[interior].max()),
        },
        "box_closures_with_5cm_margin": int(closes.sum()),
        "predicted_box_closures": {k: int((x[1] & ~y[1] & closes).sum()) for k, (x, y) in results.items()},
        "survey_reverse_checks": len(cases) * len(results) * 2,
    }


def run(root: Path, proxy: Path, capture: Path) -> None:
    if not root.resolve().is_relative_to(Path("out").resolve()):
        raise ValueError("private evidence must stay under out/")
    out = root / "reference"
    if out.exists():
        raise FileExistsError("preserve the frozen reference panel and survey key")
    p = SceneProgram.load(proxy / "scene_program.json")
    if sha256_file(capture / "cameras.json") != CAMERA_SHA or sha256_file(proxy / "splats.pt") != SPLAT_SHA:
        raise ValueError("wrong original cameras or splats")
    q = sr.move(p, target=TARGET, shift_x=1.0)
    gs = GaussianSet.load_pt(proxy / "splats.pt")
    targets = inspect_targets(proxy, capture, p, gs)
    cam = next(c for c in load_cameras(capture / "cameras.json") if c.name == "00199")
    points = gs.means.numpy()
    cases, comparison = compare(p, q, points, cam.transformed(np.asarray(p.world_T_recon)), root)
    out.mkdir(exist_ok=False)
    sr.freeze_panel(out, p, q, TARGET, cases, points, SPLAT_SHA)
    save_json_strict(
        out / "evidence.json",
        {
            "schema": "world2.observed-edit/1",
            "diagnostic_only": True,
            "target": TARGET,
            "shift_x_m": 1.0,
            "inputs": {
                path.name: sha256_file(path)
                for path in [
                    capture / "cameras.json",
                    proxy / "masks.json",
                    proxy / "masks.npz",
                    proxy / "scene_program.json",
                    proxy / "splats.pt",
                ]
            },
            "mask_replay": targets,
            "pair_census": comparison,
            "panel": load_json(out / "summary.json"),
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--proxy", type=Path, required=True)
    cli.add_argument("--capture", type=Path, required=True)
    args = cli.parse_args()
    run(args.root, args.proxy, args.capture)
