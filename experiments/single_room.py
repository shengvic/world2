"""One-room diagnostic. Freeze 24 corridors before evaluating any proposed navigation grid.

Coordinates and labels are private and stay under out/. Candidate strata describe the reconstructed
program. External labels use repeated minimum obstacle-to-centreline distances *in metres* along the
whole marked corridor in both states. No simulated or predicted value is a physical label.
"""

from __future__ import annotations

import argparse
import math
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np

from world2.common.io import load_json, save_json, sha256_file
from world2.eval.navigation_baseline import execute_astar
from world2.proxy.compile_mjcf import builtin_body_top
from world2.proxy.edit import EditFile, OBox, apply_edits, box_of, placement_report, wall_box
from world2.proxy.program import SceneProgram
from world2.sim.occupancy import OccupancyGrid, coverage_grid, occupancy_from_program
from world2.sim.planner import segment_free

CUTS = {"c3b": (0.005, False), "height": (0.005, True), "coverage": (0.025, False), "combined": (0.025, True)}
STATES = ("before", "after")
TARGET = 64
V3_PROGRAM = "1801044d31cf0eda653f39cd622e57fa7808b96b9d6f6568bf2894e77849cf61"
RADIUS = 0.35
CELL = 0.10


def box_distance(box: OBox, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Exact 2D segment to level rectangle distances, including edge and corner tangencies."""
    if not np.allclose(box.axes[:, 2], [0, 0, 1], atol=1e-7):
        raise ValueError("pilot requires level boxes")
    u = (a - box.c[:2]) @ box.axes[:2, :2]
    v = (b - box.c[:2]) @ box.axes[:2, :2]
    half = box.half[:2]
    delta = v - u
    normal = delta[:, ::-1] * [-1, 1]
    # Axes of the rectangle and the normal to the segment are all separating axes.
    hit = ((np.maximum(u, v) >= -half) & (np.minimum(u, v) <= half)).all(axis=1)
    hit &= np.abs((normal * u).sum(1)) <= (np.abs(normal) * half).sum(1)
    d = np.minimum(*[np.linalg.norm(np.maximum(np.abs(x) - half, 0), axis=1) for x in (u, v)])
    norm2 = np.maximum((delta**2).sum(1), 1e-30)
    for corner in half * np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]):
        w = corner - u
        t = np.clip((w * delta).sum(1) / norm2, 0, 1)
        d = np.minimum(d, np.linalg.norm(w - t[:, None] * delta, axis=1))
    return np.where(hit, 0, d)


def classification(readings: list[float], uncertainty: float, radius: float) -> bool | None:
    if (
        not np.isfinite([radius, uncertainty, *readings]).all()
        or radius <= 0
        or uncertainty < 0
        or any(r < 0 for r in readings)
    ):
        raise ValueError("expected finite nonnegative distances and a positive radius")
    if len(readings) < 2:
        return None
    if min(readings) - uncertainty > radius:
        return True
    if max(readings) + uncertainty < radius:
        return False
    return None


def paired(a: list[bool], b: list[bool], truth: list[bool | None]) -> dict[str, int | None]:
    result = dict(
        cases=len(a),
        different=0,
        labelled=0,
        a_only_correct=0,
        b_only_correct=0,
        both_correct=0,
        both_wrong=0,
        a_false_free=0,
        b_false_free=0,
    )
    for x, y, t in zip(a, b, truth, strict=True):
        result["different"] += int(x != y)
        if t is not None:
            result["labelled"] += 1
            result["a_false_free"] += int(x and not t)
            result["b_false_free"] += int(y and not t)
            if x == y:
                result["both_correct" if x == t else "both_wrong"] += 1
            else:
                result["a_only_correct" if x == t else "b_only_correct"] += 1
    if not result["labelled"]:
        return {key: count if key in {"cases", "different", "labelled"} else None for key, count in result.items()}
    return result


def move(p: SceneProgram, *, target: int = TARGET, shift_x: float = -2.0) -> SceneProgram:
    if p.name != "living_room" or p.sha() != V3_PROGRAM or p.object_by_id(target).mobility != "dynamic":
        raise ValueError("pilot requires the original living_room proxy v3")
    spec = EditFile.model_validate(
        {
            "schema": "world2.edits/1",
            "scene": p.name,
            "name": "corridor",
            "base_program_sha": p.sha(),
            "ops": [{"op": "move", "id": target, "by": {"dpos": [shift_x, 0.0, 0.0]}}],
        }
    )
    q = apply_edits(p, spec)
    for program in (p, q):
        if not placement_report(program, [target])["possible"]:
            raise ValueError("infeasible pilot placement")
    if [o for o in q.objects if o.id != target] != [o for o in p.objects if o.id != target]:
        raise ValueError("unrelated object changed")
    return q


def obstacles(p: SceneProgram) -> list[OBox]:
    top = builtin_body_top(p.robots[0])
    relevant = [box_of(o) for o in p.objects if o.mobility != "static" or o.corners()[:, 2].min() <= top]
    return [wall_box(w) for w in p.room.walls] + relevant


def clearance(boxes: list[OBox], a: np.ndarray, b: np.ndarray) -> np.ndarray:
    best = np.full(len(a), np.inf)
    centre = (a + b) * 0.5
    half = np.linalg.norm(b - a, axis=1) * 0.5
    for box in boxes:
        # A circumscribed-disk lower bound skips distant objects without rasterising the line.
        keep = np.linalg.norm(centre - box.c[:2], axis=1) - half - np.linalg.norm(box.half[:2]) < best
        if keep.any():
            best[keep] = np.minimum(best[keep], box_distance(box, a[keep], b[keep]))
    return best


def design(p: SceneProgram, q: SceneProgram, points: np.ndarray) -> list[dict[str, Any]]:
    # Draw uniformly from raw observed endpoints. No proposed robot grid has been built yet.
    raw = coverage_grid(p, points, resolution=CELL, min_frac=0.005)
    strong = coverage_grid(p, points, resolution=CELL, min_frac=0.1)
    rc = raw.free_cells()
    xy = raw.origin + (rc[:, ::-1] + 0.5) * CELL
    x0, y0 = np.min(p.room.floor_polygon, axis=0)
    x1, y1 = np.max(p.room.floor_polygon, axis=0)
    first, second = obstacles(p), obstacles(q)
    valid = ((xy > [x0 + RADIUS, y0 + RADIUS]) & (xy < [x1 - RADIUS, y1 - RADIUS])).all(1)
    valid &= np.minimum(clearance(first, xy, xy), clearance(second, xy, xy)) > RADIUS
    xy = xy[valid]
    a, b = xy[np.random.default_rng(1214).integers(0, len(xy), size=(2, 140000))]
    length = np.linalg.norm(a - b, axis=1)
    a, b = a[(length >= 1) & (length <= 3)], b[(length >= 1) & (length <= 3)]
    c = clearance(first, a, b) - RADIUS
    d = clearance(second, a, b) - RADIUS
    mid = np.floor(((a + b) / 2 - strong.origin) / CELL).astype(int)
    weak = strong.occupied[mid[:, 1], mid[:, 0]]
    conditions = {
        "opens": (c < -0.05) & (d > 0.05),
        "closes": (d < -0.05) & (c > 0.05),
        "marginal": np.minimum(abs(c), abs(d)) <= 0.05,
        "weak": weak & (c > 0.05) & (d > 0.05),
        "clear": ~weak & (c > 0.05) & (d > 0.05),
        "blocked": ~weak & (c < -0.05) & (d < -0.05),
    }
    cases = []
    used = set()
    for label, mask in conditions.items():
        indices = np.flatnonzero(mask)
        count = 0
        for i in indices:
            key = tuple(sorted([tuple(a[i]), tuple(b[i])]))
            if key in used:
                continue
            used.add(key)
            count += 1
            cases.append(
                {
                    "case": f"{label}-{count}",
                    "start": a[i].tolist(),
                    "goal": b[i].tolist(),
                    "group": label,
                    "weak_midpoint": bool(weak[i]),
                }
            )
            if count == 4:
                break
        if count != 4:
            raise ValueError(f"insufficient distinct candidates for {label}, found {count}")
    return cases


def grid(p: SceneProgram, points: np.ndarray, cut: float, height: bool) -> OccupancyGrid:
    mask = coverage_grid(p, points, resolution=CELL, min_frac=cut)
    top = builtin_body_top(p.robots[0])
    always = [o.id for o in p.objects if o.mobility != "static"]
    return occupancy_from_program(
        p, CELL, inflate=RADIUS, blocked=mask, z_band=(-np.inf, top) if height else None, always=always
    )


def common_pairs(grids: list[OccupancyGrid]) -> tuple[np.ndarray, np.ndarray]:
    """Every unordered pair 1–3 m apart on the identical, valid endpoint domain.

    Since diagonal corner cutting is forbidden, four-connected labels give exactly A* reachability.
    Use integer squared cell distances to include endpoints at 1 and 3 m on a 10 cm grid.
    """
    import cv2
    from scipy.spatial import cKDTree

    ref = grids[0]
    for g in grids:
        if g.shape != ref.shape or g.resolution != ref.resolution or not np.array_equal(g.origin, ref.origin):
            raise ValueError("different grid frame")
    cells = np.argwhere(~np.logical_or.reduce([g.occupied for g in grids]))
    indices = cKDTree(cells).query_pairs(3 / ref.resolution + 1e-8, output_type="ndarray")
    dist2 = np.square(cells[indices[:, 0]] - cells[indices[:, 1]]).sum(1) * ref.resolution**2
    indices = indices[(dist2 >= 1 - 1e-10) & (dist2 <= 9 + 1e-10)]
    i, j = indices[np.lexsort((indices[:, 1], indices[:, 0]))].T
    reach = []
    for g in grids:
        components = cv2.connectedComponents((~g.occupied).astype(np.uint8), connectivity=4)[1]
        labels = components[cells[:, 0], cells[:, 1]]
        reach.append(labels[i] == labels[j])
    return np.stack([cells[i], cells[j]], axis=1), np.array(reach)


def common_panel(p: SceneProgram, q: SceneProgram, points: np.ndarray) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    grids = [grid(program, points, *cfg) for program in (p, q) for cfg in CUTS.values()]
    pairs, connected = common_pairs(grids)
    ref = grids[0]
    if not len(pairs):
        raise ValueError("no common pairs")
    order = np.random.default_rng(1214).choice(len(pairs), min(24, len(pairs)), replace=False)
    # The draw is unconditional on connectivity and route success.
    cases = [
        {
            "case": f"common-{rank + 1}",
            "group": "common",
            "start": ref.cell_to_world(a).tolist(),
            "goal": ref.cell_to_world(b).tolist(),
        }
        for rank, (a, b) in enumerate(pairs[order])
    ]
    groups = connected.reshape((2, len(CUTS), len(pairs)))
    counts: dict[str, Any] = {
        "pairs": len(pairs),
        "common_cells": int(np.logical_and.reduce([~g.occupied for g in grids]).sum()),
    }
    for i, name in enumerate(CUTS):
        before, after = groups[:, i]
        counts[name] = {
            "before": int(before.sum()),
            "after": int(after.sum()),
            "opens": int((~before & after).sum()),
            "closes": int((before & ~after).sum()),
        }
    for (i, a), (j, b) in combinations(enumerate(CUTS), 2):
        counts[f"{a}_vs_{b}"] = {
            "different": int((groups[:, i] != groups[:, j]).sum()),
            "a_only": int((groups[:, i] & ~groups[:, j]).sum()),
            "b_only": int((~groups[:, i] & groups[:, j]).sum()),
        }
    return cases, counts


def transitions(rows: list[dict[str, Any]], predicted: list[bool], labels: list[bool | None]) -> dict[str, Any]:
    """A change is correct only if both answers agree with the independent survey."""
    seen: dict[str, dict[str, tuple[bool, bool | None]]] = {}
    for row, answer, label in zip(rows, predicted, labels, strict=True):
        states = seen.setdefault(row["case"], {})
        if row["state"] not in STATES or row["state"] in states:
            raise ValueError("unexpected or duplicate state")
        states[row["state"]] = answer, label
    groups: dict[str, list[bool]] = {"opens": [], "closes": [], "unchanged": []}
    for states in seen.values():
        if set(states) != set(STATES):
            raise ValueError("both states required")
        (a, before), (b, after) = states["before"], states["after"]
        if before is None or after is None:
            continue
        group = "unchanged" if before == after else ("opens" if after else "closes")
        groups[group].append(a == before and b == after)
    count = sum(map(len, groups.values()))
    return {
        "labelled_pairs": count,
        "both_states_correct": sum(map(sum, groups.values())) if count else None,
        "unknown_pairs": len(seen) - count,
        **{k: {"labelled": len(v), "correct": sum(v) if v else None} for k, v in groups.items()},
    }


def select_pairs(
    pairs: np.ndarray, groups: list[str], avoid: set[tuple[Any, ...]], per_group: int = 4
) -> dict[str, list[np.ndarray]]:
    """Select a balanced stress test without repeating a pair in either direction."""
    rng = np.random.default_rng(1215)
    seen = {tuple(sorted(pair)) for pair in avoid}
    picked: dict[str, list[np.ndarray]] = {}
    for i in rng.permutation(len(pairs)):
        label = groups[i]
        chosen = picked.setdefault(label, [])
        key = tuple(sorted(map(tuple, pairs[i])))
        if key not in seen and len(chosen) < per_group:
            chosen.append(pairs[i])
            seen.add(key)
    if not picked or any(len(v) != per_group for v in picked.values()):
        raise ValueError("insufficient distinct pairs for a balanced diagnostic")
    return picked


def challenge_panel(
    p: SceneProgram,
    q: SceneProgram,
    points: np.ndarray,
    source: Path,
    splats: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Supplement the fixed, unconditional draw. This sample cannot estimate the room's error rate."""
    from collections import Counter

    grids = [grid(program, points, *cfg) for program in (p, q) for cfg in CUTS.values()]
    ref = grids[0]
    avoid = set()
    for name in ("pilot", "common"):
        folder = source / name
        previous = load_json(folder / "panel.json")
        if previous["programs"] != [p.sha(), q.sha()] or previous["splats"] != splats:
            raise ValueError("different reconstruction")
        if sha256_file(folder / "panel.json") != load_json(folder / "summary.json")["panel_sha256"]:
            raise ValueError("previous panel changed")
        for row in previous["cases"]:
            avoid.add(tuple(ref.world_to_cell(np.array(row[k])) for k in ("start", "goal")))

    pairs, _ = common_pairs(grids)
    # Direct passage and graph connectivity ask different questions. Use the exact planner test.
    rows = np.array([[segment_free(g, a, b) for a, b in pairs] for g in grids]).reshape(2, len(CUTS), -1)
    if not np.array_equal(rows[0], rows[1]):
        raise ValueError("the common domain now contains edits. Revisit the supplementary design")
    signatures = ["".join(str(int(v)) for v in vec) for vec in rows[0].T]
    if set(signatures) != {"0000", "0100", "0101", "1100", "1111"}:
        raise ValueError("the expected five straight-passage patterns changed")
    chosen = select_pairs(pairs, signatures, avoid)
    census = {
        "variants": list(CUTS),
        "common_pairs": len(pairs),
        "direct": dict(Counter(signatures)),
        "direct_changed": int(np.any(rows[0] != rows[1], axis=0).sum()),
    }

    # For edit-sensitive cases require both endpoints to remain valid on C3 B, allowing other
    # settings to decline. A half-cell offset never goes beyond the one-cell padded rectangle.
    g, h = grids[0], grids[len(CUTS)]
    wider, _ = common_pairs([g, h])
    changed = g.occupied != h.occupied
    lo = np.maximum(wider.min(axis=1) - 1, 0)
    hi = wider.max(axis=1) + 2
    nearby = [changed[r0:r1, c0:c1].any() for (r0, c0), (r1, c1) in zip(lo, hi, strict=True)]
    examples, kinds = [], []
    for a, b in wider[nearby]:
        before, after = segment_free(g, a, b), segment_free(h, a, b)
        if before != after:
            examples.append([a, b])
            kinds.append("opens" if after else "closes")
    if set(kinds) != {"opens", "closes"}:
        raise ValueError("both edit directions required")
    census.update(c3b_pairs=len(wider), c3b_changes=dict(Counter(kinds)))
    chosen.update(select_pairs(np.asarray(examples), kinds, avoid))
    cases = [
        {
            "case": f"test-{group}-{i}",
            "group": group,
            "start": ref.cell_to_world(a).tolist(),
            "goal": ref.cell_to_world(b).tolist(),
        }
        for group, items in sorted(chosen.items())
        for i, (a, b) in enumerate(items, 1)
    ]
    return cases, census


def pilot(proxy: Path, out: Path, common: bool = False, challenge: bool = False) -> None:
    from world2.recon.gaussians import GaussianSet

    p = SceneProgram.load(proxy / "scene_program.json")
    if not math.isclose(p.robots[0].radius + 0.05, RADIUS) or not math.isclose(builtin_body_top(p.robots[0]), 0.4):
        raise ValueError("unexpected body")
    q = move(p)
    splats = GaussianSet.load_pt(proxy / "splats.pt")
    points = splats.means.numpy()
    out.mkdir(parents=True, exist_ok=False)
    if challenge:
        cases, census = challenge_panel(p, q, points, out.parent, sha256_file(proxy / "splats.pt"))
        save_json(out / "challenge.json", census)
    elif common:
        cases, census = common_panel(p, q, points)
        save_json(out / "common.json", census)
    else:
        cases = design(p, q, points)
    freeze_panel(out, p, q, TARGET, cases, points, sha256_file(proxy / "splats.pt"))


def freeze_panel(
    out: Path,
    p: SceneProgram,
    q: SceneProgram,
    target: int,
    cases: list[dict[str, Any]],
    points: np.ndarray,
    splats: str,
) -> None:
    """Keep the same simulator, policy, labels and hashes for each edit."""
    from world2.sim.world import World

    panel = out / "panel.json"
    save_json(
        panel,
        {
            "schema": "world2.corridors/1",
            "scene": p.name,
            "programs": [p.sha(), q.sha()],
            "splats": splats,
            "target": target,
            "radius_m": RADIUS,
            "height_m": builtin_body_top(p.robots[0]),
            "cell_m": CELL,
            "cases": cases,
        },
    )
    labels = {
        "panel_sha256": sha256_file(panel),
        "source": None,
        "uncertainty_m": None,
        "readings_m": {r["case"]: {s: [] for s in STATES} for r in cases},
    }
    save_json(out / "measurements.template.json", labels)
    rows = []
    settled = {}
    for state, program in zip(STATES, (p, q), strict=True):
        report = World.from_program(program).settle(2.0)
        settled[state] = {
            "moved_target_m": report.moved[target],
            "max_displacement_m": max(report.moved.values()),
            "final_penetration_m": report.max_penetration,
        }
        grids = {k: grid(program, points, *params) for k, params in CUTS.items()}
        for case in cases:
            a, b = np.array(case["start"]), np.array(case["goal"])
            row = {"case": case["case"], "state": state, "variants": {}}
            for key, g in grids.items():
                endpoints = g.is_free(a) and g.is_free(b)
                direct = endpoints and segment_free(g, g.world_to_cell(a), g.world_to_cell(b))
                astar = execute_astar(
                    program, g, a, b, math.atan2(*(b - a)[::-1]), fps=12, max_frames=80, goal_radius=0.5
                )
                row["variants"][key] = {"endpoints": endpoints, "direct": direct, "astar": astar}
            rows.append(row)
    save_json(out / "predictions.json", {"panel_sha256": sha256_file(panel), "settle": settled, "rows": rows})
    summarise(out)


def summarise(out: Path, labels: Path | None = None) -> dict[str, Any]:
    pred = load_json(out / "predictions.json")
    sha = sha256_file(out / "panel.json")
    if pred["panel_sha256"] != sha:
        raise ValueError("panel changed")
    truth: list[bool | None] = [None] * len(pred["rows"])
    if labels:
        frozen = load_json(out / "summary.json")
        if frozen["panel_sha256"] != sha or frozen["predictions_sha256"] != sha256_file(out / "predictions.json"):
            raise ValueError("predictions or panel changed after freeze")
        data = load_json(labels)
        if data["panel_sha256"] != sha or not data["source"] or data["uncertainty_m"] is None:
            raise ValueError("independent measurements require provenance, uncertainty and the frozen panel hash")
        truth = [
            classification(data["readings_m"][r["case"]][r["state"]], data["uncertainty_m"], RADIUS)
            for r in pred["rows"]
        ]
    counts = {}
    direct = {}
    for key in CUTS:
        readings = [r["variants"][key] for r in pred["rows"]]
        direct[key] = [x["direct"] for x in readings]
        counts[key] = {
            "valid_endpoints": sum(x["endpoints"] for x in readings),
            "direct": sum(direct[key]),
            "routed": sum(x["astar"]["reachable"] for x in readings),
            "executed": sum(x["astar"]["success"] for x in readings),
        }
    summary = {
        "panel_sha256": sha,
        "predictions_sha256": sha256_file(out / "predictions.json"),
        "measurements_sha256": sha256_file(labels) if labels else None,
        "states": len(pred["rows"]),
        "settle": pred["settle"],
        "counts": counts,
        "straight_corridors": {f"{a}_vs_{b}": paired(direct[a], direct[b], truth) for a, b in combinations(CUTS, 2)},
    }
    if labels:
        summary["both_states"] = {key: transitions(pred["rows"], values, truth) for key, values in direct.items()}
    save_json(out / ("measured.json" if labels else "summary.json"), summary)
    return summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    panel = cli.add_mutually_exclusive_group()
    panel.add_argument("--common", action="store_true", help="run the distinct fixed-endpoint control")
    panel.add_argument(
        "--challenge", action="store_true", help="additional disagreement and edit cases beside both fixed panels"
    )
    action = cli.add_mutually_exclusive_group(required=True)
    action.add_argument("--proxy", type=Path)
    action.add_argument("--measurements", type=Path)
    args = cli.parse_args()
    if args.proxy:
        pilot(args.proxy, args.out, args.common, args.challenge)
    else:
        summarise(args.out, args.measurements)
