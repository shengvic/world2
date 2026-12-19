"""Audit the original planning draw and any scene-enabled completion. Writes no coordinates or drive scores."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import label

from world2.common.io import load_json, save_json_strict, sha256_file
from world2.eval import planning_eval as plan
from world2.proxy.program import SceneProgram
from world2.recon.gaussians import GaussianSet
from world2.sim.occupancy import OccupancyGrid, coverage_grid
from world2.stages import load_stage_config, stage_policy

TRIES = 50  # sample_episodes, ordinary evaluation only (no fixed pairs or exclusions)


def _census(grid: OccupancyGrid, cells: np.ndarray, components: np.ndarray) -> tuple[dict[str, int], int, int]:
    """Ordered pairs with replacement. A* forbids cutting corners, so 4-connectivity is sufficient."""
    xy = np.array([grid.cell_to_world((int(r), int(c))) for r, c in cells])
    parts = components[tuple(cells.T)]
    eligible = np.zeros(len(cells), dtype=bool)
    counts = dict(too_short=0, too_far=0, disconnected=0, feasible=0)
    for i, start in enumerate(xy):
        distances = np.linalg.norm(xy - start, axis=1)
        # The sampler's scalar norm can land on the other side of a bound by one ulp.
        for bound in (plan.MIN_DIST, plan.MAX_DIST):
            for j in np.flatnonzero(np.abs(distances - bound) < 1e-12):
                distances[j] = np.linalg.norm(xy[j] - start)
        short, far = distances < plan.MIN_DIST, distances > plan.MAX_DIST
        within = ~(short | far)
        ok = within & (parts == parts[i])
        eligible[i] = ok.any()
        counts["too_short"] += int(short.sum())
        counts["too_far"] += int(far.sum())
        counts["disconnected"] += int((within & ~ok).sum())
        counts["feasible"] += int(ok.sum())
    return counts, int(eligible.sum()), len(np.unique(parts[eligible]))


def _replay(
    grid: OccupancyGrid,
    components: np.ndarray,
    n_goals: int,
    seed: int,
    yaw_noise: float,
    panel: list[plan.Episode | None] | None,
) -> list[dict[str, int]]:
    episodes = plan.sample_episodes(grid, n_goals, seed, yaw_noise, plan.MIN_DIST, plan.MAX_DIST)
    rng = np.random.default_rng(seed)
    rows = []
    seen = set()
    for index, episode in enumerate(episodes):
        row = dict(goal=index, attempts=0, too_short=0, too_far=0, disconnected=0, feasible=0)
        for _ in range(TRIES):
            row["attempts"] += 1
            start, goal = plan.random_free_point(grid, rng), plan.random_free_point(grid, rng)
            distance = float(np.linalg.norm(goal - start))
            if distance < plan.MIN_DIST:
                row["too_short"] += 1
            elif distance > plan.MAX_DIST:
                row["too_far"] += 1
            elif components[grid.world_to_cell(start)] != components[grid.world_to_cell(goal)]:
                row["disconnected"] += 1
            else:
                heading = float(np.arctan2(goal[1] - start[1], goal[0] - start[0]))
                yaw = heading + float(rng.uniform(-yaw_noise, yaw_noise))
                if (
                    episode is None
                    or episode.goal != index
                    or plan.episode_key(start, goal) != plan.episode_key(episode.start, episode.goal_xy)
                    or episode.yaw0 != yaw
                ):
                    raise RuntimeError(f"draw disagrees with sample_episodes at request {index}")
                key = plan.episode_key(start, goal)
                if panel is not None and key not in seen:
                    ep = panel[index]
                    if ep is None or plan.episode_key(ep.start, ep.goal_xy) != key or ep.yaw0 != yaw:
                        raise RuntimeError(f"panel changed a distinct original episode at request {index}")
                seen.add(key)
                row["feasible"] = 1
                break
        else:
            if episode is not None:
                raise RuntimeError(f"skip disagrees with sample_episodes at request {index}")
        rows.append(row)
    return rows


def verify_drives(
    metrics: dict[str, Any], panel: list[plan.Episode | None], info: dict[str, Any], hashes: dict[str, str]
) -> dict[str, int]:
    """Check a complete four-arm run against the independently drawn panel before reading any scores."""
    from world2.eval.drive_breakdown import PROXY_FILES, recorded_inputs
    from world2.eval.report import PLANNING_PROTOCOLS

    inputs = recorded_inputs(metrics)
    if inputs is None or any(inputs["proxy"][k] != hashes.get(name) for k, name in PROXY_FILES.items()):
        raise ValueError("planning used a different or unverified proxy")
    if metrics.get("goal_sampling") != info or any(ep is None for ep in panel):
        raise ValueError("goal sampling record differs or the panel is incomplete")
    n = len(panel)
    counts = dict(plan.goal_counts(panel, n), n_requested_goals=n, n_goals=n, n_skipped_goals=0)
    verified = {}
    for name, _ in PLANNING_PROTOCOLS:
        block = metrics.get(name)
        if not isinstance(block, dict) or any(block.get(k) != v for k, v in counts.items()):
            raise ValueError(f"{name} is missing or its counts disagree with the panel")
        rows = block.get("per_goal")
        if not isinstance(rows, list) or len(rows) != n:
            raise ValueError(f"{name} did not record every drive")
        for ep, row in zip(panel, rows, strict=True):
            assert ep is not None
            if (
                not isinstance(row, dict)
                or row.get("goal") != ep.goal
                or not np.array_equal(row.get("start_full"), ep.start)
                or not np.array_equal(row.get("goal_full"), ep.goal_xy)
                or not isinstance(row.get("yaw0_full"), int | float)
                or not math.isclose(row["yaw0_full"], ep.yaw0, abs_tol=1e-12, rel_tol=0)
            ):
                raise ValueError(f"{name} differs from the seeded panel at goal {ep.goal}")
        verified[name] = n
    return verified


def audit(
    grid: OccupancyGrid,
    n_goals: int,
    seed: int,
    yaw_noise: float,
    *,
    fill_missing_goals: bool = False,
    plan_metrics: dict[str, Any] | None = None,
    proxy_sha256: dict[str, str] | None = None,
) -> dict[str, Any]:
    cells = grid.free_cells()
    if not len(cells):
        raise ValueError("no free cells to draw from")
    components, _ = label(~grid.occupied)
    pairs, starts, regions = _census(grid, cells, components)
    panel = None
    extra = {}
    if fill_missing_goals:
        panel, info = plan.sample_goal_panel(grid, n_goals, seed, yaw_noise)
        expected = min(n_goals, pairs["feasible"])
        if len(plan.episode_keys(panel)) != expected or sum(e is not None for e in panel) != expected:
            raise RuntimeError("distinct episode count disagrees with the independent pair census")
        for i, ep in enumerate(panel):
            if ep is None:
                continue
            part = components[grid.world_to_cell(ep.start)]
            if (
                ep.goal != i
                or part == 0
                or components[grid.world_to_cell(ep.goal_xy)] != part
                or not plan.MIN_DIST <= np.linalg.norm(ep.goal_xy - ep.start) <= plan.MAX_DIST
                or abs(ep.yaw0 - ep.heading) > yaw_noise + 1e-12
            ):
                raise RuntimeError(f"ineligible episode at request {i}")
        extra["goal_sampling"] = info
    if plan_metrics is not None:
        if panel is None or proxy_sha256 is None:
            raise ValueError("drive verification requires a scene with fill_missing_goals and a hashed proxy")
        extra["verified_drives"] = verify_drives(plan_metrics, panel, info, proxy_sha256)
    rows = _replay(grid, components, n_goals, seed, yaw_noise, panel)
    p = pairs["feasible"] / len(cells) ** 2
    miss = (1 - p) ** TRIES
    return {
        "seed": seed,
        "yaw_noise": yaw_noise,
        "n_goals": n_goals,
        "tries": TRIES,
        "band_m": [plan.MIN_DIST, plan.MAX_DIST],
        "free_cells": len(cells),
        "free_area_m2": round(grid.resolution**2 * len(cells), 6),
        "component_sizes": sorted(np.bincount(components.ravel())[1:].tolist(), reverse=True),
        "eligible_starts": starts,
        "eligible_components": regions,
        "pairs": pairs,
        "feasible_probability": p,
        "miss_probability": miss,
        "all_requests_probability": (1 - miss) ** n_goals,
        "draws": {key: sum(row[key] for row in rows) for key in pairs},
        "requests": rows,
        **extra,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--proxy", type=Path, required=True, help="Completed proxy stage directory")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--default-cut", action="store_true", help="Compare the stage default of 0.10 to the scene cut")
    ap.add_argument("--legacy", action="store_true", help="Audit the original 50-try draw alone")
    ap.add_argument("--plan-metrics", type=Path, help="Verify all four arms using the jepa_plan_eval metrics file")
    args = ap.parse_args()
    if args.legacy and args.plan_metrics:
        ap.error("--plan-metrics checks the scene-enabled panel and cannot be used with --legacy")
    manifest = load_json(args.proxy / "manifest.json")
    if (manifest["stage"], manifest["status"]) != ("proxy", "done"):
        raise ValueError("expected a completed proxy")
    cfg = load_stage_config("jepa_plan_eval", manifest["scene"])
    if not cfg.get("coverage_mask", True):
        raise ValueError("this analysis requires the planning coverage mask")
    program = SceneProgram.load(args.proxy / "scene_program.json")
    points = GaussianSet.load_pt(args.proxy / "splats.pt").means.cpu().numpy()
    cuts = {"scene": float(cfg.get("coverage_min_frac", 0.1))}
    if args.default_cut:
        cuts["default"] = 0.1
    hashes = {name: sha256_file(args.proxy / name) for name in ("manifest.json", "scene_program.json", "splats.pt")}
    results = {}
    for key, cut in cuts.items():
        grid = plan.planning_grid(program, coverage_grid(program, points, min_frac=cut))
        result = audit(
            grid,
            int(cfg["n_goals"]),
            int(cfg.get("seed", 0)),
            float(stage_policy(cfg)["yaw_noise"]),
            fill_missing_goals=bool(cfg.get("fill_missing_goals", False)) and not args.legacy,
            plan_metrics=load_json(args.plan_metrics) if args.plan_metrics and key == "scene" else None,
            proxy_sha256=hashes,
        )
        results[key] = {"coverage_min_frac": cut, **result}
    if args.plan_metrics:
        results["plan_metrics_sha256"] = sha256_file(args.plan_metrics)
    save_json_strict(args.out, {"scene": manifest["scene"], "proxy_sha256": hashes, **results})


if __name__ == "__main__":
    main()
