"""Offline 2 x 11 phone sweep. Same body, 10 cm grid, coverage before inflation, true-pose A* control."""

import argparse
import hashlib
import json
import logging
from pathlib import Path

import cv2
import numpy as np
import torch

from world2.eval.navigation_baseline import execute_astar
from world2.eval.planning_eval import planning_grid, sample_episodes
from world2.proxy.compile_mjcf import builtin_body_top
from world2.proxy.program import SceneProgram
from world2.sim.occupancy import coverage_grid, occupancy_from_program
from world2.stages import load_stage_config


def sweep(source: Path, out: Path) -> None:
    if out.exists():
        raise FileExistsError("use a new output file")
    out.parent.mkdir(parents=True, exist_ok=True)
    p = SceneProgram.load(source / "scene_program.json")
    xyz = torch.load(source / "splats.pt", map_location="cpu", weights_only=True)["tensors"]["means"].numpy()
    cfg = load_stage_config("jepa_plan_eval", "living_room", [])
    assert cfg["coverage_min_frac"] == load_stage_config("rollouts", "living_room", [])["coverage_min_frac"] == 0.005
    keep = [o.id for o in p.objects if o.mobility != "static"]
    radius = p.robots[0].radius + 0.05
    top = builtin_body_top(p.robots[0])
    assert len(keep) == 10 and np.isclose(top, 0.40) and np.isclose(radius, 0.35)
    coarse = coverage_grid(p, xyz, min_frac=0.1)
    cuts = [0.1, 0.075, 0.05, 0.035, 0.025, 0.02, 0.015, 0.01, 0.008, 0.006, 0.005]

    def grid(cut, height):
        cov = coverage_grid(p, xyz, resolution=0.10, min_frac=cut)
        result = occupancy_from_program(
            p, 0.1, inflate=radius, blocked=cov, z_band=(-np.inf, top) if height else None, always=keep
        )
        if not height:
            assert np.array_equal(result.occupied, planning_grid(p, cov).occupied)
        return result

    def sample(g, seed):
        return [e for e in sample_episodes(g, cfg["n_goals"], seed, cfg["yaw_noise"], 1.0, 3.0) if e is not None]

    def run(g, episodes):
        values = [
            execute_astar(
                p,
                g,
                e.start,
                e.goal_xy,
                e.yaw0,
                fps=12,
                max_frames=2 * cfg["max_steps"],
                goal_radius=cfg["goal_radius"],
            )
            for e in episodes
        ]
        return dict(
            asked=len(episodes),
            reachable=sum(int(v["reachable"]) for v in values),
            successful=sum(int(v["success"]) for v in values),
            blocked_moves=sum(v["n_blocked_moves"] for v in values),
        )

    base = grid(0.005, False)
    fixed = sample(base, 0)
    assert len(fixed) == 20
    # The fixed routes are selected by C3 B. Do not rank the alternative solely on that panel.
    report = {
        "scene": "living_room",
        "seeds": list(range(100)),
        "radius_with_margin": radius,
        "body_top": top,
        "cell": 0.1,
        "n_goals": 20,
        "thresholds": cuts,
        "fps": 12,
        "control_frames": 80,
        "goal_radius": cfg["goal_radius"],
        "sha256": {
            fn: hashlib.sha256((source / fn).read_bytes()).hexdigest() for fn in ["scene_program.json", "splats.pt"]
        },
        "rows": [],
    }
    print("cut height area under_old_cut largest sampled0 complete_seeds A*_own A*_on_B", flush=True)
    for cut in cuts:
        for height in (False, True):
            g = grid(cut, height)
            free = ~g.occupied
            labels = cv2.connectedComponents(free.astype(np.uint8), connectivity=4)[1]
            biggest = int(max(np.bincount(labels.ravel())[1:], default=0))
            seen = [len(sample(g, s)) for s in range(100)]
            own = sample(g, 0)
            control = run(g, own)
            paired = run(g, fixed)
            row = dict(
                cut=cut,
                height=height,
                free_cells=int(free.sum()),
                weak_cells=int((free & coarse.occupied).sum()),
                largest=biggest,
                sampled=seen,
                n_full=seen.count(20),
                own=control,
                frozen_B=paired,
            )
            report["rows"].append(row)
            print(
                cut,
                height,
                row["free_cells"] / 100,
                row["weak_cells"] / 100,
                biggest / 100,
                seen[0],
                seen.count(20),
                control["successful"],
                paired["successful"],
                flush=True,
            )

    out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proxy", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    logging.disable(logging.WARNING)
    sweep(args.proxy, args.out)
