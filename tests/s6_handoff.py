"""Generate a private, clearly synthetic S6 handoff with the stock S5 exporter."""

from __future__ import annotations

import argparse
from pathlib import Path

from s6_site import SCENE, UPSTREAM, seed_stages

from world2.common.budget import TimeBudget
from world2.common.io import load_json, save_json, save_npz, sha256_file, sha256_json
from world2.common.paths import Workspace
from world2.installation import viewer_inventory_sha256
from world2.stages import load_stage_config, run
from world2.viewer.bundle import export_bundle
from world2.viewer.workspace import make_simroom_workspace

IDENTITY = {"site_id": "s01", "zone_id": "z01", "revision_id": "r01"}


def survey() -> dict:
    return {
        **IDENTITY,
        "origin_xy_m": [-1.5, -1.0],
        "cell_m": 1.0,
        "requested": [[x, y] for y in range(2) for x in range(3)],
        "cells": [
            {"xy": [0, 0], "state": "observed", "views": ["p000001_v00.jpg"], "landmarks": ["corner-a"]},
            {"xy": [1, 0], "state": "observed", "views": ["p000003_v00.jpg"], "openings": ["private-opening"]},
            {
                "xy": [2, 0],
                "state": "observed",
                "views": ["p000004_v00.jpg"],
                "uncertain_objects": [1],
                "reason": "Object boundary uncertain",
                "next_action": "Check from the side",
            },
            {"xy": [0, 1], "state": "masked", "reason": "Nadir exclusion", "next_action": "Offset the loop"},
            {"xy": [1, 1], "state": "inaccessible", "reason": "Partition", "next_action": "Request access"},
            {"xy": [2, 1], "state": "unknown", "reason": "No coverage", "next_action": "Inspect on return"},
        ],
    }


def bind_review(record: dict) -> None:
    record["review"]["candidate_sha256"] = sha256_json({k: v for k, v in record.items() if k != "review"})


def _cpu_stages(ws: Workspace, origin: dict[str, bool]) -> None:
    """Use actual stage writers with supplied poses, known splats and per-camera object masks."""
    from world2.capture.synthetic import SimRoomSpec, make_simroom, render_views
    from world2.common.camera import load_cameras
    from world2.render.backend import CpuSplatRenderer

    cap = ws.stage_dir("capture", SCENE)
    room = make_simroom(SimRoomSpec(spacing=0.2, n_ring=2, n_corner=0))
    cams = load_cameras(cap / "cameras.json")
    gt = cap / "gt"
    room.gaussians.save_pt(gt / "splats.pt")
    room.program.save(gt / "scene_program.json")
    _, _, masks = render_views(room.gaussians, cams, CpuSplatRenderer(), room.id_list)
    assert masks is not None
    save_npz(gt / "masks.npz", **{c.name: m for c, m in zip(cams, masks, strict=True)})
    for stage in UPSTREAM:
        if stage == "capture":
            continue
        cfg = load_stage_config(stage, SCENE, None)
        cfg["scene_meta"] = origin
        cfg["device"] = "cpu"
        if stage == "recon":
            cfg.update(max_steps=1, renderer="cpu", max_val_views=3, val_every=3, lpips=False)
        elif stage == "proxy":
            cfg.update(align="floor", camera_height_m=1.0, camera_height_source="measured", n_render_views=1)
        elif stage == "name_objects":
            cfg["scorer"] = "colour"
        elif stage == "jepa_train":
            cfg["train"].update(steps=12, log_every=6, checkpoint_every=6)
        result = run(stage, SCENE, cfg, ws, TimeBudget.unlimited())
        assert result.get("complete", True), stage


def build_site(
    root: Path, viewer_dist: Path, *, tape_m: float = 0.5, opening_m: float = 1.01, cpu_stages: bool = False
) -> dict:
    viewer_sha = viewer_inventory_sha256(viewer_dist)
    root.mkdir(parents=True, exist_ok=False)
    ws = Workspace(root) if cpu_stages else make_simroom_workspace(root)
    cfg = seed_stages(ws, capture_only=cpu_stages)
    if cpu_stages:
        _cpu_stages(ws, cfg["scene_meta"])
    cfg["scale_check"]["metres"] = tape_m
    cfg["opening_checks"][0]["estimated_m"] = opening_m
    cap = ws.stage_dir("capture", SCENE)
    manifest = load_json(cap / "manifest.json")
    source = manifest["config"]["source"]["provenance"]
    save_json(root / "survey.json", survey())
    binding = {**IDENTITY, "survey_sha256": sha256_file(root / "survey.json")}
    cfg["installation"] = {**binding, "viewer_inventory_sha256": viewer_sha}
    run("eval", SCENE, cfg, ws, TimeBudget.unlimited())
    out = ws.stage_dir("eval", SCENE)
    bundle = export_bundle(SCENE, ws, root / "replay", viewer_dist=viewer_dist, media=False, rollouts=2)
    record = {
        "schema": "world2.site-revision/1",
        **binding,
        "parent": None,
        "scene": SCENE,
        "synthetic": True,
        "capture": {
            "captured_at": "2025-01-02T10:00:00Z",
            "method": "stitched-360",
            "operator_role": "fixture",
            "camera": "virtual",
            "lens": "spherical",
            "camera_height_m": 1.0,
            "original_sha256": source["original_sha256"],
            "export_sha256": source["export_sha256"],
            "views_sha256": sha256_file(cap / "views.json"),
        },
        "permission": {
            "scope": ["record", "store", "process", "private_review"],
            "operator_role": "fixture",
            "reviewers": ["reviewer-a"],
            "valid_from": "2025-01-01T00:00:00Z",
            "retain_until": "2099-01-01T00:00:00Z",
            "withdrawn": False,
        },
        "approved_cells": [[0, 0], [1, 0]],
        "omitted_area_m2": 4.0,
        "opening_decisions": {"private-opening": "simulated_route"},
        "effort": {
            "minutes_by_stage": {"setup": 2.0, "capture": 4.0, "processing": 11.0, "review": 7.0},
            "retakes": [{"minutes": 3.0, "reason": "Blur", "return_visit": True, "cost_minor": 200}],
            "return_visits": 1,
            "total_minutes": 27.0,
            "cost": {"currency": "USD", "basis": "Fixture rates per attempt", "base_minor": 1200, "total_minor": 1400},
        },
        "artifacts": {
            "manifests": {s: sha256_file(ws.stage_dir(s, SCENE) / "manifest.json") for s in [*UPSTREAM, "eval"]},
            "program_sha256": sha256_file(ws.stage_dir("proxy", SCENE) / "scene_program.json"),
            "bundle_sha256": sha256_file(bundle / "bundle.json"),
            "summary_sha256": sha256_file(out / "installation.json"),
            "page_sha256": sha256_file(out / "installation.md"),
            "measurements_sha256": sha256_file(out / "scale_check.json"),
        },
        "review": {
            "reviewer": "reviewer-a",
            "at": "2025-01-02T15:00:00Z",
            "decision": "simulation_only",
            "replay_opened": True,
            "operator_visible": False,
            "privacy_checked": True,
            "reason": "Fixture decision limited to the two observed cells",
        },
    }
    bind_review(record)
    save_json(root / "revision.json", record)
    return record


if __name__ == "__main__":
    from world2.installation import SiteRevision, validate_revision

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--viewer-dist", type=Path, default=Path("viewer/dist"))
    parser.add_argument("--cpu-stages", action="store_true", help="Run the CPU stages after a posed SimRoom capture")
    args = parser.parse_args()
    build_site(args.out, args.viewer_dist, cpu_stages=args.cpu_stages)
    check = validate_revision(SiteRevision.read(args.out / "revision.json"), args.out)
    print(check)
    raise SystemExit(0 if check.ok else 1)
