"""Synthetic S6 evidence. Real cut views and tape projection, fixture stage timings and scores."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
from s6_inputs import posed_export

from world2.capture.synthetic import simroom_program
from world2.common.camera import load_cameras, save_cameras
from world2.common.io import load_json, save_json, sha256_file
from world2.common.paths import Workspace
from world2.eval.s6 import rollout_sources
from world2.kaggle.artifacts import write_manifest
from world2.recon.dataset import ColmapDataset

SCENE = "simroom"
UPSTREAM = {
    "capture": (),
    "recon": ("capture",),
    "proxy": ("capture", "recon"),
    "name_objects": ("capture", "proxy"),
    "rollouts": ("proxy",),
    "jepa_features": ("rollouts",),
    "jepa_train": ("rollouts", "jepa_features"),
    "jepa_plan_eval": ("proxy", "rollouts", "jepa_features", "jepa_train"),
}


def stage_files(ws: Workspace) -> dict[str, dict]:
    return {s: load_json(ws.artifacts / s / SCENE / "manifest.json") for s in [*UPSTREAM, "eval"]}


def seed_stages(
    ws: Workspace,
    *,
    rig: str = "rig",
    spread: float = 0.0,
    solved: int = 5,
    gpu_seconds: float = 3600.0,
    capture_only: bool = False,
) -> dict[str, Any]:
    """Build a five-position private scene. Preserve S5's workspace if a caller seeded it."""
    cap = ws.stage_dir("capture", SCENE)
    index = posed_export(cap, full_layout=True, simroom=capture_only)
    source = load_json(cap / "manifest.json")["config"]["source"]
    source.pop("path")
    cams = {c.name + ".jpg": c for c in load_cameras(cap / "cameras.json")}
    if spread:
        for name, c in cams.items():
            if name.endswith("_v01.jpg"):
                cams[name] = replace(c, t=c.t - c.R @ [spread, 0, 0])
        save_cameras(cap / "cameras.json", list(cams.values()))
    ds = ColmapDataset(cap / "cameras.json", cap / "frames/images", "val", val_every=3)
    assert ds.split_record
    program = simroom_program()
    proxy = ws.stage_dir("proxy", SCENE, create=not capture_only)
    if not capture_only:
        program.save(proxy / "scene_program.json")
        program.save(ws.stage_dir("name_objects", SCENE) / "scene_program.json")
    groups = [
        dict(
            frame_index=i,
            status="supported" if i < solved else "unsupported",
            retained=list(range(12)),
            posed=list(range(12)),
            supported=[0] if i < solved else [],
            spread=spread,
        )
        for i in index.source.sampled
    ]
    registration = dict(
        export_sha256=index.source.export_sha256,
        n_ingested=5,
        n_registered=solved,
        registered_frac=solved / 5,
        solved_ids=list(index.source.sampled[:solved]),
        per_panorama=groups,
        multi_view_groups=5,
        supported_multi_view_groups=solved,
        median_spread=spread,
        max_spread=spread,
    )
    metrics = {
        "capture": dict(
            kind="video",
            projection="equirectangular",
            rig=rig,
            sampled_panoramas=5,
            registered_panoramas=solved,
            registered_frac=solved / 5,
            n_frames=60,
            registered=60,
        ),
        "recon": dict(n_views=2, n_valid_pixels=2048, n_ssim_pixels=2048, psnr=25.1, ssim=0.81),
        "proxy": dict(mask_agreement_median=0.51),
        "name_objects": dict(n_named=7, source_program_sha=program.sha(), program_sha=program.sha()),
        "rollouts": dict(n_rollouts=2),
        "jepa_features": dict(n_rollouts=2, finite=True),
        "jepa_train": dict(improvement_at_h4=0.32),
        "jepa_plan_eval": dict(success_rate=0.65, pose_err_m=0.21),
    }
    origin = {"private": True, "synthetic": True, "cpu_stages": capture_only}
    for stage, parents in UPSTREAM.items():
        if capture_only and stage != "capture":
            continue
        out = ws.stage_dir(stage, SCENE)
        inputs = [
            dict(
                stage=p,
                scene=SCENE,
                status="done",
                commit=load_json(ws.artifacts / p / SCENE / "manifest.json")["commit"],
                manifest_sha256=sha256_file(ws.artifacts / p / SCENE / "manifest.json"),
            )
            for p in parents
        ]
        diagnostics: dict[str, Any] = {}
        cfg: dict[str, Any] = {"scene_meta": origin}
        extra: dict[str, Any] = {}
        if stage == "capture":
            cfg["source"] = source
            diagnostics.update(
                registration=registration,
                preflight=dict(export_sha256=index.source.export_sha256),
                spherical_files={k: sha256_file(cap / k) for k in ("views.json", "cameras.json", "points.npz")},
            )
        else:
            extra["spherical_capture_sha256"] = sha256_file(cap / "manifest.json")
        if stage in ("recon", "proxy", "name_objects"):
            extra["view_split"] = ds.split_record
        if stage == "rollouts":
            diagnostics["replay_sources"] = rollout_sources(out)
        if stage == "proxy":
            if (proxy / "splats.pt").is_file():
                diagnostics["splats_sha256"] = sha256_file(proxy / "splats.pt")
            diagnostics["height_scale"] = dict(
                source="measured",
                camera_height_m=1.0,
                reconstruction_height=1.0,
                capture_sha256=sha256_file(cap / "manifest.json"),
                program_sha256=sha256_file(proxy / "scene_program.json"),
            )
        row = {
            **metrics[stage],
            "projection": "equirectangular",
            "seconds": 5.0 if stage in ("capture", "name_objects") else gpu_seconds,
        }
        if stage == "jepa_plan_eval":
            row["planning"] = dict(
                n_requested_goals=20, n_sampled_goals=20, n_completed_goals=20, n_goals=20, success_rate=0.65
            )
        if stage == "recon":
            row["per_view"] = [
                dict(view=c.name, psnr=25.1, ssim=0.81, n_valid_pixels=1024, n_ssim_pixels=1024) for c in ds.cameras[:2]
            ]
            diagnostics["scored_views"] = row["per_view"]
        save_json(out / "metrics.json", row)
        extra["metrics_sha256"] = sha256_file(out / "metrics.json")
        write_manifest(
            out,
            stage,
            SCENE,
            "done",
            cfg,
            inputs,
            {k: v for k, v in row.items() if k not in {"per_view", "planning"}},
            diagnostics=diagnostics,
            extra=extra,
        )

    def marks(x: float) -> list[dict]:
        return [
            {"frame": name, "xy": cams[name].project(np.array([[x, 1.0, 1.0]]))[0][0].tolist()}
            for name in ("p000001_v00.jpg", "p000003_v00.jpg")
        ]

    return {
        "scene_meta": origin,
        "scale_check": {"name": "private-reference", "metres": 0.5, "a": marks(0.0), "b": marks(0.5)},
        "opening_checks": [
            dict(
                name="private-opening",
                estimated_m=1.01,
                taped_m=1.0,
                uncertainty_m=0.01,
                required_m=0.95,
                edges_visible=True,
                pose_verified=True,
                grid_verified=True,
                route_found=True,
            )
        ],
    }
