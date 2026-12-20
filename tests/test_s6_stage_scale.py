"""Local synthetic integration of private scale diagnostics after proxy fitting."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from s6_inputs import posed_export

from world2.common.budget import TimeBudget
from world2.common.camera import load_cameras
from world2.common.io import load_json, save_json, save_npz, sha256_file
from world2.common.paths import Workspace
from world2.stages import run


@pytest.mark.slow
def test_proxy_scale_reaches_private_eval(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from world2.proxy import planes

    ws = Workspace(tmp_path)
    cap = ws.stage_dir("capture", "s")
    idx = posed_export(cap, count=5, full_layout=True)
    manifest = load_json(cap / "manifest.json")
    manifest.update(
        metrics={"projection": "equirectangular", "rig": "independent"},
        diagnostics={
            "spherical_files": {k: sha256_file(cap / k) for k in ("views.json", "cameras.json", "points.npz")},
            "registration": {
                "export_sha256": idx.source.export_sha256,
                "solved_ids": list(idx.source.sampled),
                "multi_view_groups": 5,
                "supported_multi_view_groups": 5,
                "median_spread": 0.008,
            },
        },
    )
    save_json(cap / "manifest.json", manifest)
    save_npz(cap / "gt/masks.npz", **{Path(name).stem: np.ones((32, 32), np.int16) for name in idx.frames})
    budget = TimeBudget.unlimited()
    cfg = {"max_steps": 1, "renderer": "cpu", "backend": "cpu", "sh_degree": 0, "val_every": 3}
    run("recon", "s", cfg, ws, budget)
    # This fixture has known camera positions at z=1, in arbitrary reconstruction units.
    monkeypatch.setattr(planes, "fit_floor", lambda *a, **kw: planes.Plane(np.array([0.0, 0.0, 1.0]), 0.0, 100))
    proxy_cfg = {
        "align": "floor",
        "metric_scale": "camera_height",
        "renderer": "cpu",
        "segmenter": "synthetic",
        "n_render_views": 1,
    }
    proxy = ws.stage_dir("proxy", "s")
    out = ws.stage_dir("eval", "s")
    cams = {cam.name + ".jpg": cam for cam in load_cameras(cap / "cameras.json")}

    def marks(x: float) -> list[dict]:
        frames = ["p000001_v00.jpg", "p000004_v00.jpg"]
        return [{"frame": name, "xy": cams[name].project(np.array([[x, 1.0, 1.0]]))[0][0].tolist()} for name in frames]

    tape = {"name": "reference", "metres": 1.0, "a": marks(0.0), "b": marks(0.5)}
    opening = {
        "name": "north",
        "taped_m": 1.0,
        "estimated_m": 1.0,
        "uncertainty_m": 0.02,
        "required_m": 0.95,
        "edges_visible": True,
        "pose_verified": True,
        "grid_verified": True,
        "route_found": True,
    }
    eval_cfg = {
        "scene_meta": {"private": True},
        "scale_check": tape,
        "opening_checks": [opening, {**opening, "name": "east", "edges_visible": False}],
    }
    unscaled = run("proxy", "s", proxy_cfg, ws, budget)
    assert unscaled["metric_scale"] == pytest.approx(1.0)
    assert run("eval", "s", eval_cfg, ws, budget)["scale_status"] == "pending"

    run("proxy", "s", {**proxy_cfg, "camera_height_m": 2.0}, ws, budget)
    before = sha256_file(proxy / "scene_program.json")
    metrics = run("eval", "s", eval_cfg, ws, budget)
    assert metrics["scale_status"] == "pass" and metrics["scale_error"] == pytest.approx(0, abs=1e-10)
    evidence = load_json(out / "scale_check.json")
    assert evidence["length"]["estimated_m"] == pytest.approx(1.0)
    assert evidence["median_spread_m"] == pytest.approx(0.016)
    assert evidence["spread_status"] == "pass"
    assert evidence["opening_status"] == "unresolved"
    missing = dict(eval_cfg, opening_checks=[])
    run("eval", "s", missing, ws, budget)
    assert load_json(out / "scale_check.json")["opening_status"] == "pending"
    assert [o["status"] for o in evidence["openings"]] == ["supported", "unresolved"]
    wrong = {**eval_cfg, "scale_check": {**tape, "metres": 2.0}}
    assert run("eval", "s", wrong, ws, budget)["scale_status"] == "miss"
    assert sha256_file(proxy / "scene_program.json") == before
    assert load_json(out / "scale_check.json")["length"]["scale_error"] == pytest.approx(0.5)
    # Even a correct independent length cannot rescue excessive fallback spread.
    run("proxy", "s", {**proxy_cfg, "camera_height_m": 3.0}, ws, budget)
    cfg_wide = {**eval_cfg, "scale_check": {**tape, "metres": 1.5}, "opening_checks": [opening]}
    assert run("eval", "s", cfg_wide, ws, budget)["scale_status"] == "pass"
    excess = load_json(out / "scale_check.json")
    assert excess["spread_status"] == "miss"
    assert excess["openings"][0]["status"] == "unresolved"
    program = load_json(proxy / "scene_program.json")
    program["world_T_recon"][0][3] += 1.0
    save_json(proxy / "scene_program.json", program)
    with pytest.raises(ValueError, match=r"transform|program"):
        run("eval", "s", eval_cfg, ws, budget)
