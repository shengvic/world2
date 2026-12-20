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
from world2.stages import load_stage_config, run


@pytest.fixture
def solved_scene(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Workspace, dict, dict]:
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
    return ws, proxy_cfg, eval_cfg


@pytest.mark.slow
def test_proxy_scale_reaches_private_eval(solved_scene: tuple[Workspace, dict, dict]) -> None:
    ws, proxy_cfg, eval_cfg = solved_scene
    budget = TimeBudget.unlimited()
    tape = eval_cfg["scale_check"]
    opening = eval_cfg["opening_checks"][0]
    proxy = ws.stage_dir("proxy", "s")
    out = ws.stage_dir("eval", "s")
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


@pytest.mark.slow
def test_mounted_sphere_needs_measured_height(
    tmp_path: Path, solved_scene: tuple[Workspace, dict, dict], monkeypatch: pytest.MonkeyPatch
) -> None:
    # No matching scene file. The only evidence of a spherical walk is the capture itself.
    ws, proxy_cfg, eval_cfg = solved_scene
    budget = TimeBudget.unlimited()
    mount = tmp_path / "mounted"
    (mount / "capture").mkdir(parents=True)
    ws.stage_dir("capture", "s").rename(mount / "capture/s")
    monkeypatch.setenv("WORLD2_INPUT_ROOTS", str(mount))
    (tmp_path / "proxy.yaml").write_text("metric_scale: camera_height\ncamera_height_m: 1.5\n")
    inherited = load_stage_config("proxy", "s", configs_root=tmp_path)
    tape = dict(eval_cfg["scale_check"], metres=0.75)
    proxy = ws.stage_dir("proxy", "s")
    run("proxy", "s", {**proxy_cfg, **inherited}, ws, budget)
    assert run("eval", "s", {"scale_check": tape}, ws, budget)["scale_status"] == "pending"
    assert "height_scale" not in load_json(proxy / "manifest.json").get("diagnostics", {})
    # An explicit measurement can equal the default.
    measured = load_stage_config("proxy", "s", ["camera_height_m=1.5"], tmp_path)
    run("proxy", "s", {**proxy_cfg, **measured}, ws, budget)
    assert run("eval", "s", {"scale_check": tape}, ws, budget)["scale_status"] == "pass"


@pytest.mark.slow
def test_changed_sparse_floor_rejected_before_use(solved_scene: tuple[Workspace, dict, dict]) -> None:
    ws, proxy_cfg, eval_cfg = solved_scene
    budget = TimeBudget.unlimited()
    run("proxy", "s", {**proxy_cfg, "camera_height_m": 2.0}, ws, budget)
    assert run("eval", "s", eval_cfg, ws, budget)["scale_status"] == "pass"
    cap = ws.stage_dir("capture", "s")
    save_npz(cap / "points.npz", xyz=np.ones((160, 3)), rgb=np.ones((160, 3)))
    with pytest.raises(ValueError, match="registration"):
        run("eval", "s", eval_cfg, ws, budget)
    assert not (ws.stage_dir("eval", "s") / "scale_check.json").exists()
    with pytest.raises(ValueError, match="registration"):
        run("proxy", "s", proxy_cfg, ws, budget)
    with pytest.raises(ValueError, match="registration"):
        run("recon", "s", {"max_steps": 1, "renderer": "cpu", "backend": "cpu"}, ws, budget)


@pytest.mark.parametrize("cfg", [{}, {"scale_check": {}}, {"opening_checks": []}])
def test_flat_eval_ignores_spherical_measurements_and_clears_stale_results(tmp_path: Path, cfg: dict) -> None:
    ws = Workspace(tmp_path)
    save_json(
        ws.stage_dir("capture", "s") / "manifest.json", {"status": "done", "config": {"source": {"kind": "video"}}}
    )
    out = ws.stage_dir("eval", "s")
    save_json(out / "scale_check.json", {"length": {"status": "pass"}})
    metrics = run("eval", "s", cfg, ws, TimeBudget.unlimited())
    assert "scale_status" not in metrics
    assert not (out / "scale_check.json").exists()


@pytest.mark.slow
def test_scale_without_height_provenance_stays_pending(solved_scene: tuple[Workspace, dict, dict]) -> None:
    ws, proxy_cfg, eval_cfg = solved_scene
    budget = TimeBudget.unlimited()
    run("proxy", "s", {**proxy_cfg, "camera_height_m": 2.0}, ws, budget)
    proxy = ws.stage_dir("proxy", "s") / "manifest.json"
    prior = load_json(proxy)
    prior["diagnostics"]["height_scale"].pop("source", None)
    save_json(proxy, prior)
    assert run("eval", "s", eval_cfg, ws, budget)["scale_status"] == "pending"
