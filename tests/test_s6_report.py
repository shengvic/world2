"""S6 §§6.8, 6.11. Check the private evidence before releasing aggregate numbers."""

from __future__ import annotations

import json
import shutil
from copy import deepcopy
from pathlib import Path

import pytest
from pydantic import TypeAdapter
from s6_site import SCENE, UPSTREAM, seed_stages, stage_files
from typer.testing import CliRunner

from world2.cli import app
from world2.common.budget import TimeBudget
from world2.common.io import load_json, save_json, sha256_file
from world2.common.paths import Workspace
from world2.eval import report
from world2.eval.scale_check import ScaleResult
from world2.stages import run


@pytest.fixture(scope="module")
def site(tmp_path_factory: pytest.TempPathFactory) -> Workspace:
    ws = Workspace(tmp_path_factory.mktemp("private"))
    cfg = seed_stages(ws)
    run("eval", SCENE, cfg, ws, TimeBudget.unlimited())
    return ws


def evidence(ws: Workspace) -> tuple[dict, ScaleResult]:
    checks = load_json(ws.artifacts / "eval" / SCENE / "scale_check.json")
    return stage_files(ws), TypeAdapter(ScaleResult).validate_json(json.dumps(checks["length"]), strict=True)


def test_spherical_report_identity(site: Workspace) -> None:
    manifests, scale = evidence(site)
    out = site.artifacts / "eval" / SCENE
    assert scale.status == "pass"
    result = report.installation_summary(manifests, scale)
    assert result == load_json(out / "installation.json")
    assert result["status"] == "ready_for_review" and result["field_acceptance"] == "pending"
    assert result["synthetic"] is True and result["projection"] == "equirectangular"
    assert result["sampled"] == result["registered"] == 5
    assert result["train_groups"] == 3 and result["val_groups"] == 2
    assert result["n_views"] == 2 and result["scored_groups"] == 1
    assert result["n_valid_pixels"] == result["n_ssim_pixels"] == 2048
    assert result["gpu_hours"] == 6.0 and len(result["stage_seconds"]) == 9
    assert result["psnr"] == 25.1 and result["ssim"] == 0.81
    assert result["mask_agreement_median"] == 0.51 and result["success_rate"] == 0.65
    assert result["n_completed_goals"] == result["n_requested_goals"] == 20
    assert result["pose_status"] == result["scale_status"] == "pass"
    assert result["ply_review"] == "pending"
    assert {p["stage"] for p in manifests["eval"]["inputs"]} == set(UPSTREAM)
    for p in manifests["eval"]["inputs"]:
        assert p["manifest_sha256"] == sha256_file(site.artifacts / p["stage"] / SCENE / "manifest.json")
    page = (out / "installation.md").read_text()
    assert "360°" in page and "unmasked" in page and "Synthetic" in page
    for secret in (
        str(site.root),
        SCENE,
        "private-reference",
        "private-opening",
        scale.observation.a[0].group[0],
        ".jpg",
    ):
        assert secret not in json.dumps(result) + page


@pytest.mark.parametrize("stage", [*UPSTREAM, "eval"])
def test_incomplete_chain_pending(site: Workspace, stage: str) -> None:
    manifests, scale = evidence(site)
    del manifests[stage]["metrics"]["seconds"]
    result = report.installation_summary(manifests, scale)
    assert result["status"] == "pending" and result["gpu_hours"] is None
    del manifests[stage]
    assert report.installation_summary(manifests, scale)["status"] == "pending"


@pytest.mark.parametrize(
    "bad",
    [
        "source",
        "original",
        "split",
        "support",
        "extra",
        "dependency",
        "old_parent",
        "scene",
        "commit",
        "held_out",
        "duplicate_parent",
        "overlap",
        "score",
        "height",
        "nonfinite",
        "partial",
        "wrong_scale",
        "not_private",
    ],
)
def test_mixed_evidence_stays_pending(site: Workspace, bad: str) -> None:
    from dataclasses import replace

    manifests, scale = evidence(site)
    cap = manifests["capture"]
    rec = manifests["recon"]
    if bad == "source":
        cap["diagnostics"]["registration"]["export_sha256"] = "b" * 64
    elif bad == "original":
        cap["config"]["source"]["provenance"]["original_sha256"] = "a" * 64
    elif bad == "split":
        del manifests["name_objects"]["view_split"]["digest"]
    elif bad == "support":
        rec["metrics"]["n_ssim_pixels"] = 0
    elif bad == "extra":
        manifests["refiner_train"] = deepcopy(rec)
    elif bad == "dependency":
        manifests["eval"]["inputs"].pop()
    elif bad == "old_parent":
        manifests["eval"]["inputs"][1]["manifest_sha256"] = "1" * 64
    elif bad == "scene":
        manifests["eval"]["scene"] = "neighbor"
    elif bad == "commit":
        manifests["eval"]["commit"] = "c" * 40
    elif bad == "held_out":
        rec["diagnostics"]["scored_views"][0]["view"] = "p000001_v00"
    elif bad == "duplicate_parent":
        cap["diagnostics"]["registration"]["solved_ids"][2] = 1
    elif bad == "overlap":
        rec["view_split"]["train"][0] = "p000000_v07.jpg"
    elif bad == "score":
        rec["metrics"]["psnr"] = 55
    elif bad == "height":
        manifests["proxy"]["diagnostics"]["height_scale"]["source"] = "default"
    elif bad == "nonfinite":
        manifests["eval"]["metrics"]["seconds"] = float("nan")
    elif bad == "partial":
        manifests["eval"]["status"] = "partial"
    elif bad == "wrong_scale":
        scale = replace(scale, estimated_m=0.99)
    elif bad == "not_private":
        manifests["eval"]["config"]["scene_meta"]["private"] = False
    result = report.installation_summary(manifests, scale)
    assert result["status"] == "pending" and result["pending"]
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("path", ["/secure/private/location", "secret.mp4", r"C:\private\trip.jpg", "../camera.mov"])
def test_report_privacy(site: Workspace, path: str) -> None:
    manifests, scale = evidence(site)
    manifests["eval"]["metrics"]["note"] = path
    result = report.installation_summary(manifests, scale)
    assert result["status"] == "pending" and "privacy" in result["pending"]
    assert "private" not in json.dumps(result) and "secret" not in json.dumps(result)


def test_ordinary_report_cannot_publish_the_private_index(site: Workspace, tmp_path: Path) -> None:
    out = tmp_path / "page.md"
    source = site.artifacts / "eval" / SCENE / "report.json"
    for args in (["--json", str(source)], ["--artifacts", str(site.artifacts)]):
        result = CliRunner().invoke(app, ["report", "--scene", SCENE, "--out", str(out), *args])
        assert result.exit_code == 2 and "installation" in result.output
        assert not out.exists() and not out.with_suffix(".json").exists()


@pytest.mark.parametrize("stage", [*UPSTREAM, "eval"])
def test_report_rejects_a_private_manifest_before_writing(site: Workspace, tmp_path: Path, stage: str) -> None:
    path = site.artifacts / stage / SCENE / "manifest.json"
    out = tmp_path / "published.md"
    result = CliRunner().invoke(app, ["report", "--scene", SCENE, "--json", str(path), "--out", str(out)])
    assert not out.exists() and not out.with_suffix(".json").exists()
    assert result.exit_code == 2 and "private-reference" not in result.output


@pytest.mark.parametrize("stage", [*UPSTREAM, "legacy_recon"])
def test_report_refuses_private_metrics_without_a_manifest(site: Workspace, tmp_path: Path, stage: str) -> None:
    key = "recon" if stage == "legacy_recon" else stage
    metrics = load_json(site.artifacts / key / SCENE / "metrics.json")
    if stage == "legacy_recon":
        metrics.pop("projection", None)
    root = tmp_path / "isolated"
    save_json(root / key / SCENE / "metrics.json", metrics)
    out = tmp_path / "published.md"
    prior = tmp_path / "prior.json"
    save_json(prior, {"scene": SCENE, "stages": {}})
    embedded = tmp_path / "mixed.json"
    save_json(embedded, {"scene": SCENE, "stages": {key: metrics}})
    for args in (
        ["--artifacts", str(root)],
        ["--json", str(prior), "--add-artifacts", str(root)],
        ["--json", str(embedded)],
    ):
        result = CliRunner().invoke(app, ["report", "--scene", SCENE, "--out", str(out), *args])
        assert not out.exists() and not out.with_suffix(".json").exists()
        assert result.exit_code == 2 and "installation" in result.output


@pytest.mark.parametrize("mode", ["stage", "merge", "merge_stage", "reopen"])
def test_private_report_cannot_be_published_in_parts(site: Workspace, tmp_path: Path, mode: str) -> None:
    partial = tmp_path / "partial"
    shutil.copytree(site.artifacts / "recon", partial / "recon")
    page, index = tmp_path / "output.md", tmp_path / "base.json"
    save_json(index, {"scene": SCENE, "sources": {}, "stages": {}})
    if mode == "stage":
        args = ["--artifacts", str(partial)]
    elif mode == "reopen":
        save_json(index, report.collect(partial, SCENE))
        args = ["--json", str(index)]
    else:
        args = ["--json", str(index), "--add-artifacts", str(site.artifacts if mode == "merge" else partial)]
    result = CliRunner().invoke(app, ["report", "--scene", SCENE, "--out", str(page), *args])
    assert result.exit_code == 2 and "installation" in result.output
    assert not page.exists() and not page.with_suffix(".json").exists()


@pytest.mark.parametrize("name", ["default", "/secure/private/source", "private/site.mp4", "../secret"])
def test_naming_scorer_is_checked_without_publishing_it(site: Workspace, tmp_path: Path, name: str) -> None:
    from world2.common.config import load_yaml
    from world2.common.paths import configs_dir

    ws = Workspace(tmp_path)
    shutil.copytree(site.artifacts, ws.artifacts)
    folder = ws.stage_dir("name_objects", SCENE)
    manifest = load_json(folder / "manifest.json")
    model = load_yaml(configs_dir() / "name_objects.yaml")["clip_model"] if name == "default" else name
    manifest["config"]["clip_model"] = model
    manifest["metrics"]["scorer"] = f"clip:{model}"
    save_json(folder / "metrics.json", manifest["metrics"])
    manifest["metrics_sha256"] = sha256_file(folder / "metrics.json")
    save_json(folder / "manifest.json", manifest)
    run("eval", SCENE, stage_files(ws)["eval"]["config"], ws, TimeBudget.unlimited())
    out = ws.stage_dir("eval", SCENE)
    result = load_json(out / "installation.json")
    assert model not in json.dumps(result) + (out / "installation.md").read_text()
    if name == "default":
        assert result["status"] == "ready_for_review"
    else:
        assert "privacy" in result["pending"]


def test_tape_miss_does_not_become_pending(tmp_path: Path) -> None:
    ws = Workspace(tmp_path)
    cfg = seed_stages(ws)
    cfg["scale_check"]["metres"] = 1.0
    run("eval", SCENE, cfg, ws, TimeBudget.unlimited())
    result = load_json(ws.artifacts / "eval" / SCENE / "installation.json")
    assert result["status"] == result["scale_status"] == "miss"
    assert result["scale_error"] == pytest.approx(0.5)
    assert "scale" in result["misses"]


def test_changed_metrics_are_not_reused(site: Workspace, tmp_path: Path) -> None:
    ws = Workspace(tmp_path)
    shutil.copytree(site.artifacts, ws.artifacts)
    metrics = ws.artifacts / "recon" / SCENE / "metrics.json"
    save_json(metrics, {**load_json(metrics), "psnr": 50.0})
    cfg = stage_files(ws)["eval"]["config"]
    run("eval", SCENE, cfg, ws, TimeBudget.unlimited())
    result = load_json(ws.artifacts / "eval" / SCENE / "installation.json")
    assert result["status"] == "pending" and "metrics" in result["pending"]
    assert result.get("psnr") != 50.0


def test_spherical_outputs_clear_on_flat_eval(tmp_path: Path) -> None:
    ws = Workspace(tmp_path)
    out = ws.stage_dir("eval", SCENE)
    for suffix in ("md", "json"):
        (out / f"installation.{suffix}").write_text("stale")
    run("eval", SCENE, {}, ws, TimeBudget.unlimited())
    assert not list(out.glob("installation.*"))


@pytest.mark.parametrize(
    ("options", "miss"),
    [
        ({"rig": "independent", "spread": 0.02}, None),
        ({"rig": "independent", "spread": 0.02001}, "pose"),
        ({"gpu_seconds": 3600.0001}, "gpu_hours"),
        ({"solved": 4}, "registration"),
    ],
)
def test_separate_measured_targets(tmp_path: Path, options: dict, miss: str | None) -> None:
    ws = Workspace(tmp_path)
    cfg = seed_stages(ws, **options)
    run("eval", SCENE, cfg, ws, TimeBudget.unlimited())
    result = load_json(ws.artifacts / "eval" / SCENE / "installation.json")
    assert result["scale_status"] == "pass"
    assert result["status"] == ("ready_for_review" if miss is None else "miss")
    assert result["misses"] == ([] if miss is None else [miss])
    if miss == "registration":
        assert result["registered_frac"] == 0.8 and result["sampled"] == 5


def test_saved_score_must_agree_with_metrics(tmp_path: Path) -> None:
    ws = Workspace(tmp_path)
    cfg = seed_stages(ws)
    name = ws.stage_dir("name_objects", SCENE) / "manifest.json"
    manifest = load_json(name)
    manifest["metrics"]["n_named"] = 900
    save_json(name, manifest)
    assert manifest["metrics_sha256"] == sha256_file(name.with_name("metrics.json"))
    run("eval", SCENE, cfg, ws, TimeBudget.unlimited())
    result = load_json(ws.artifacts / "eval" / SCENE / "installation.json")
    assert result["status"] == "pending" and "metrics" in result["pending"]
    assert result.get("n_named") != 900


def test_failed_page_write_invalidates_report(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from world2.eval import s6

    ws = Workspace(tmp_path)
    cfg = seed_stages(ws)
    out = ws.stage_dir("eval", SCENE)
    monkeypatch.setattr(s6, "installation_markdown", lambda _: (_ for _ in ()).throw(OSError("out of space")))
    with pytest.raises(OSError, match="out of space"):
        run("eval", SCENE, cfg, ws, TimeBudget.unlimited())
    assert load_json(out / "manifest.json")["status"] == "failed"
    assert not list(out.glob("installation.*"))


def test_handoff_page_carries_units_and_scope(site: Workspace) -> None:
    page = (site.artifacts / "eval" / SCENE / "installation.md").read_text()
    for label in (
        "Held-out panoramas",
        "Scored panoramas",
        "PSNR (dB)",
        "Reference length (m)",
        "GPU-hours",
        "SSIM centres",
        "Provisional",
        "PLY review",
        "ready for review",
    ):
        assert label in page


def test_no_raw_split_values_even_if_digest_is_replaced(site: Workspace) -> None:
    from world2.common.io import sha256_json

    manifests, scale = evidence(site)
    for stage in ("recon", "proxy", "name_objects"):
        manifests[stage]["view_split"]["skipped"] = "/secure/private/media.png"
    manifests["eval"]["diagnostics"]["installation"]["split_sha256"] = sha256_json(manifests["recon"]["view_split"])
    result = report.installation_summary(manifests, scale)
    assert "split" in result["pending"] and "/secure/private" not in json.dumps(result)


def test_invalid_undefined_score_index_stays_pending(site: Workspace) -> None:
    manifests, scale = evidence(site)
    manifests["eval"]["nonfinite_nulls"] = 1
    result = report.installation_summary(manifests, scale)
    assert "metrics" in result["pending"] and result["status"] == "pending"


def test_cpu_fixture_does_not_claim_gpu_hours(site: Workspace) -> None:
    manifests, scale = evidence(site)
    # A CPU label on eval alone cannot silently reclassify the original producers.
    manifests["eval"]["config"]["scene_meta"]["cpu_stages"] = True
    result = report.installation_summary(manifests, scale)
    assert result["status"] == "pending" and "provenance" in result["pending"]
    assert result["gpu_hours"] is None and result["timing_basis"] == "unverified"
    assert result["stage_seconds"]["recon"] == 3600.0


@pytest.mark.parametrize("change", ["missing", "field", "cpu", "missing_source"])
def test_no_reclassifying_a_fixture_at_eval(site: Workspace, tmp_path: Path, change: str) -> None:
    ws = Workspace(tmp_path)
    shutil.copytree(site.artifacts, ws.artifacts)
    cfg = stage_files(ws)["eval"]["config"]
    meta = cfg["scene_meta"]
    if change == "missing":
        del meta["synthetic"]
    elif change == "field":
        meta["synthetic"] = False
    elif change == "cpu":
        meta["cpu_stages"] = True
    else:
        path = ws.stage_dir("name_objects", SCENE) / "manifest.json"
        raw = load_json(path)
        raw["config"].pop("scene_meta", None)
        save_json(path, raw)
    run("eval", SCENE, cfg, ws, TimeBudget.unlimited())
    result = load_json(ws.stage_dir("eval", SCENE) / "installation.json")
    assert result["status"] == "pending" and "provenance" in result["pending"]
    assert result["timing_basis"] == "unverified" and result["gpu_hours"] is None


def test_missing_reference_keeps_geometry_visible(tmp_path: Path) -> None:
    ws = Workspace(tmp_path)
    cfg = seed_stages(ws)
    del cfg["scale_check"]
    run("eval", SCENE, cfg, ws, TimeBudget.unlimited())
    result = load_json(ws.artifacts / "eval" / SCENE / "installation.json")
    assert result["status"] == result["scale_status"] == "pending"
    assert result["registered"] == 5 and result["pose_status"] == "pass"
    assert "scale_error" not in result


@pytest.mark.parametrize("bad", ["inconsistent", "missing", "rate", "none", "auxiliary"])
def test_goal_accounting_and_undefined_auxiliary_score(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad: str
) -> None:
    from world2 import stages

    ws = Workspace(tmp_path)
    cfg = seed_stages(ws)
    stage = "jepa_plan_eval"

    def short_run(ctx: stages.StageContext) -> dict:
        for parent in UPSTREAM[stage]:
            ctx.input(parent)
        planning = dict(n_requested_goals=3, n_sampled_goals=2, n_completed_goals=2, n_goals=2, success_rate=0.5)
        if bad == "inconsistent":
            planning["n_completed_goals"] = 4
        elif bad == "missing":
            del planning["n_requested_goals"]
        elif bad == "rate":
            planning["success_rate"] = 1.0
        elif bad == "none":
            planning.update(n_goals=0, n_completed_goals=0)
        return dict(pose_err_m=0.2, success_rate=0.5, blocked_auroc=float("nan"), planning=planning)

    monkeypatch.setitem(stages.REGISTRY, stage, short_run)
    run(stage, SCENE, {"scene_meta": cfg["scene_meta"]}, ws, TimeBudget.unlimited())
    run("eval", SCENE, cfg, ws, TimeBudget.unlimited())
    out = ws.stage_dir("eval", SCENE)
    result = load_json(out / "installation.json")
    if bad != "auxiliary":
        assert "planning" in result["pending"] and "success_rate" not in result
        return
    manifest = stage_files(ws)[stage]
    json.dumps(manifest, allow_nan=False)
    assert manifest["metrics"]["blocked_auroc"] is None
    assert "metrics.blocked_auroc" in manifest["nonfinite_nulls"]
    assert result["status"] == "ready_for_review" and result["field_acceptance"] == "pending"
    assert result["n_completed_goals"] == result["n_sampled_goals"] == 2
    assert result["n_requested_goals"] == 3 and result["success_rate"] == 0.5
    assert result["undefined_scalars"] == 1
    assert "20 completed goals" in (out / "installation.md").read_text()
