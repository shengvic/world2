"""S4 report parts and gates: the private page, the capture section, the GPU-hours sum and the five logged
`S4.*` gates (S4 §6.5, rulings 26–30). Workspaces are written as manifests in `tmp_path`; no stage chain runs."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml
from typer.testing import CliRunner

from world2.cli import app
from world2.common.budget import TimeBudget
from world2.common.config import load_yaml
from world2.common.io import save_json
from world2.common.paths import Workspace
from world2.eval import acceptance_report as ar
from world2.eval import report as rp
from world2.eval.gates import Gate, load_register
from world2.kaggle.artifacts import write_manifest
from world2.stages import run

ROOT = Path(__file__).resolve().parents[1]
CLEAN = {"commit": "abc123", "when": "2026-11-26T00:00:00+00:00", "dirty": False}
SCENE = "den"
CLIPS = ["data/captures/den/IMG_0001.MOV", "data/captures/den/IMG_0002.MOV", "data/captures/den/IMG_0003.MOV"]
DEVICE = "iPhone 15, main camera"
NUMBERS_ONLY = "Numbers only: the scene file sets `private: true`; no image of the place is published (ADR-025)."
MEDIA_SUFFIXES = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".mp4", ".mov", ".ply", ".splat", ".pt"}
S4_IDS = ["S4.gpu_hours", "S4.real_reloc_position", "S4.real_reloc_rotation", "S4.registered_frac", "S4.scale_error"]


def _stage(art: Path, stage: str, metrics: dict[str, Any], config: dict[str, Any] | None = None,
           status: str = "done", scene: str = SCENE) -> Path:  # fmt: skip
    """`<art>/<stage>/<scene>/` with `metrics.json` and a manifest whose metrics are `metrics`."""
    d = art / stage / scene
    d.mkdir(parents=True, exist_ok=True)
    save_json(d / "metrics.json", metrics)
    write_manifest(d, stage, scene, status, config or {}, [], metrics)
    return d


def _capture(art: Path, source: dict[str, Any] | None = None, metrics: dict[str, Any] | None = None,
             scene: str = SCENE) -> Path:  # fmt: skip
    src = source if source is not None else {"kind": "video", "paths": list(CLIPS), "device": DEVICE}
    m = metrics if metrics is not None else {
        "n_clips": 3, "registered_frac": 0.9722, "n_models": 1, "camera_model": "OPENCV",
        "max_distortion_px": 41.27, "undistorted": True, "valid_area_frac": 0.93, "seconds": 5400.0,
    }  # fmt: skip
    return _stage(art, "capture", m, {"source": src, "scene_meta": {"private": True}}, scene=scene)


def _configs(tmp_path: Path) -> Path:
    """A configs root whose `kaggle/<stage>.yaml` name an accelerator for recon, rollouts, reloc_real and the two
    stages outside a scene's chain, and none for eval, capture and fetch_data."""
    root = tmp_path / "configs"
    (root / "kaggle").mkdir(parents=True)
    accel = {"recon": "NvidiaTeslaT4", "rollouts": "NvidiaTeslaT4", "reloc_real": "NvidiaTeslaT4",
             "smoke": "NvidiaTeslaT4", "synthetic_dense_alignment": "NvidiaTeslaT4",
             "eval": None, "capture": None, "fetch_data": None}  # fmt: skip
    for stage, acc in accel.items():
        (root / "kaggle" / f"{stage}.yaml").write_text(yaml.safe_dump({"accelerator": acc, "timeout_s": 3600}))
    return root


def _report_with_tiles() -> dict[str, Any]:
    """A report whose stage metrics name image and video files (strings the metrics tables would print)."""
    return {
        "scene": SCENE,
        "generated": {"commit": "abc123def4567890", "when": "2026-11-26T00:00:00+00:00"},
        "stages": {
            "recon": {"psnr": 24.1, "tiles": "renders/tile_000.png", "orbit": "renders/orbit.mp4"},
            "refiner_probe": {"grid": {"path": "sample_grid.jpg", "n": 4}},
        },
        "sources": {"recon": {"path": "artifacts/recon/den/metrics.json", "kernel": None, "status": "done"}},
    }


# --- the private page ---------------------------------------------------------------------------------


def test_private_page_has_no_image_reference() -> None:
    rep = _report_with_tiles()
    private = rp.to_markdown(rep, private=True)
    for needle in ("![", ".png", ".jpg", ".mp4", "images and commentary"):
        assert needle not in private, needle
    assert NUMBERS_ONLY in private
    assert "| psnr | 24.1 |" in private and "| grid.n | 4 |" in private  # numbers stay
    public = rp.to_markdown(rep)  # no `private` argument: the page every scene got before S4
    assert NUMBERS_ONLY not in public and ".png" in public and "images and commentary" in public
    assert rp.to_markdown(rep, private=False) == public


def test_report_marked_private_renders_numbers_only() -> None:
    rep = {**_report_with_tiles(), "private": True}
    page = rp.to_markdown(rep)
    assert NUMBERS_ONLY in page and ".png" not in page and "images and commentary" not in page


def _tracked() -> list[str]:
    out = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True).stdout
    return [p for p in out.decode("utf-8").split("\0") if p]


def test_private_scenes_have_no_tracked_image() -> None:
    private = sorted(p.stem for p in (ROOT / "configs" / "scene").glob("*.yaml") if load_yaml(p).get("private") is True)
    assert private, "no scene file sets private: true"
    tracked = _tracked()
    for scene in private:
        listed = subprocess.run(["git", "ls-files", f"docs/results/{scene}/"], cwd=ROOT, capture_output=True,
                                text=True, check=True).stdout  # fmt: skip
        assert listed.strip() == "", listed
        media = [p for p in tracked if scene in p and Path(p).suffix.lower() in MEDIA_SUFFIXES]
        assert media == [], media


# --- the capture section ------------------------------------------------------------------------------


def test_capture_section_names_source_and_lens(tmp_path: Path) -> None:
    art = tmp_path / "artifacts"
    _capture(art)
    _stage(art, "recon", {"psnr": 24.1, "seconds": 3600.0})
    cap = rp.collect_capture(art, SCENE)
    assert cap is not None
    assert cap["source"] == "own clips (3)" and cap["kind"] == "video" and cap["n_clips"] == 3
    assert cap["device"] == DEVICE and cap["camera_model"] == "OPENCV" and cap["undistorted"] is True
    assert (cap["registered_frac"], cap["max_distortion_px"], cap["valid_area_frac"]) == (0.9722, 41.27, 0.93)
    rep = rp.collect(art, SCENE, configs_root=_configs(tmp_path))
    assert rep["capture"] == cap
    page = rp.to_markdown(rep)
    assert "## Capture" in page
    assert "Source: own clips (3)" in page
    assert f"Device: {DEVICE} (as stated in the scene file)" in page
    assert "Lens: OPENCV, largest distortion 41.3 px, undistorted: yes" in page
    assert "Registered: 97.2 % of ingested frames" in page
    blob = page + json.dumps(rep)
    for path in CLIPS:
        assert path not in blob and Path(path).name not in blob, path
    assert "data/captures" not in blob


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ({"kind": "video", "path": "data/captures/den/IMG_0001.MOV"}, "own clip"),
        ({"kind": "capture", "capture": "CAP-0007"}, "registered clip CAP-0007"),
        ({"kind": "photos", "path": "data/captures/den/photos"}, "own photos"),
    ],
)
def test_capture_source_text_never_a_path(tmp_path: Path, source: dict[str, Any], expected: str) -> None:
    art = tmp_path / "artifacts"
    _capture(art, source=source, metrics={"registered_frac": 1.0, "camera_model": "PINHOLE"})
    cap = rp.collect_capture(art, SCENE)
    assert cap is not None and cap["source"] == expected
    assert cap["n_clips"] == 1 and cap["device"] is None
    page = rp.to_markdown({"scene": SCENE, "generated": {}, "stages": {}, "sources": {}, "capture": cap})
    assert f"Source: {expected}" in page and "Device:" not in page and "data/captures" not in page


def test_capture_section_absent_without_manifest(tmp_path: Path) -> None:
    art = tmp_path / "artifacts"
    _stage(art, "recon", {"psnr": 24.1})
    assert rp.collect_capture(art, SCENE) is None
    rep = rp.collect(art, SCENE, configs_root=_configs(tmp_path))
    assert "capture" not in rep and "private" not in rep
    assert "## Capture" not in rp.to_markdown(rep)


def test_page_unchanged_without_capture_and_gpu_stage(tmp_path: Path) -> None:
    """No capture manifest, no accelerator stage with `metrics.seconds`: the page is the page of the report
    without the new keys."""
    art = tmp_path / "artifacts"
    _stage(art, "recon", {"psnr": 24.1})
    _stage(art, "proxy", {"n_objects": 7})
    rep = rp.collect(art, SCENE, configs_root=_configs(tmp_path))
    assert rep["gpu_hours"]["per_stage"] == {} and rep["gpu_hours"]["total"] == 0.0
    assert rep["gpu_hours"]["not_found"] == ["recon", "rollouts", "reloc_real"]
    old = {k: rep[k] for k in ("scene", "generated", "stages", "sources")}
    page = rp.to_markdown(rep)
    assert page == rp.to_markdown(old)
    assert "## GPU-hours" not in page


# --- GPU-hours (ruling 30) ----------------------------------------------------------------------------


def test_gpu_hours_sums_accelerator_stages(tmp_path: Path) -> None:
    art = tmp_path / "artifacts"
    _stage(art, "recon", {"psnr": 24.1, "seconds": 3600.0})
    _stage(art, "eval", {"n_stages": 2, "seconds": 600.0})
    _stage(art, "reloc_real", {"median_position_m": 0.05, "seconds": 1800.0})
    _stage(art, "smoke", {"ok": True, "seconds": 7200.0})
    configs = _configs(tmp_path)
    gh = rp.gpu_hours(art, SCENE, configs)
    assert gh["total"] == 1.5
    assert gh["per_stage"] == {"recon": 1.0, "reloc_real": 0.5}
    assert "eval" not in gh["per_stage"] and "smoke" not in gh["per_stage"]
    assert gh["not_found"] == ["rollouts"]
    assert "metrics.seconds" in gh["rule"] and "not Kaggle" in gh["rule"]
    rep = rp.collect(art, SCENE, configs_root=configs)
    assert rep["gpu_hours"] == gh
    page = rp.to_markdown(rep)
    assert "## GPU-hours" in page
    assert "| recon | 1.0000 |" in page and "| reloc_real | 0.5000 |" in page and "| **total** | **1.5000** |" in page
    assert "Not found (listed, not counted): rollouts" in page
    assert "not Kaggle's quota unit" in page and "under-counted" in page


def test_gpu_hours_failed_stage_is_listed_not_counted(tmp_path: Path) -> None:
    art = tmp_path / "artifacts"
    _stage(art, "recon", {"seconds": 3600.0})
    _stage(art, "rollouts", {"error": "RuntimeError('boom')"}, status="failed")
    gh = rp.gpu_hours(art, SCENE, _configs(tmp_path))
    assert gh["per_stage"] == {"recon": 1.0} and gh["not_found"] == ["rollouts", "reloc_real"]


def test_gpu_hours_total_sums_unrounded_values(tmp_path: Path) -> None:
    art = tmp_path / "artifacts"
    for stage in ("recon", "rollouts", "reloc_real"):
        _stage(art, stage, {"seconds": 1.0})
    gh = rp.gpu_hours(art, SCENE, _configs(tmp_path))
    assert gh["per_stage"] == {"recon": 0.0003, "rollouts": 0.0003, "reloc_real": 0.0003}
    assert gh["total"] == 0.0008 and gh["not_found"] == []


def test_gpu_hours_manifest_not_a_mapping_is_not_found(tmp_path: Path) -> None:
    """A manifest whose top level is a JSON list is listed under `not_found`, like a missing one."""
    art = tmp_path / "artifacts"
    _stage(art, "recon", {"seconds": 3600.0})
    (art / "rollouts" / SCENE).mkdir(parents=True)
    (art / "rollouts" / SCENE / "manifest.json").write_text(json.dumps([{"metrics": {"seconds": 60.0}}]))
    gh = rp.gpu_hours(art, SCENE, _configs(tmp_path))
    assert gh["per_stage"] == {"recon": 1.0} and gh["not_found"] == ["rollouts", "reloc_real"]


def test_gpu_hours_reads_the_pulled_layout(tmp_path: Path) -> None:
    """`kaggle kernels output` nests the stage under `<root>/<stage>/<scene>/artifacts/<stage>/<scene>/`."""
    art = tmp_path / "pulled"
    _stage(art / "recon" / SCENE / "artifacts", "recon", {"seconds": 7200.0})
    gh = rp.gpu_hours(art, SCENE, _configs(tmp_path))
    assert gh["per_stage"] == {"recon": 2.0}


# --- eval stage and CLI pass `private` ----------------------------------------------------------------


def test_stage_eval_passes_private_from_scene_meta(tmp_path: Path) -> None:
    ws = Workspace(tmp_path)
    _stage(ws.artifacts, "recon", {"psnr": 24.1, "tiles": "renders/tile_000.png"})
    run("eval", SCENE, {"scene_meta": {"private": True}}, ws, TimeBudget())
    page = (ws.artifacts / "eval" / SCENE / "report.md").read_text(encoding="utf-8")
    assert NUMBERS_ONLY in page and ".png" not in page
    assert json.loads((ws.artifacts / "eval" / SCENE / "report.json").read_text())["private"] is True


def test_stage_eval_without_private_has_no_key(tmp_path: Path) -> None:
    ws = Workspace(tmp_path)
    _stage(ws.artifacts, "recon", {"psnr": 24.1})
    run("eval", SCENE, {}, ws, TimeBudget())
    assert "private" not in json.loads((ws.artifacts / "eval" / SCENE / "report.json").read_text())
    assert NUMBERS_ONLY not in (ws.artifacts / "eval" / SCENE / "report.md").read_text(encoding="utf-8")


@pytest.mark.parametrize(("scene", "private"), [("living_room", True), (SCENE, False)])
def test_report_command_reads_private_from_the_scene_file(tmp_path: Path, scene: str, private: bool) -> None:
    art = tmp_path / "artifacts"
    _capture(art, scene=scene)
    _stage(art, "recon", {"psnr": 24.1, "tiles": "renders/tile_000.png"}, scene=scene)
    out = tmp_path / "page" / f"{scene}.md"
    result = CliRunner().invoke(app, ["report", "--artifacts", str(art), "--scene", scene, "--out", str(out)])
    assert result.exit_code == 0, result.output
    page = out.read_text(encoding="utf-8")
    assert (NUMBERS_ONLY in page) is private and (".png" in page) is not private
    assert "Source: own clips (3)" in page and "data/captures" not in page


@pytest.mark.parametrize(("scene", "private"), [("living_room", True), (SCENE, False)])
def test_report_command_json_records_private(tmp_path: Path, scene: str, private: bool) -> None:
    """Re-rendering a pulled `report.json` (`--json`) for a private scene writes `private: true` into the saved
    `<out>.json`, so a later render from that file alone is numbers only too."""
    pulled = tmp_path / "report.json"
    save_json(pulled, {**_report_with_tiles(), "scene": scene})
    out = tmp_path / "page" / f"{scene}.md"
    result = CliRunner().invoke(app, ["report", "--json", str(pulled), "--scene", scene, "--out", str(out)])
    assert result.exit_code == 0, result.output
    saved = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
    assert (saved.get("private") is True) is private and ("private" in saved) is private
    again = rp.to_markdown(saved)
    assert (NUMBERS_ONLY in again) is private and (".png" in again) is not private


# --- the S4 gates -------------------------------------------------------------------------------------


def _committed(*ids: str) -> list[Gate]:
    by_id = {g.id: g for g in load_register(ROOT / "configs" / "gates.yaml")}
    return [by_id[i] for i in ids]


def test_s4_gates_in_register() -> None:
    gates = {g.id: g for g in load_register(ROOT / "configs" / "gates.yaml") if g.id.startswith("S4.")}
    assert sorted(gates) == S4_IDS
    expected = {
        "S4.registered_frac": ("capture", ">=", 0.9, "capture_manifest", "metrics.registered_frac"),
        "S4.real_reloc_position": ("reloc_real", "<=", 0.10, "real_reloc", "median_position_m"),
        "S4.real_reloc_rotation": ("reloc_real", "<=", 5.0, "real_reloc", "median_rotation_deg"),
        "S4.scale_error": ("scale_check", "<=", 0.10, "scale_check", "scale_error"),
        "S4.gpu_hours": ("capture", "<=", 6.0, "eval_report", "gpu_hours.total"),
    }
    for gate_id, (stage, comparator, threshold, source, key) in expected.items():
        g = gates[gate_id]
        assert (g.milestone, g.scope, g.requires_stage) == ("S4", "scene", stage), gate_id
        assert (g.comparator, g.threshold) == (comparator, threshold), gate_id
        assert g.binding is False and g.learned_model is False, gate_id
        assert (g.evidence.source, g.evidence.key) == (source, key), gate_id
        assert "[estimate]" in g.text and "logged until an ADR" in g.text, gate_id


def _map(tmp_path: Path, stages: list[str]) -> ar.EvidenceMap:
    data = {
        "scene": SCENE,
        "kind": "real",
        "stages": stages,
        "synthetic": "simroom",
        "sources": {
            "capture_manifest": {"path": f"capture/{SCENE}/manifest.json", "base": "evidence"},
            "scale_check": {"path": f"scale_check/{SCENE}/metrics.json", "base": "evidence"},
            "eval_report": {"path": f"eval/{SCENE}/report.json", "base": "evidence"},
        },
    }
    path = tmp_path / f"{SCENE}.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    return ar.load_evidence_map(path)


def _sim(tmp_path: Path) -> ar.EvidenceMap:
    path = tmp_path / "simroom.yaml"
    path.write_text(yaml.safe_dump({"scene": "simroom", "kind": "synthetic", "stages": ["proxy"],
                                    "synthetic": None, "sources": {}}))  # fmt: skip
    return ar.load_evidence_map(path)


def _build(tmp_path: Path, gate_id: str, stages: list[str]) -> dict[str, Any]:
    ev = tmp_path / "ev"
    context = ar.Context(evidence_root=ev, repo_root=tmp_path, attestations=[], attestations_path="a.yaml")
    return ar.build_report(_committed(gate_id), [], _map(tmp_path, stages), context, reference=_sim(tmp_path),
                           generated=CLEAN)  # fmt: skip


def _status(report: dict[str, Any], gate_id: str) -> str:
    (gate,) = [g for g in report["gates"] if g["id"] == gate_id]
    return str(gate["status"])


@pytest.mark.parametrize(("frac", "status"), [(0.95, "pass"), (0.80, "fail")])
def test_registered_frac_gate_reads_the_manifest(tmp_path: Path, frac: float, status: str) -> None:
    _capture(tmp_path / "ev", metrics={"registered_frac": frac, "camera_model": "OPENCV", "seconds": 60.0})
    report = _build(tmp_path, "S4.registered_frac", ["capture", "recon", "eval"])
    assert _status(report, "S4.registered_frac") == status


def test_registered_frac_gate_not_in_scope_without_capture(tmp_path: Path) -> None:
    _capture(tmp_path / "ev", metrics={"registered_frac": 0.95})
    report = _build(tmp_path, "S4.registered_frac", ["recon", "eval"])
    assert report["gates"] == []
    assert report["not_in_scope"] == [{"id": "S4.registered_frac", "reason": "scene declares no capture stage"}]


def test_scale_error_not_in_scope_without_stage(tmp_path: Path) -> None:
    report = _build(tmp_path, "S4.scale_error", ["capture", "recon", "eval"])
    assert report["gates"] == []
    assert report["not_in_scope"] == [{"id": "S4.scale_error", "reason": "scene declares no scale_check stage"}]
    save_json(tmp_path / "ev" / "scale_check" / SCENE / "metrics.json", {"scale_error": 0.04})
    assert _status(_build(tmp_path, "S4.scale_error", ["capture", "scale_check"]), "S4.scale_error") == "pass"


def test_gpu_hours_gate_reads_the_eval_report(tmp_path: Path) -> None:
    """The gate needs the `capture` stage (an own place's chain, ruling 38) and reads the eval report. It is judged
    only on a complete sum (ADR-045): the report is written against the scene's declared chain and every declared
    accelerator stage has its manifest; the same sum without a declared chain, or short of a declared stage, is
    pending and never a pass."""
    chain = ["capture", "recon", "reloc_real", "eval"]
    art = tmp_path / "artifacts"
    _stage(art, "recon", {"seconds": 3600.0})
    _stage(art, "reloc_real", {"seconds": 1800.0})
    target = tmp_path / "ev" / "eval" / SCENE / "report.json"
    configs = _configs(tmp_path)

    def gate() -> dict[str, Any]:
        (found,) = [g for g in _build(tmp_path, "S4.gpu_hours", chain)["gates"] if g["id"] == "S4.gpu_hours"]
        return dict(found)

    # no evidence map under the configs root: the report states no chain, so the sum cannot be called complete
    save_json(target, rp.collect(art, SCENE, configs_root=configs))
    assert json.loads(target.read_text())["gpu_hours"]["missing"] is None
    unchained = gate()
    assert unchained["status"] == "pending" and unchained["default"]["value"] == 1.5
    assert unchained["default"]["reason"] == "no declared chain (gpu_hours.missing is null)"

    # the scene's map declares the chain: rollouts, an accelerator stage without a manifest, is outside it
    (configs / "evidence").mkdir()
    (configs / "evidence" / f"{SCENE}.yaml").write_text(yaml.safe_dump({
        "scene": SCENE, "kind": "real", "stages": chain, "synthetic": "simroom",
        "sources": {"eval_report": {"path": f"eval/{SCENE}/report.json", "base": "evidence"}},
    }, sort_keys=False))  # fmt: skip
    save_json(target, rp.collect(art, SCENE, configs_root=configs))
    written = json.loads(target.read_text())["gpu_hours"]
    assert written["missing"] == [] and written["outside_chain"] == ["rollouts"]
    complete = gate()
    assert complete["status"] == "pass" and complete["default"]["value"] == 1.5
    assert complete["default"]["missing"] == {
        "key": "gpu_hours.missing", "value": [], "read_from": "gpu_hours.missing",
        "chain": {"key": "gpu_hours.chain", "value": chain},
    }  # fmt: skip

    # the map judged with declares a stage the report's chain does not (ADR-046): the list was made against another
    # chain, so the same complete sum is held back
    (moved,) = [g for g in _build(tmp_path, "S4.gpu_hours", [*chain, "jepa_train"])["gates"]]
    assert moved["status"] == "pending" and moved["default"]["value"] == 1.5
    assert moved["default"]["reason"].startswith(
        "declared chain changed since the report: in the map only: jepa_train; in the report only: none "
        "(gpu_hours.chain"
    )

    # a declared accelerator stage without a manifest: the total is a lower bound, the gate is pending
    shutil.rmtree(art / "reloc_real")
    save_json(target, rp.collect(art, SCENE, configs_root=configs))
    short = gate()
    assert short["status"] == "pending" and short["default"]["value"] == 1.0
    assert (
        short["default"]["reason"]
        == "incomplete sum: no manifest with metrics.seconds for reloc_real (gpu_hours.missing)"
    )

    report = _build(tmp_path, "S4.gpu_hours", ["recon", "eval"])
    assert report["gates"] == []
    assert report["not_in_scope"] == [{"id": "S4.gpu_hours", "reason": "scene declares no capture stage"}]


def test_committed_room_and_garden_maps_put_every_s4_gate_out_of_scope(tmp_path: Path) -> None:
    """The committed room and garden evidence maps declare no `capture`, `reloc_real` or `scale_check` stage, so
    the acceptance report puts all five S4 gates out of scope there: their reports gain no pending gate."""
    maps = {n: ar.load_evidence_map(ROOT / "configs" / "evidence" / f"{n}.yaml")
            for n in ("mipnerf360_room", "mipnerf360_garden", "simroom")}  # fmt: skip
    context = ar.Context(evidence_root=tmp_path, repo_root=ROOT, attestations=[], attestations_path="a.yaml")
    gates = _committed(*S4_IDS)
    expected = [{"id": g.id, "reason": f"scene declares no {g.requires_stage} stage"} for g in gates]
    for scene in ("mipnerf360_room", "mipnerf360_garden"):
        report = ar.build_report(gates, [], maps[scene], context, reference=maps["simroom"], generated=CLEAN)
        assert report["gates"] == [], scene
        assert report["not_in_scope"] == expected, scene


def test_report_refuses_stale_metrics_from_a_failed_capture(tmp_path: Path) -> None:
    art = tmp_path / "artifacts"
    folder = _capture(art)
    write_manifest(folder, "capture", SCENE, "failed", {"source": {"kind": "video"}}, [], {"error": "projection"})
    with pytest.raises(ValueError, match=r"capture.*failed"):
        rp.collect(art, SCENE, configs_root=_configs(tmp_path))
    page = tmp_path / "summary.md"
    result = CliRunner().invoke(app, ["report", "--scene", SCENE, "--artifacts", str(art), "--out", str(page)])
    assert result.exit_code == 2 and "failed" in result.output and not page.exists()


@pytest.mark.parametrize(
    "scene,masked,cut,credit",
    [
        ("living_room", True, 0.005, True),
        ("living_room", False, 0.005, False),
        ("living_room", True, 0.1, False),
        ("den", True, 0.005, False),
    ],
)
def test_recovered_planning_settings_name_only_the_actual_exception(
    tmp_path: Path, scene: str, masked: bool, cut: float, credit: bool
) -> None:
    art = tmp_path / "artifacts"
    cfg = {"route_guidance": True, "coverage_mask": masked, "coverage_min_frac": cut, "fill_missing_goals": True}
    planning = {
        "n_goals": 20,
        "success_rate": 1.0,
        "localization": "deadreckon",
        "per_goal": [{"route_guidance": {"decisions": 4}} for _ in range(20)],
    }
    _stage(art, "jepa_plan_eval", {"planning": planning}, cfg, scene=scene)
    rep = rp.collect(art, scene, configs_root=_configs(tmp_path), private=True)
    rec = rep["stages"]["jepa_plan_eval"]["planner_settings"]
    assert rec["route_guidance"] is True and rec["coverage_mask"] is masked
    assert rec["coverage_min_frac"] == (cut if masked else None)
    assert rec["fill_missing_goals"] is True
    page = rp.to_markdown(rep)
    assert "route-guided CEM" in page and "first action" in page
    for text in [page, json.dumps(rep)]:
        assert ("C3 B" in text) == ("ADR-054 D2" in text) == credit
        if credit:
            assert "0.005" in text


def test_a_null_coverage_cut_is_disclosed_as_the_default() -> None:
    """The stages read ``coverage_min_frac: null`` as the default cut, so alone it is no control to disclose and
    beside another control it reads 0.1."""
    assert rp.planner_settings(SCENE, {"coverage_min_frac": None}) is None
    guided = rp.planner_settings(SCENE, {"coverage_min_frac": None, "route_guidance": True})
    assert guided is not None and guided["coverage_min_frac"] == 0.1 and "coverage_exception" not in guided


@pytest.mark.parametrize("config", [{}, {"coverage_min_frac": 0.1}, {"route_guidance": False}])
def test_report_rejects_settings_that_disagree_with_the_planning_manifest(
    tmp_path: Path, config: dict[str, Any]
) -> None:
    art = tmp_path / "artifacts"
    reported = {"planner_settings": rp.planner_settings(SCENE, {"route_guidance": True})}
    _stage(art, "jepa_plan_eval", reported, config)
    with pytest.raises(ValueError, match="Planner settings disagree"):
        rp.collect(art, SCENE, configs_root=_configs(tmp_path))
