"""Check Garden's published measurements against the two private T4 job receipts."""

from itertools import combinations
from pathlib import Path
from statistics import fmean

import pytest
import yaml

from world2.common.io import load_json, sha256_file

ROOT = Path(__file__).resolve().parents[1]
SCENE = "mipnerf360_garden"
RESULTS = ROOT / "docs/results"


def test_garden_gate_sources_match_the_two_jobs() -> None:
    sources = yaml.safe_load((ROOT / f"configs/evidence/{SCENE}.yaml").read_text())["sources"]
    assert {"recon_resume", "gpu_diagnostic_audit", "throughput_verification"} <= sources.keys()
    report = load_json(RESULTS / f"{SCENE}.acceptance.json")
    gates = {g["id"]: g for g in report["gates"]}
    audit = load_json(RESULTS / f"{SCENE}.verification.json")
    original = RESULTS / f"{SCENE}.json"
    assert audit["original_eval_sha256"] == sha256_file(original)
    proxy = load_json(original)["sources"]["proxy"]
    assert audit["jobs"]["throughput"]["parent"] == f"{proxy['kernel']}/{proxy['version']}"
    assert audit["jobs"]["throughput"]["parent_commit"] == proxy["commit"]
    assert sources["gpu_diagnostic_audit"] == sources["recon_resume"]
    for role, name, output, gate in (
        ("resume", "recon_resume", "resume/resume-evidence.json", "M1.resume_steps"),
        ("throughput", "throughput_verification", "throughput/throughput-audit.json", "M3.throughput"),
    ):
        job = audit["jobs"][role]
        source = sources[name]
        file = ROOT / source["path"]
        data = load_json(file)
        assert source["base"] == "repo" and source["kernel"] == job["kernel"]
        assert data["scene"] == audit["scene"] == SCENE and data["source"] == audit["source"]
        assert job["devices"] and all("T4" in device for device in job["devices"])
        evidence = gates[gate]["default"]["evidence"]
        assert evidence["kernel"] == source["kernel"]
        assert evidence["sha256"] == job["output_hashes"][output] == sha256_file(file)
    restart = RESULTS / f"{SCENE}.resume.json"
    scores = load_json(restart)
    quality = gates["M1.resume_psnr"]
    for protocol in ("default", "exception"):
        assert quality[protocol]["evidence"]["sha256"] == sha256_file(restart)
    assert quality["default"]["value"] == scores["resume"]["psnr_delta_db"]
    assert quality["exception"]["value"] == max(scores["paired_psnr_differences_db"].values())
    workload = load_json(RESULTS / f"{SCENE}.throughput.json")
    assert gates["M3.throughput"]["default"]["value"] == workload["allocated_gpu_hours"]


def test_garden_restart_uses_the_same_prefix_and_views() -> None:
    resume = load_json(RESULTS / f"{SCENE}.resume.json")
    workers = load_json(RESULTS / f"{SCENE}.verification.json")["workers"]
    views = [v["view"] for v in load_json(RESULTS / f"{SCENE}.json")["stages"]["recon"]["per_view"]]
    assert resume["same_eval_cameras_and_configs"] and resume["views"] == views and len(set(views)) == 8
    assert resume["resume"]["interrupted_step"] == 2000
    for role in ("full", "resumed", "noop"):
        assert resume["resume"][f"{role}_steps"] == workers[role]["steps"]
        assert resume["resume"][f"{role}_psnr"] == workers[role]["psnr"]
    for role in ("full", "resumed", "noop", "resume-a", "resume-b"):
        run = workers[role]
        assert run["steps"] == resume["steps_all"] == 7000
        assert [v["view"] for v in run["per_view"]] == views
        assert run["psnr"] == pytest.approx(fmean(v["psnr"] for v in run["per_view"]), abs=1e-10)
    required = {"optimizers", "scheduler", "strategy", "rng", "torch_rng", "cuda_rng", "config"}
    for role in ("resume-a", "resume-b"):
        assert resume["copies"][role] == resume["shared_prefix_sha256_verified"]
        restored = resume["restore_state_reports"][role]
        assert restored["exact"] and required <= restored["fields"].keys()
        assert all(v is True for v in restored["fields"].values())
    assert workers["resumed"]["per_view"] == workers["noop"]["per_view"]
    assert resume["resume"]["psnr_delta_db"] == abs(workers["full"]["psnr"] - workers["resumed"]["psnr"])
    assert resume["paired_psnr_differences_db"] == {
        f"{a}_vs_{b}": abs(workers[a]["psnr"] - workers[b]["psnr"])
        for a, b in combinations(("full", "resume-a", "resume-b"), 2)
    }


def test_garden_throughput_counts_bootstrap_and_all_devices() -> None:
    data = load_json(RESULTS / f"{SCENE}.throughput.json")
    audit = load_json(RESULTS / f"{SCENE}.verification.json")
    stage = data["stage_metrics"]
    devices = len(audit["jobs"]["throughput"]["devices"])
    assert devices == data["n_gpus"] == stage["n_gpus"] and stage["shard_exit_codes"] == [0] * devices
    assert data["prior_rollout_inputs"] is False and stage["complete"]
    assert stage["n_rollouts"] == data["completed_rollouts"] == 1000
    assert data["rendered_frames"] == stage["actions"]["n_frames"] == 1000 * 64
    assert data["index_sha256"] == audit["jobs"]["throughput"]["output_hashes"]["throughput/rollout-index.json"]
    assert data["started"] < data["begin"] < data["rendered"] < data["finished"]
    assert data["bootstrap_seconds"] == data["begin"] - data["started"]
    assert data["session_seconds"] == data["finished"] - data["started"]
    assert data["allocated_gpu_hours"] == data["session_seconds"] * devices / 3600
    assert data["gate_ok"] == (data["allocated_gpu_hours"] <= 4)
