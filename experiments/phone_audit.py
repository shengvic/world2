"""Verify private downloads against submitted files. Optionally write a separate comparison map under out/."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import tarfile
from pathlib import Path
from typing import Any

import yaml

from world2.common.io import NONFINITE_NULLS, finite_report, load_json, save_json, sha256_file
from world2.eval.report import STAGES, collect_capture, collect_real_reloc

SCENE = "living_room"
JOB_STAGES = {
    "build": ("recon", "proxy"),
    "names": ("name_objects",),
    "budget": ("rollouts",),
    "learn": ("rollouts", "jepa_features", "jepa_train", "jepa_plan_eval", "reloc_real"),
    "report": ("eval",),
}
EXTRA_FILES = {
    "build": {"cuda-sh.json", "phone-colour.json", "resume/resume-evidence.json"},
    "learn": {"drive.json"},
}
GPU = {"build", "learn", "budget"}


def _relative(root: Path, key: str) -> Path:
    item = root / key
    if Path(key).is_absolute() or ".." in Path(key).parts or not item.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"unsafe relative path {key}")
    return item


def verify_snapshot(root: Path, tag: str) -> dict[str, Any]:
    """Compare the round-tripped private input dataset with the exact files used on the Mac."""
    jobs = root / ("jobs-" + tag)
    inputs = jobs / "remote-input"
    if load_json(inputs / "dataset-metadata.json")["info"]["isPrivate"] is not True:
        raise ValueError("dataset privacy not confirmed")
    inventory = load_json(jobs / "inventory.json")
    for k, expected in inventory["files"].items():
        if sha256_file(_relative(inputs, k)) != expected:
            raise ValueError("downloaded payload digest mismatch")
    freeze = load_json(root / "freeze.json")
    digest = hashlib.sha256(json.dumps(freeze["files"], sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if (
        inventory["source"] != freeze["source"]
        or freeze["archive"] != inventory["files"]["source.payload"]
        or freeze["sha256"] != digest
        or not freeze["source"].endswith("+worktree." + digest[:16])
    ):
        raise ValueError("snapshot identity mismatch")
    capture = root / f"phone/artifacts/capture/{SCENE}"
    if load_json(capture / "manifest.json")["commit"] != freeze["source"]:
        raise ValueError("capture ran on a different source")
    counts = {}
    for payload, folder in (("source", root / "snapshot"), ("capture", capture)):
        seen: dict[str, str] = {}
        with tarfile.open(inputs / f"{payload}.payload") as t:
            for member in t:
                key = member.name.removeprefix("world2/") if payload == "source" else member.name
                if not member.isfile() or key in seen:
                    raise ValueError(f"unexpected {payload} entry")
                data = t.extractfile(member)
                if not isinstance(data, io.BufferedIOBase):
                    raise ValueError("missing archive entry")
                with data:
                    seen[key] = hashlib.file_digest(data, "sha256").hexdigest()
                if seen[key] != sha256_file(_relative(folder, key)):
                    raise ValueError(f"snapshot differs from {payload} input")
        if payload == "source" and seen != freeze["files"]:
            raise ValueError("wrong snapshot content")
        if payload == "capture" and "manifest.json" not in seen:
            raise ValueError("missing capture manifest")
        counts[payload] = len(seen)
    return {"source": freeze["source"], "manifest_sha256": digest, "members": counts, "inputs": inventory["files"]}


def verify_files(root: Path, tag: str, role: str, required: set[str]) -> dict[str, Any]:
    """The pulled script, service metadata and job receipt must match the local submission."""
    jobs = root / ("jobs-" + tag)
    data = root / "remote" / role
    inventory = load_json(jobs / "inventory.json")
    expected = inventory["metadata"][role]
    pull = jobs / "provenance" / role
    meta = load_json(pull / "kernel-metadata.json")
    if meta.get("is_private") is not True or meta["id"] != expected["id"]:
        raise ValueError("unexpected kernel identity or private flag")
    if meta["enable_gpu"] != (role in GPU) or (role in GPU and meta["machine_shape"] != "NvidiaTeslaT4"):
        raise ValueError("unexpected hardware metadata")
    script = _relative(pull, meta["code_file"])
    if sha256_file(script) != inventory["scripts"][role]:
        raise ValueError("script digest differs")
    datasets = {s.rsplit("/", 1)[0] for s in expected["dataset_sources"]}
    if set(meta["dataset_sources"]) != datasets or set(meta["kernel_sources"]) != set(expected["kernel_sources"]):
        raise ValueError("unexpected upstream mounts")
    job = load_json(data / "job-evidence.json")
    if job["role"] != role or job["source"] != inventory["source"] or job["inputs"] != inventory["files"]:
        raise ValueError("unexpected job or snapshot")
    if bool(job["devices"]) != (role in GPU) or any("T4" not in name for name in job["devices"]):
        raise ValueError("wrong GPU allocation")
    if not math.isfinite(job["seconds"]) or job["seconds"] <= 0:
        raise ValueError("invalid session time")
    if not required <= job["outputs"].keys():
        raise ValueError(f"missing outputs {required - job['outputs'].keys()}")
    for key, digest in job["outputs"].items():
        item = _relative(data, key)
        if not item.is_file() or sha256_file(item) != digest:
            raise ValueError(f"missing file or digest mismatch for {key}")
    return job


def verify_job(root: Path, tag: str, role: str) -> dict[str, Any]:
    required = EXTRA_FILES.get(role, set()).copy()
    for stage in JOB_STAGES[role]:
        names = ["manifest.json", "metrics.json"]
        if stage in ("recon", "proxy"):
            names.append("splats.pt")
            names.append("splats.ply" if stage == "recon" else "scene_program.json")
        if stage == "eval":
            names.extend(["report.json", "report.md"])
        if stage == "reloc_real":
            names.append("real-reloc.json")
        if role == "budget":
            names.append("throughput-audit.json")
        required.update(f"artifacts/{stage}/{SCENE}/{name}" for name in names)
    job = verify_files(root, tag, role, required)
    directory = root / "remote" / role
    sources = [load_json(root / f"phone/artifacts/capture/{SCENE}/manifest.json")]
    for stage in JOB_STAGES[role]:
        path = directory / f"artifacts/{stage}/{SCENE}"
        manifest = load_json(path / "manifest.json")
        if manifest["stage"] != stage or manifest["config"]["scene_meta"]["private"] is not True:
            raise ValueError("wrong stage or scene privacy")
        metrics = load_json(path / "metrics.json")
        if any(metrics[k] != v for k, v in manifest["metrics"].items()):
            raise ValueError(f"{stage} metrics disagree with manifest")
        sources.extend([manifest, *manifest["inputs"]])
    if any((m["status"], m["scene"], m["commit"]) != ("done", SCENE, job["source"]) for m in sources):
        raise ValueError("incomplete job or provenance mismatch")
    return {
        "job_sha256": sha256_file(directory / "job-evidence.json"),
        "source": job["source"],
        "devices": job["devices"],
        "script_hours": job["seconds"] / 3600,
        "verified_outputs": len(job["outputs"]),
    }


def comparison_map(root: Path, tag: str, evidence_root: Path) -> dict[str, Any]:
    """Replace every scene-specific pointer. Only the repo checks and synthetic reference are shared."""
    config = yaml.safe_load(Path("configs/evidence/living_room.yaml").read_text())
    jobs = load_json(root / ("jobs-" + tag) / "inventory.json")["metadata"]
    base = root.resolve().relative_to(evidence_root.resolve()).as_posix()
    old = config["sources"]
    sources = {k: old[k] for k in ("check_record", "smoke_metrics")}
    sources["capture_manifest"] = {"base": "evidence", "path": f"{base}/phone/artifacts/capture/{SCENE}/manifest.json"}

    def source(name: str, role: str, filename: str) -> None:
        sources[name] = {
            **old.get(name, {}),
            "path": f"{base}/remote/{role}/{filename}",
            "kernel": jobs[role]["id"],
            "base": "evidence",
        }

    for key, role, stage, name in (
        ("recon_ply", "build", "recon", "splats.ply"),
        ("recon_metrics", "build", "recon", "metrics.json"),
        ("proxy_metrics", "build", "proxy", "metrics.json"),
        ("name_objects_metrics", "names", "name_objects", "metrics.json"),
        ("rollouts_metrics", "learn", "rollouts", "metrics.json"),
        ("jepa_metrics", "learn", "jepa_train", "metrics.json"),
        ("jepa_plan_eval", "learn", "jepa_plan_eval", "metrics.json"),
        ("real_reloc", "learn", "reloc_real", "real-reloc.json"),
        ("eval_report", "report", "eval", "report.json"),
        ("throughput_verification", "budget", "rollouts", "throughput-audit.json"),
    ):
        source(key, role, f"artifacts/{stage}/{SCENE}/{name}")
    for name in ("recon_resume", "gpu_diagnostic_audit"):
        source(name, "build", "resume/resume-evidence.json")
    if not old.keys() <= sources.keys():
        raise ValueError("unmapped scene source")
    config["sources"] = sources
    return config


def write_maps(root: Path, tag: str, evidence_root: Path) -> Path:
    """Keep the archived phone map untouched. The reader resolves references beside the new map."""
    mapping = comparison_map(root, tag, evidence_root)
    folder = root / "comparison-maps"
    folder.mkdir(exist_ok=True)
    records = yaml.safe_load(Path("configs/attestations.yaml").read_text()) or []
    candidate = folder / "attestations.yaml"
    if not candidate.exists():
        # The original PLY has its own hash and approval. Never transplant it onto another reconstruction.
        others = [a for a in records if (a["gate"], a["scene"]) != ("M1.ply_opens", SCENE)]
        candidate.write_text(yaml.safe_dump(others, sort_keys=False))
    required = {a["scene"] for a in records}
    required.add(mapping["synthetic"])
    for name in sorted(required - {SCENE}):
        ref = Path("configs/evidence") / f"{name}.yaml"
        (folder / ref.name).write_bytes(ref.read_bytes())
    path = folder / f"{SCENE}.yaml"
    path.write_text(yaml.safe_dump(mapping, sort_keys=False))
    return path


def validate_report(root: Path, tag: str) -> None:
    """Check the report against the primary chain, excluding the M3 timing job."""
    config = comparison_map(root, tag, Path("out"))
    jobs = load_json(root / ("jobs-" + tag) / "inventory.json")["metadata"]
    path = root / f"remote/report/artifacts/eval/{SCENE}/report.json"
    report = load_json(path)
    if not report["private"] or report["scene"] != SCENE or report["gpu_hours"]["missing"] != []:
        raise ValueError("incomplete private report")
    if set(report["gpu_hours"]["chain"]) != set(config["stages"]):
        raise ValueError("wrong GPU chain")
    expected = set(STAGES) & set(config["stages"])
    if set(report["stages"]) != expected or set(report["sources"]) != expected:
        raise ValueError("missing or unexpected report stage")
    metrics = {}
    for role in ("build", "names", "learn"):
        for stage in JOB_STAGES[role]:
            folder = root / f"remote/{role}/artifacts/{stage}/{SCENE}"
            src = report["sources"][stage]
            manifest = load_json(folder / "manifest.json")
            if src["version"] != 1 or src["kernel"] != jobs[role]["id"]:
                raise ValueError(f"wrong upstream version or job for {stage}")
            if any(src[k] != manifest[k] for k in ("commit", "finished", "status")):
                raise ValueError(f"manifest differs for {stage}")
            metrics[stage] = load_json(folder / "metrics.json")
    # Mirror the strict report writer. A single-class AUROC becomes null with its exact path (ADR-043).
    canonical = finite_report(
        {
            "stages": metrics,
            "capture": collect_capture(root / "phone/artifacts", SCENE),
            "real_reloc": collect_real_reloc(root / "remote/learn/artifacts", SCENE),
        }
    )
    for stage, values in canonical["stages"].items():
        if report["stages"][stage] != values:
            raise ValueError(f"report metrics differ for {stage}")
    for key in ("capture", "real_reloc", NONFINITE_NULLS):
        if (key in report) != (key in canonical) or report.get(key) != canonical.get(key):
            raise ValueError(f"report differs for {key}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--tag", required=True)
    cli.add_argument("--role", choices=list(JOB_STAGES))
    args = cli.parse_args()
    if not args.root.resolve().is_relative_to(Path("out").resolve()):
        cli.error("private evidence must stay under out/")
    snapshot = verify_snapshot(args.root, args.tag)
    verified = {k: verify_job(args.root, args.tag, k) for k in ([args.role] if args.role else JOB_STAGES)}
    if not args.role:
        validate_report(args.root, args.tag)
        print("Comparison map", write_maps(args.root, args.tag, Path("out")))
        save_json(args.root / "verified-jobs.json", {"snapshot": snapshot, "jobs": verified})
    print(verified)
