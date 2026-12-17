"""Prepare a single private living_room campaign locally. This module never submits jobs.

The source archive and the capture must have the same frozen identity. Only undistorted images,
camera/point data and text required for the stages enter the private input package. No raw clips.
"""

from __future__ import annotations

import argparse
import json
import shutil
import tarfile
from pathlib import Path
from typing import Any

from world2.common.io import load_json, save_json, sha256_file
from world2.kaggle.cli import _check_local_manifest, _local_path_hits, kernel_slug

SCENE = "living_room"
STAGES = {"build": "recon", "learn": "rollouts", "budget": "throughput", "names": "name_objects", "report": "eval"}
PARENTS = {
    "build": [],
    "names": ["build"],
    "budget": ["build"],
    "learn": ["build"],
    "report": ["build", "names", "learn"],
}


def package_metadata(user: str, name: str) -> dict[str, Any]:
    # The service rejected "copyright-authors". Do not fall back to the public-domain sample licence.
    return {
        "title": name,
        "id": f"{user}/{name}",
        "licenses": [{"name": "other"}],
        "description": (
            "Private World2 evaluation. All rights reserved by the original owners of the scene media "
            "and capture data. No redistribution. No public licence is granted by this private evaluation."
        ),
    }


def metadata(user: str, tag: str, dataset: str) -> dict[str, dict[str, Any]]:
    slugs = {key: kernel_slug(stage, SCENE, "-" + tag) for key, stage in STAGES.items()}
    config = {}
    for key, slug in slugs.items():
        if len(slug) > 50:
            raise ValueError("kernel title too long")
        gpu = key in {"build", "budget", "learn"}
        sources = [f"{user}/{dataset}/1"]
        if gpu:
            sources.append(f"{user}/world2-wheels/8")
        if key in {"build", "learn", "names"}:
            sources.append(f"{user}/world2-models/5")
        config[key] = dict(
            id=f"{user}/{slug}",
            title=slug,
            code_file="run.py",
            language="python",
            kernel_type="script",
            is_private="true",
            enable_gpu="true" if gpu else "false",
            enable_internet="true",
            machine_shape="NvidiaTeslaT4" if gpu else "",
            dataset_sources=sources,
            competition_sources=[],
            kernel_sources=[f"{user}/{slugs[s]}" for s in PARENTS[key]],
            model_sources=[],
        )
    return config


def validate_capture(manifest: dict[str, Any], m: dict[str, Any], preflight: dict[str, Any], source: str) -> None:
    if any(manifest.get(k) != v for k, v in dict(status="done", stage="capture", scene=SCENE, commit=source).items()):
        raise ValueError("incomplete capture or different source")
    cfg = manifest["config"]
    if cfg["preflight"] != "enforce" or cfg["min_registered_frac"] != 0.9 or m["n_clips"] != 2:
        raise ValueError("capture configuration changed")
    if (
        m["n_frames"] != 610
        or m["registered"] * 10 < 9 * m["n_frames"]
        or m["registered"] > m["n_frames"]
        or m["registered"] / m["n_frames"] != m["registered_frac"]
    ):
        raise ValueError("registration failed")
    status = preflight["status"]
    expected = [
        "format",
        "projection",
        "orientation",
        "frame_count",
        "sharpness",
        "soft_run",
        "exposure",
        "overlap",
        "parallax",
        "loop",
        "join",
    ]
    names = [x["name"] for x in preflight["checks"]]
    flags = [(x["name"], x["status"]) for x in preflight["checks"] if x["status"] != "pass"]
    # The owner allowed this capture's seven soft stretches only. This is not a new blur threshold.
    documented = [r["seconds"] for r in preflight.get("soft_runs", [])] == [2.7, 2.1, 2.1, 2.1, 3.6, 2.1, 5.7]
    accepted_warning = status == "warn" and flags == [("soft_run", "warn")] and documented
    if (
        preflight.get("schema") != "world2.preflight/1"
        or sorted(names) != sorted(expected)
        or m["preflight_status"] != status
        or not ((status == "pass" and not flags) or accepted_warning)
    ):
        raise ValueError("unexpected preflight failure or warning")
    if m["crop_unsuitable"]:
        raise ValueError("inspect unsuitable lens crop")


def archive(folder: Path, files: list[Path], target: Path) -> None:
    with tarfile.open(target, "w") as t:
        for p in sorted(files):
            if p.is_symlink() or not p.is_file() or not p.resolve().is_relative_to(folder.resolve()):
                raise ValueError(f"unsafe or missing input {p.name}")
            info = t.gettarinfo(str(p), arcname=p.relative_to(folder).as_posix())
            info.uid = info.gid = info.mtime = 0
            info.uname = info.gname = ""
            with p.open("rb") as f:
                t.addfile(info, f)


def prepare(root: Path, tag: str, user: str) -> None:
    if not root.resolve().is_relative_to(Path("out").resolve()):
        raise ValueError("campaign output must remain under out/")
    freeze = load_json(root / "freeze.json")
    source = freeze["source"]
    if sha256_file(root / "world2-src.tgz") != freeze["archive"]:
        raise ValueError("source archive changed")
    for filename, expected in freeze["files"].items():
        if sha256_file(root / "snapshot" / filename) != expected:
            raise ValueError(f"changed snapshot file {filename}")
    capture = root / "phone/artifacts/capture" / SCENE
    _check_local_manifest(capture, "capture", SCENE)
    manifest = load_json(capture / "manifest.json")
    metrics = load_json(capture / "metrics.json")
    validate_capture(manifest, metrics, load_json(capture / "preflight.json"), source)
    cameras = load_json(capture / "cameras.json")
    if not len(cameras) == len({row["name"] for row in cameras}) == metrics["registered"]:
        raise ValueError("wrong number of unique registered cameras")
    if manifest["config"]["scene_meta"]["private"] is not True:
        raise ValueError("private scene required")
    files = [
        capture / x
        for x in ("metrics.json", "manifest.json", "preflight.json", "points.npz", "cameras.json", "frames/meta.json")
    ]
    images = [p for p in (capture / "frames/images").iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}]
    if len(images) != 610 or _local_path_hits(capture):
        raise ValueError("check prepared frame count and local paths")
    build = root / ("jobs-" + tag)
    dataset = build / "input"
    dataset.mkdir(parents=True, exist_ok=False)
    name = "world2-lr-" + tag
    shutil.copyfile(root / "world2-src.tgz", dataset / "source.payload")
    archive(capture, files + images, dataset / "capture.payload")
    for module in ("phone_resume", "phone_workload", "phone_colour"):
        shutil.copyfile(Path(__file__).with_name(module + ".py"), dataset / (module + ".py"))
    checks = {f.name: sha256_file(f) for f in sorted(dataset.iterdir())}
    save_json(dataset / "dataset-metadata.json", package_metadata(user, name))
    jobs = metadata(user, tag, name)
    template = Path(__file__).with_name("phone_kernel.py").read_text()
    scripts = {}
    for role, meta in jobs.items():
        folder = build / role
        folder.mkdir()
        options = dict(source=source, role=role, slug=name, files=checks, kernels={k: m["id"] for k, m in jobs.items()})
        script = template.replace("OPTIONS = None", "OPTIONS = " + repr(options))
        if script == template:
            raise ValueError("kernel configuration missing")
        compile(script, "run.py", "exec")
        (folder / "run.py").write_text(script)
        save_json(folder / "kernel-metadata.json", meta)
        scripts[role] = sha256_file(folder / "run.py")
    save_json(build / "inventory.json", dict(source=source, files=checks, scripts=scripts, metadata=jobs))
    print(json.dumps({"prepared": str(build), "source": source, "roles": list(jobs)}))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--tag", required=True)
    cli.add_argument("--user", required=True)
    args = cli.parse_args()
    prepare(args.root, args.tag, args.user)
