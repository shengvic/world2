"""Verify a fresh full 1000 × 64 workload separately from the phone's 300 learning rollouts."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import cv2

from world2.common.budget import TimeBudget
from world2.common.io import load_json, load_npz, save_json, sha256_file
from world2.common.paths import Workspace
from world2.eval.throughput import throughput_metrics
from world2.kaggle.artifacts import find_input, input_roots
from world2.stages import load_stage_config, run


def inspect_workload(root: Path, n: int, shape: tuple[int, int, int]) -> list[dict[str, Any]]:
    """Read array payloads and video container metadata. Do not claim a video decode audit."""
    found = sorted(d.name for d in root.glob("r*") if d.is_dir())
    if found != [f"r{i:05d}" for i in range(n)]:
        raise ValueError(f"unexpected rollout set ({len(found)} for {n})")
    records = []
    for name in found:
        site = root / name
        m = load_json(site / "render_meta.json")
        if (
            (m["n_frames"], m["h"], m["w"]) != shape
            or m["fps"] != 12
            or set(m["modes"]) != {"rgb", "proxy", "seg", "depth"}
        ):
            raise ValueError(f"incorrect metadata for {name}")
        for key in ("seg", "depth"):
            if load_npz(site / (key + ".npz"))[key].shape != shape:
                raise ValueError(f"{name}/{key} frame mismatch")
        for key in ("proxy", "rgb"):
            reader = cv2.VideoCapture(str(site / (key + ".mp4")))
            try:
                video_shape = tuple(
                    int(reader.get(field))
                    for field in (cv2.CAP_PROP_FRAME_COUNT, cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FRAME_WIDTH)
                )
                if not reader.isOpened() or video_shape != shape or abs(reader.get(cv2.CAP_PROP_FPS) - 12) > 0.01:
                    raise ValueError(f"{name}/{key} video mismatch")
            finally:
                reader.release()
        records.append(m)
    return records


def audit(started: float, ws: Workspace) -> dict[str, Any]:
    import torch

    scene = "living_room"
    n = torch.cuda.device_count()
    if n < 1 or any("T4" not in torch.cuda.get_device_name(i) for i in range(n)):
        raise RuntimeError("T4 required")
    proxy = find_input("proxy", scene, ws, require_done=True)
    if proxy is None or load_json(proxy / "manifest.json")["commit"] != os.environ["WORLD2_COMMIT"]:
        raise RuntimeError("unverified proxy")
    if any((root / "rollouts" / scene).exists() for root in input_roots(ws)):
        raise RuntimeError("previous rollout inputs would seed the timed workload")
    cfg = load_stage_config("rollouts", scene, ["n_rollouts=1000", "duration_s=5.333333333333333"])
    if (cfg["fps"], cfg["image_h"], cfg["image_w"], cfg["coverage_min_frac"]) != (12, 192, 256, 0.005):
        raise RuntimeError("unexpected rollout settings")
    begin = time.time()
    metrics = run("rollouts", scene, cfg, ws, TimeBudget(deadline=started + 14400, margin_s=0))
    out = ws.stage_dir("rollouts", scene)
    if not metrics["complete"] or metrics["n_rollouts"] != 1000 or metrics["actions"]["n_frames"] != 64000:
        raise RuntimeError("incomplete rollout workload")
    evidence = inspect_workload(out / "rollouts", 1000, (64, 192, 256))
    report = throughput_metrics(evidence, started, begin, time.time(), n)
    # Keep the legacy session convention alongside the binding allocated-hours measure from gates.yaml.
    report["session_gate_ok"] = report.pop("gate_ok")
    report.update(
        gate_ok=report["session_gate_ok"] and report["allocated_gpu_hours"] <= 4,
        gpu_name=torch.cuda.get_device_name(0),
        source=os.environ["WORLD2_COMMIT"],
        inspected="all seg/depth arrays and RGB/proxy video container metadata",
        stage_metrics=metrics,
        proxy_sha256=sha256_file(proxy / "splats.pt"),
        metrics_sha256=sha256_file(out / "metrics.json"),
        manifest_sha256=sha256_file(out / "manifest.json"),
    )
    save_json(out / "throughput-audit.json", report)
    return report


if __name__ == "__main__":
    print(audit(float(os.environ["WORLD2_KERNEL_STARTED_AT"]), Workspace.default()), flush=True)
