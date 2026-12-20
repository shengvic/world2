"""Abrupt process interruption at a saved checkpoint, followed by reconstruction and NVS comparison.

Run with --capture PATH --out NEW_DIRECTORY. CUDA is the default; --backend cpu is a small smoke check.
"""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from world2.common.io import load_json, load_npz, save_json
from world2.recon.train import ReconConfig


def _worker(capture: Path, out: Path, steps: int, interrupt_at: int, backend: str, kill: bool) -> None:
    from world2.recon import train as training
    from world2.recon.dataset import reconstruction_sets
    from world2.recon.eval import evaluate_nvs
    from world2.recon.init import init_from_points
    from world2.render.backend import CpuSplatRenderer, GsplatRenderer

    cfg = ReconConfig(max_steps=steps, backend=backend, checkpoint_every=interrupt_at)
    ds, val = reconstruction_sets(capture, max_image_side=cfg.max_image_side)
    pts = load_npz(capture / "points.npz")
    init = init_from_points(pts["xyz"], pts["rgb"], cfg.sh_degree, cfg.init_opacity, max_points=300_000)
    if kill:
        original = training._save_ckpt

        def interrupt(*args: Any, **kwargs: Any) -> None:
            original(*args, **kwargs)
            if args[2] == interrupt_at:
                # Only this dedicated child dies; the parent inspects the atomically saved checkpoint.
                os.kill(os.getpid(), signal.SIGKILL)

        training._save_ckpt = interrupt
    gs = training.train(cfg, ds, init, out / "run")
    renderer = GsplatRenderer() if backend == "gsplat" else CpuSplatRenderer()
    metrics = evaluate_nvs(gs, val, renderer, max_views=8)
    if ds.split_record is not None:
        metrics["view_split"] = ds.split_record
    save_json(out / "metrics.json", {**metrics, "steps": gs.meta["steps"], "config": cfg.model_dump()})


def validate_resume(
    capture: Path, out: Path, steps: int = 7000, interrupt_at: int = 2000, backend: str = "gsplat"
) -> dict[str, Any]:
    if not 0 < interrupt_at < steps:
        raise ValueError("interruption must precede the final step")
    out.mkdir(parents=True, exist_ok=True)
    if any((out / name).exists() for name in ("full", "resumed")):
        raise ValueError("use a fresh validation output directory")
    start = time.monotonic()

    def child(name: str, kill: bool = False, log_name: str | None = None) -> None:
        command = [
            sys.executable,
            "-m",
            "world2.eval.recon_resume",
            "--worker",
            "--capture",
            str(capture.resolve()),
            "--out",
            str((out / name).resolve()),
            "--steps",
            str(steps),
            "--interrupt-at",
            str(interrupt_at),
            "--backend",
            backend,
        ]
        if kill:
            command.append("--kill")
        with (out / f"{log_name or name}.log").open("w") as log:
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
        expected = -signal.SIGKILL if kill else 0
        if result.returncode != expected:
            raise RuntimeError(f"{name} returned {result.returncode}, expected {expected}; inspect its log")

    child("full")
    child("resumed", kill=True, log_name="interrupted")
    stopped = load_json(out / "resumed" / "run" / "state.json")["step"]
    if stopped != interrupt_at:
        raise RuntimeError(f"interruption checkpoint is at {stopped}, expected {interrupt_at}")
    child("resumed")
    full, resumed = (load_json(out / name / "metrics.json") for name in ("full", "resumed"))
    child("resumed", log_name="completed-noop")
    noop = load_json(out / "resumed" / "metrics.json")
    if not full.get("view_split") == resumed.get("view_split") == noop.get("view_split"):
        raise ValueError("Different panorama inputs in the restart comparison")
    delta = abs(full["psnr"] - resumed["psnr"])
    result = {
        "backend": backend,
        "interrupted_step": stopped,
        "full_steps": full["steps"],
        "resumed_steps": resumed["steps"],
        "noop_steps": noop["steps"],
        "full_psnr": full["psnr"],
        "resumed_psnr": resumed["psnr"],
        "psnr_delta_db": delta,
        "gate_ok": bool(full["steps"] == resumed["steps"] == noop["steps"] == steps and delta <= 0.1),
        "seconds": time.monotonic() - start,
        "config": full["config"],
        "capture": str(capture),
        "protocol": "SIGKILL after atomic checkpoint; same total schedule; fresh worker processes",
    }
    if "view_split" in full:
        result["view_split"] = full["view_split"]
    save_json(out / "metrics.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=7000)
    parser.add_argument("--interrupt-at", type=int, default=2000)
    parser.add_argument("--backend", choices=["cpu", "gsplat"], default="gsplat")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--kill", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        _worker(args.capture, args.out, args.steps, args.interrupt_at, args.backend, args.kill)
    else:
        result = validate_resume(args.capture, args.out, args.steps, args.interrupt_at, args.backend)
        print(result, flush=True)
        if not result["gate_ok"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
