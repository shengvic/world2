"""M1 and ADR-023 evidence from one primary reconstruction, plus isolated diagnostic workers.

The primary process runs the normal stage without overrides. A checkpoint observer copies its
step-2000 files after the atomic save. Only the independent interruption worker is killed.
"""

from __future__ import annotations

import argparse
import os
import shutil
import signal
import subprocess
import sys
import tempfile
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np

from world2.common.io import load_json, save_json, sha256_file


def _equal(a: Any, b: Any) -> bool:
    import torch

    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and a.dtype == b.dtype and torch.equal(a.cpu(), b.cpu())
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(_equal(v, b[k]) for k, v in a.items())
    if isinstance(a, (tuple, list)):
        return type(b) is type(a) and len(a) == len(b) and all(_equal(x, y) for x, y in zip(a, b, strict=True))
    if isinstance(a, np.ndarray):
        return isinstance(b, np.ndarray) and np.array_equal(a, b)
    return bool(a == b)


def _child(
    role: str, workspace: Path, evidence: Path, prefix: Path, scene: str, interrupt: int, steps: int, smoke: bool
) -> None:
    from world2.common.budget import TimeBudget
    from world2.common.paths import Workspace
    from world2.recon import train as training
    from world2.stages import load_stage_config, run

    cfg = load_stage_config("recon", scene)
    if smoke:
        cfg.update(backend="cpu", max_steps=steps, checkpoint_every=interrupt)
    elif cfg["max_steps"] != steps or interrupt % cfg["checkpoint_every"] != 0:
        raise ValueError("the interruption must fall on an existing checkpoint")
    if role in ("full", "kill"):
        original = training._save_ckpt

        def observed(*args: Any, **kwargs: Any) -> None:
            original(*args, **kwargs)
            if args[2] != interrupt:
                return
            if role == "kill":
                os.kill(os.getpid(), signal.SIGKILL)
            prefix.mkdir()
            for file in ("ckpt_latest.pt", "state.json"):
                shutil.copy2(args[0] / file, prefix / file)

        training._save_ckpt = observed
    if role in ("resume-a", "resume-b") and not smoke:
        restore = training._restore_gsplat_training

        def inspect_restore(saved: Any, opts: Any, scheduler: Any, rng: Any, config: Any) -> Any:
            result = restore(saved, opts, scheduler, rng, config)
            restored = training._capture_gsplat_training(opts, scheduler, rng, result, config)
            from world2.common.io import load_torch

            # Read the reference afresh. A restore implementation can mutate its input dictionary.
            reference = load_torch(prefix / "ckpt_latest.pt")["training"]
            required = {"optimizers", "scheduler", "strategy", "rng", "torch_rng", "cuda_rng", "config"}
            comparison = {key: _equal(reference[key], restored.get(key)) for key in reference}
            exact = required <= reference.keys() and reference.keys() == restored.keys() and all(comparison.values())
            save_json(evidence / f"{role}-restore.json", {"exact": exact, "fields": comparison})
            return result

        training._restore_gsplat_training = inspect_restore
    run("recon", scene, cfg, Workspace(workspace), TimeBudget.unlimited())


def compare(
    workspace: Path,
    evidence: Path,
    *,
    scene: str = "living_room",
    steps: int = 7000,
    interrupt: int = 2000,
    smoke: bool = False,
) -> dict[str, Any]:
    if (workspace / "artifacts" / "recon" / scene).exists() or evidence.exists():
        raise ValueError("fresh workspace and evidence directory required")
    if not 0 < interrupt < steps or (not smoke and (steps, interrupt) != (7000, 2000)):
        raise ValueError("unexpected interruption schedule")
    if smoke and scene != "simroom":
        raise ValueError("CPU smoke uses only SimRoom")
    evidence.mkdir(parents=True)
    workspace.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="resume-", dir=workspace) as tmp:
        scratch = Path(tmp)
        prefix = scratch / "step"

        def child(role: str, ws: Path) -> tuple[dict[str, Any], dict[str, Any]]:
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--child",
                role,
                "--workspace",
                str(ws.resolve()),
                "--evidence",
                str(evidence.resolve()),
                "--prefix",
                str(prefix.resolve()),
                "--scene",
                scene,
                "--interrupt",
                str(interrupt),
                "--steps",
                str(steps),
            ]
            if smoke:
                cmd.append("--smoke")
            with (evidence / f"{role}.log").open("w") as out:
                rc = subprocess.run(cmd, stdout=out, stderr=subprocess.STDOUT).returncode
            folder = ws / "artifacts" / "recon" / scene
            if role == "kill":
                if rc != -signal.SIGKILL or load_json(folder / "run/state.json")["step"] != interrupt:
                    raise RuntimeError("interruption checkpoint missing or unexpected exit code")
                return {}, {}
            if rc:
                raise RuntimeError(f"worker {role} exited {rc}, inspect its log")
            manifest = load_json(folder / "manifest.json")
            m = load_json(folder / "metrics.json")
            if manifest["status"] != "done" or m["backend"] != ("cpu" if smoke else "gsplat") or m["steps"] != steps:
                raise RuntimeError(f"incomplete reconstruction or wrong backend in {role}")
            save_json(evidence / f"{role}.json", dict(metrics=m, manifest=manifest))
            return m, manifest

        full, original = child("full", workspace)
        digest = sha256_file(prefix / "ckpt_latest.pt")
        if load_json(prefix / "state.json")["step"] != interrupt:
            raise RuntimeError("primary prefix at wrong step")
        independent = scratch / "independent"
        child("kill", independent)
        resumed, rm = child("resumed", independent)
        noop, nm = child("noop", independent)
        runs = {"full": full}
        restores = {}
        copies = {}
        manifests = [original, rm, nm]
        for name in ("resume-a", "resume-b"):
            worker = scratch / name
            run_dir = worker / "artifacts" / "recon" / scene / "run"
            shutil.copytree(prefix, run_dir)
            copies[name] = sha256_file(run_dir / "ckpt_latest.pt")
            if copies[name] != digest:
                raise RuntimeError("restart copy differs from primary checkpoint")
            runs[name], manifest = child(name, worker)
            manifests.append(manifest)
            restores[name] = {"exact": None} if smoke else load_json(evidence / f"{name}-restore.json")
        views = [v["view"] for v in full["per_view"]]
        same = bool(views) and all([v["view"] for v in m["per_view"]] == views for m in [resumed, noop, *runs.values()])
        for manifest in manifests:
            same &= all(manifest[k] == original[k] for k in ("config", "commit", "scene", "inputs"))
        if not same:
            raise RuntimeError("camera, source or configuration drift")
        result = {
            "source": original["commit"],
            "scene": scene,
            "backend": full["backend"],
            "resume": {
                "interrupted_step": interrupt,
                "full_steps": full["steps"],
                "resumed_steps": resumed["steps"],
                "noop_steps": noop["steps"],
                "full_psnr": full["psnr"],
                "resumed_psnr": resumed["psnr"],
                "noop_psnr": noop["psnr"],
                "psnr_delta_db": abs(full["psnr"] - resumed["psnr"]),
            },
            "shared_prefix_sha256_verified": digest,
            "copies": copies,
            "paired_psnr_differences_db": {
                f"{a}_vs_{b}": abs(runs[a]["psnr"] - runs[b]["psnr"]) for a, b in combinations(runs, 2)
            },
            "steps_all": steps,
            "same_eval_cameras_and_configs": same,
            "views": views,
            "restore_state_reports": restores,
        }
        save_json(evidence / "resume-evidence.json", result)
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--scene", default="living_room")
    parser.add_argument("--steps", default=7000, type=int)
    parser.add_argument("--interrupt", default=2000, type=int)
    parser.add_argument("--child", choices=["full", "kill", "resumed", "noop", "resume-a", "resume-b"])
    parser.add_argument("--prefix", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.child:
        _child(
            args.child, args.workspace, args.evidence, args.prefix, args.scene, args.interrupt, args.steps, args.smoke
        )
    else:
        print(
            compare(
                args.workspace,
                args.evidence,
                scene=args.scene,
                steps=args.steps,
                interrupt=args.interrupt,
                smoke=args.smoke,
            ),
            flush=True,
        )
