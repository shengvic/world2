"""The 10-minute T4 probe: versions, gsplat fwd/bwd, SAM2, V-JEPA 2, MuJoCo EGL, pycolmap, mp4."""

from __future__ import annotations

import platform
import subprocess
import time
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch

from world2.common.budget import TimeBudget
from world2.common.io import save_json


def _check(report: dict[str, Any], name: str, fn: Callable[[], dict[str, Any]]) -> None:
    t0 = time.time()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    try:
        out = fn()
        out["status"] = "ok"
    except Exception as e:
        out = {"status": "failed", "error": repr(e)[:500], "trace": traceback.format_exc()[-1500:]}
    out["seconds"] = round(time.time() - t0, 2)
    if torch.cuda.is_available():
        out["peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 3)
    report["checks"][name] = out
    print(f"[smoke] {name}: {out['status']} ({out['seconds']}s)", flush=True)


def run_smoke(out_dir: Path, cfg: dict[str, Any], budget: TimeBudget | None = None) -> dict[str, Any]:
    report: dict[str, Any] = {
        "checks": {},
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "n_gpu": torch.cuda.device_count(),
        },
    }
    try:
        report["nvidia_smi"] = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"], text=True
        ).strip()
    except Exception:
        report["nvidia_smi"] = None
    dists = {"sam2": "SAM-2", "lpips": "lpips"}  # modules without __version__: ask the installed distribution
    for mod in ("gsplat", "sam2", "transformers", "mujoco", "pycolmap", "lpips", "diffusers"):
        try:
            m = __import__(mod)
            v = getattr(m, "__version__", None)
            if v is None:
                from importlib.metadata import version

                v = version(dists.get(mod, mod))
            report["versions"][mod] = v
        except Exception as e:
            report["versions"][mod] = f"missing: {e.__class__.__name__}"

    def gsplat_check() -> dict[str, Any]:
        from world2.capture.synthetic import SimRoomSpec, make_simroom
        from world2.render.backend import GsplatRenderer

        room = make_simroom(SimRoomSpec(spacing=0.05, image_w=640, image_h=480))
        r = GsplatRenderer()
        t_jit = time.time()
        out = r.render(room.gaussians, room.cameras[0])  # first call JIT-compiles gsplat unless cached
        torch.cuda.synchronize()
        first_s = time.time() - t_jit
        t0 = time.time()
        for cam in room.cameras[:8]:
            out = r.render(room.gaussians, cam)
        torch.cuda.synchronize()
        fwd = (time.time() - t0) / 8
        gs = room.gaussians.to("cuda")
        params = gs.param_dict()
        g2 = type(gs).from_params(params, gs.object_ids)
        rgb, _d, _a = r.render_torch(g2, room.cameras[0])
        rgb.mean().backward()
        return {
            "n_gaussians": len(room.gaussians),
            "first_render_s": round(first_s, 2),
            "fwd_s_640x480": round(fwd, 4),
            "bwd": "ok",
            "rgb_mean": float(out.rgb.mean()),
        }

    def vjepa_check() -> dict[str, Any]:
        from world2.jepa.encoder import HfVjepa2Encoder

        enc = HfVjepa2Encoder(model_id=str(cfg.get("vjepa_model", "facebook/vjepa2-vitl-fpc64-256")))
        frames = torch.rand(1, 16, 3, 256, 256)
        t0 = time.time()
        z = enc.encode(frames)
        return {
            "latent_shape": list(z.shape),
            "s_per_clip16": round(time.time() - t0, 3),
            "finite": bool(torch.isfinite(z).all()),
        }

    def sam2_check() -> dict[str, Any]:
        from world2.proxy.segment import Sam2Segmenter

        seg = Sam2Segmenter(model_id=str(cfg.get("sam2_model", "facebook/sam2.1-hiera-small")))
        img = np.random.default_rng(0).uniform(0, 1, (480, 640, 3)).astype(np.float32)
        img[100:300, 200:400] = 0.9
        t0 = time.time()
        vm = seg.segment(img, "probe")
        return {"n_segments": len(vm.segment_ids()), "s_per_image": round(time.time() - t0, 3)}

    def mujoco_check() -> dict[str, Any]:
        import mujoco

        from world2.capture.synthetic import simroom_program
        from world2.sim.world import World

        w = World.from_program(simroom_program())
        rep = w.settle(1.0)
        renderer = mujoco.Renderer(w.model, 240, 320)
        renderer.update_scene(w.data)
        img = renderer.render()
        return {"egl_render_mean": float(img.mean()), "penetration": rep.max_penetration, "max_speed": rep.max_speed}

    def pycolmap_check() -> dict[str, Any]:
        import tempfile

        from world2.capture.colmap import run_colmap
        from world2.capture.synthetic import SimRoomSpec, make_simroom
        from world2.common.io import write_image
        from world2.render.backend import get_renderer

        room = make_simroom(SimRoomSpec(spacing=0.03, image_w=480, image_h=360, n_ring=16, n_corner=4))
        r = get_renderer("auto")
        tmp = Path(tempfile.mkdtemp())
        imgs = tmp / "images"
        imgs.mkdir()
        for cam in room.cameras:
            write_image(
                imgs / f"{cam.name}.jpg", r.render(room.gaussians, cam, background=np.array([0.9, 0.9, 0.9])).rgb
            )
        sm = run_colmap(imgs, tmp / "colmap")
        return {"registered": sm.n_registered, "images": len(room.cameras), "points": int(sm.points_xyz.shape[0])}

    def mp4_check() -> dict[str, Any]:
        from world2.common.io import read_mp4, write_mp4

        frames = [np.full((48, 64, 3), i * 10, np.uint8) for i in range(8)]
        p = write_mp4(out_dir / "probe.mp4", frames, 8)
        back = read_mp4(p)
        return {"written": str(p), "frames_back": int(back.shape[0])}

    checks: list[tuple[str, Callable[[], dict[str, Any]]]] = [
        ("mp4", mp4_check),
        ("mujoco_egl", mujoco_check),
        ("gsplat", gsplat_check),
        ("vjepa2", vjepa_check),
        ("sam2", sam2_check),
        ("pycolmap", pycolmap_check),
    ]
    for name, fn in checks:
        if budget is not None and budget.should_stop():
            report["checks"][name] = {"status": "skipped", "reason": "budget"}
            continue
        _check(report, name, fn)
    report["ok"] = all(c.get("status") == "ok" for c in report["checks"].values())
    save_json(out_dir / "smoke_report.json", report)
    return {
        "ok": report["ok"],
        **{f"{k}_status": v.get("status") for k, v in report["checks"].items()},
        "gpu": report["versions"]["gpu"],
    }
