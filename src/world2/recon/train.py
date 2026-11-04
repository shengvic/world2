"""Resumable Gaussian-splat training. GPU: gsplat + MCMC densification; CPU: tiny plain Adam fit."""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from pydantic import BaseModel

from world2.common.budget import TimeBudget
from world2.common.io import load_json, load_torch, save_json, save_torch
from world2.common.log import get_logger
from world2.recon.dataset import ColmapDataset
from world2.recon.gaussians import GaussianSet
from world2.recon.losses import photometric_loss
from world2.render.backend import CpuSplatRenderer

log = get_logger("world2.recon")


class ReconConfig(BaseModel):
    max_steps: int = 7000
    sh_degree: int = 3
    sh_degree_interval: int = 1000
    cap_max: int = 600_000
    init_opacity: float = 0.1
    lr_means: float = 1.6e-4  # scaled by scene scale
    lr_scales: float = 5e-3
    lr_quats: float = 1e-3
    lr_opacities: float = 5e-2
    lr_sh0: float = 2.5e-3
    lr_shN: float = 2.5e-3 / 20
    ssim_weight: float = 0.2
    opacity_reg: float = 0.01
    scale_reg: float = 0.01
    refine_start: int = 500
    refine_stop: int = 25_000
    refine_every: int = 100
    checkpoint_every: int = 1000
    log_every: int = 100
    downscale: float = 1.0
    max_image_side: int = 1024
    backend: str = "auto"  # auto | gsplat | cpu
    seed: int = 0
    background: list[float] = [0.0, 0.0, 0.0]


def _make_optimizers(
    params: dict[str, torch.nn.Parameter], cfg: ReconConfig, scene_scale: float
) -> dict[str, torch.optim.Optimizer]:
    lrs = {
        "means": cfg.lr_means * scene_scale,
        "scales_log": cfg.lr_scales,
        "quats": cfg.lr_quats,
        "opacities_logit": cfg.lr_opacities,
        "sh0": cfg.lr_sh0,
        "shN": cfg.lr_shN,
    }
    return {k: torch.optim.Adam([p], lr=lrs[k], eps=1e-15) for k, p in params.items()}


def _save_ckpt(run_dir: Path, params: dict[str, torch.nn.Parameter], step: int, meta: dict[str, Any]) -> None:
    save_torch(
        run_dir / "ckpt_latest.pt",
        {"step": step, "params": {k: v.detach().cpu() for k, v in params.items()}, "meta": meta},
    )
    save_json(run_dir / "state.json", {"step": step, **meta})


def _load_ckpt(run_dir: Path) -> tuple[int, dict[str, torch.Tensor], dict[str, Any]] | None:
    p = run_dir / "ckpt_latest.pt"
    if not p.exists():
        return None
    d = load_torch(p)
    return int(d["step"]), d["params"], d.get("meta", {})


def train_cpu(
    cfg: ReconConfig,
    ds: ColmapDataset,
    init: GaussianSet,
    run_dir: Path,
    budget: TimeBudget | None = None,
    steps: int | None = None,
) -> GaussianSet:
    """Plain Adam fit with the CPU renderer (no densification). For tests and tiny scenes."""
    budget = budget or TimeBudget.unlimited()
    run_dir.mkdir(parents=True, exist_ok=True)
    renderer = CpuSplatRenderer()
    params = init.param_dict()
    for k in list(params):
        if k == "shN" and params[k].numel() == 0:
            params[k] = torch.nn.Parameter(torch.zeros(len(init), 0, 3))
    scene_scale = ds.scene_scale()
    opts = _make_optimizers(params, cfg, scene_scale)
    start = 0
    ck = _load_ckpt(run_dir)
    if ck is not None:
        start, saved, _ = ck
        for k, v in saved.items():
            params[k] = torch.nn.Parameter(v.clone())
        opts = _make_optimizers(params, cfg, scene_scale)
    rng = np.random.default_rng(cfg.seed + start)
    total = steps or cfg.max_steps
    bg = torch.tensor(cfg.background, dtype=torch.float32)
    step = start
    for step in range(start, total):
        item = ds[int(rng.integers(len(ds)))]
        gs = GaussianSet.from_params(params, init.object_ids)
        render, _depth, _alpha = renderer.render_torch(gs, item.camera, background=bg)
        loss = photometric_loss(render, item.image, cfg.ssim_weight)
        for o in opts.values():
            o.zero_grad(set_to_none=True)
        loss.backward()
        for o in opts.values():
            o.step()
        if (step + 1) % cfg.log_every == 0:
            log.info("cpu step %d loss %.4f", step + 1, float(loss.detach()))
        if (step + 1) % cfg.checkpoint_every == 0 or budget.should_stop():
            _save_ckpt(run_dir, params, step + 1, {"backend": "cpu"})
            if budget.should_stop():
                log.warning("time budget exhausted at step %d", step + 1)
                break
    _save_ckpt(run_dir, params, step + 1, {"backend": "cpu"})
    out = GaussianSet.from_params(
        {k: v.detach() for k, v in params.items()}, init.object_ids, {"steps": step + 1, "backend": "cpu"}
    )
    return out


def train_gsplat(
    cfg: ReconConfig, ds: ColmapDataset, init: GaussianSet, run_dir: Path, budget: TimeBudget | None = None
) -> GaussianSet:
    """gsplat training with the MCMC strategy (CUDA). Checkpoints every ``checkpoint_every`` steps
    and on budget exhaustion; resumes from ``ckpt_latest.pt`` [verify against gsplat >= 1.5 API]."""
    from gsplat import rasterization  # type: ignore[import-not-found]
    from gsplat.strategy import MCMCStrategy  # type: ignore[import-not-found]

    budget = budget or TimeBudget.unlimited()
    run_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda")
    torch.manual_seed(cfg.seed)
    scene_scale = ds.scene_scale()
    init = init.to(dev)
    k = (cfg.sh_degree + 1) ** 2 - 1
    params = torch.nn.ParameterDict(
        {
            "means": torch.nn.Parameter(init.means.clone()),
            "scales": torch.nn.Parameter(init.scales_log.clone()),
            "quats": torch.nn.Parameter(init.quats.clone()),
            "opacities": torch.nn.Parameter(init.opacities_logit.clone()),
            "sh0": torch.nn.Parameter(init.sh0.clone()),
            "shN": torch.nn.Parameter(
                torch.zeros(len(init), k, 3, device=dev) if init.shN.shape[1] != k else init.shN.clone()
            ),
        }
    ).to(dev)
    lrs = {
        "means": cfg.lr_means * scene_scale,
        "scales": cfg.lr_scales,
        "quats": cfg.lr_quats,
        "opacities": cfg.lr_opacities,
        "sh0": cfg.lr_sh0,
        "shN": cfg.lr_shN,
    }
    optimizers = {
        name: torch.optim.Adam([{"params": p, "lr": lrs[name], "name": name}], eps=1e-15) for name, p in params.items()
    }
    strategy = MCMCStrategy(
        cap_max=cfg.cap_max,
        noise_lr=5e5,
        refine_start_iter=cfg.refine_start,
        refine_stop_iter=cfg.refine_stop,
        refine_every=cfg.refine_every,
        min_opacity=0.005,
    )
    strategy.check_sanity(params, optimizers)
    state = strategy.initialize_state()
    start = 0
    ck = _load_ckpt(run_dir)
    if ck is not None:
        start, saved, _ = ck
        for name in list(params.keys()):
            params[name] = torch.nn.Parameter(saved[name].to(dev))
        optimizers = {
            name: torch.optim.Adam([{"params": p, "lr": lrs[name], "name": name}], eps=1e-15)
            for name, p in params.items()
        }
        log.info("resumed from step %d with %d Gaussians", start, len(params["means"]))
    means_sched = torch.optim.lr_scheduler.ExponentialLR(optimizers["means"], gamma=0.01 ** (1.0 / cfg.max_steps))
    for _ in range(start):
        means_sched.step()
    rng = np.random.default_rng(cfg.seed + start)
    bg = torch.tensor(cfg.background, dtype=torch.float32, device=dev)[None]
    t0 = time.time()
    step = start
    for step in range(start, cfg.max_steps):
        item = ds[int(rng.integers(len(ds)))]
        cam = item.camera
        target = item.image.to(dev)
        sh_deg = min(step // cfg.sh_degree_interval, cfg.sh_degree)
        colors = torch.cat([params["sh0"], params["shN"]], 1)
        viewmat = torch.as_tensor(cam.viewmat, dtype=torch.float32, device=dev)[None]
        K = torch.as_tensor(cam.K, dtype=torch.float32, device=dev)[None]
        renders, alphas, info = rasterization(
            params["means"],
            params["quats"],
            torch.exp(params["scales"]),
            torch.sigmoid(params["opacities"]),
            colors,
            viewmat,
            K,
            cam.w,
            cam.h,
            sh_degree=sh_deg,
            packed=False,
            render_mode="RGB",
        )
        # background composited here, not through gsplat's ``backgrounds=`` (see render.backend)
        render = renders[0] + (1.0 - alphas[0]) * bg[0]
        loss = photometric_loss(render, target, cfg.ssim_weight)
        loss = (
            loss
            + cfg.opacity_reg * torch.sigmoid(params["opacities"]).mean()
            + cfg.scale_reg * torch.exp(params["scales"]).mean()
        )
        strategy.step_pre_backward(params, optimizers, state, step, info)
        loss.backward()
        # same order as gsplat's simple_trainer: optimizer step, then the MCMC relocation / noise hook
        for o in optimizers.values():
            o.step()
            o.zero_grad(set_to_none=True)
        strategy.step_post_backward(params, optimizers, state, step, info, lr=means_sched.get_last_lr()[0])
        means_sched.step()
        if (step + 1) % cfg.log_every == 0:
            log.info(
                "step %d loss %.4f gaussians %d %.1fs",
                step + 1,
                float(loss.detach()),
                len(params["means"]),
                time.time() - t0,
            )
        if (step + 1) % cfg.checkpoint_every == 0 or budget.should_stop():
            _save_ckpt(run_dir, {k_: v for k_, v in params.items()}, step + 1, {"backend": "gsplat"})
            if budget.should_stop():
                log.warning("time budget exhausted at step %d", step + 1)
                break
    _save_ckpt(run_dir, {k_: v for k_, v in params.items()}, step + 1, {"backend": "gsplat"})
    out = GaussianSet(
        params["means"].detach(),
        params["quats"].detach(),
        params["scales"].detach(),
        params["opacities"].detach(),
        params["sh0"].detach(),
        params["shN"].detach(),
        torch.full((len(params["means"]),), -1, dtype=torch.int64, device=dev),
        {"steps": step + 1, "backend": "gsplat"},
    )
    return out.to("cpu")


def train(
    cfg: ReconConfig, ds: ColmapDataset, init: GaussianSet, run_dir: Path, budget: TimeBudget | None = None
) -> GaussianSet:
    backend = cfg.backend
    if backend == "auto":
        from world2.render.backend import gsplat_available

        backend = "gsplat" if gsplat_available() else "cpu"
    if backend == "gsplat":
        return train_gsplat(cfg, ds, init, run_dir, budget)
    return train_cpu(cfg, ds, init, run_dir, budget)


def training_state(run_dir: Path) -> dict[str, Any] | None:
    p = Path(run_dir) / "state.json"
    return load_json(p) if p.exists() else None


def steps_done(run_dir: Path) -> int:
    st = training_state(Path(run_dir))
    return int(st["step"]) if st else 0


def is_complete(run_dir: Path, cfg: ReconConfig) -> bool:
    return steps_done(run_dir) >= cfg.max_steps


def _unused() -> float:  # keep math imported for future schedules
    return math.pi
