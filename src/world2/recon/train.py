"""Resumable Gaussian-splat training. GPU: gsplat + MCMC densification; CPU: tiny plain Adam fit."""

from __future__ import annotations

import math
import time
from collections.abc import Mapping
from contextlib import nullcontext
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
    ordered_gradients: bool = False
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


def _save_ckpt(
    run_dir: Path,
    params: dict[str, torch.nn.Parameter],
    step: int,
    meta: dict[str, Any],
    training: dict[str, Any] | None = None,
) -> None:
    save_torch(
        run_dir / "ckpt_latest.pt",
        {"step": step, "params": {k: v.detach().cpu() for k, v in params.items()}, "meta": meta, "training": training},
    )
    save_json(run_dir / "state.json", {"step": step, **meta})


def _load_ckpt(
    run_dir: Path, ds: ColmapDataset
) -> tuple[int, dict[str, torch.Tensor], dict[str, Any], dict[str, Any] | None] | None:
    if ds.view_split is not None and ds.split != "train":
        raise ValueError("Cannot train with held-out panorama views")
    p = run_dir / "ckpt_latest.pt"
    if not p.exists():
        return None
    d = load_torch(p)
    meta = d.get("meta", {})
    if any(meta.get(key) != ds.checkpoint_meta.get(key) for key in ("split_sha256", "inputs_sha256")):
        raise ValueError("Reconstruction split or inputs changed. Use a fresh output directory.")
    return int(d["step"]), d["params"], d.get("meta", {}), d.get("training")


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
    training = None
    ck = _load_ckpt(run_dir, ds)
    if ck is not None:
        start, saved, _, training = ck
        for k, v in saved.items():
            params[k] = torch.nn.Parameter(v.clone())
        opts = _make_optimizers(params, cfg, scene_scale)
    rng = np.random.default_rng(cfg.seed + start)
    if training is not None:
        for name, opt in opts.items():
            opt.load_state_dict(training["optimizers"][name])
        rng.bit_generator.state = training["rng"]
    elif start:
        log.warning("legacy CPU checkpoint has no optimizer/RNG state; resume is approximate")
    total = steps or cfg.max_steps
    bg = torch.tensor(cfg.background, dtype=torch.float32)
    completed = start

    def checkpoint() -> None:
        _save_ckpt(
            run_dir,
            params,
            completed,
            {**init.meta, **ds.checkpoint_meta, "backend": "cpu"},
            {"optimizers": {name: opt.state_dict() for name, opt in opts.items()}, "rng": rng.bit_generator.state},
        )

    for step in range(start, total):
        item = ds[int(rng.integers(len(ds)))]
        gs = GaussianSet.from_params(params, init.object_ids)
        render, _depth, _alpha = renderer.render_torch(gs, item.camera, background=bg)
        loss = photometric_loss(render, item.image, cfg.ssim_weight, valid=item.valid)
        for o in opts.values():
            o.zero_grad(set_to_none=True)
        loss.backward()
        for o in opts.values():
            o.step()
        completed = step + 1
        if (step + 1) % cfg.log_every == 0:
            log.info("cpu step %d loss %.4f", step + 1, float(loss.detach()))
        if (step + 1) % cfg.checkpoint_every == 0 or budget.should_stop():
            checkpoint()
            if budget.should_stop():
                log.warning("time budget exhausted at step %d", step + 1)
                break
    checkpoint()
    out = GaussianSet.from_params(
        {k: v.detach() for k, v in params.items()},
        init.object_ids,
        {**init.meta, **ds.checkpoint_meta, "steps": completed, "backend": "cpu"},
    )
    return out


def _capture_gsplat_training(
    optimizers: Mapping[str, torch.optim.Optimizer],
    scheduler: torch.optim.lr_scheduler.ExponentialLR,
    rng: np.random.Generator,
    strategy_state: dict[str, Any],
    cfg: ReconConfig,
) -> dict[str, Any]:
    return {
        "version": 1,
        "config": cfg.model_dump(exclude={"checkpoint_every", "log_every"}),
        "optimizers": {name: opt.state_dict() for name, opt in optimizers.items()},
        "scheduler": scheduler.state_dict(),
        "strategy": strategy_state,
        "rng": rng.bit_generator.state,
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def _restore_gsplat_training(
    training: dict[str, Any] | None,
    optimizers: Mapping[str, torch.optim.Optimizer],
    scheduler: torch.optim.lr_scheduler.ExponentialLR,
    rng: np.random.Generator,
    cfg: ReconConfig,
) -> dict[str, Any]:
    if not training or training.get("version") != 1:
        raise ValueError("GPU checkpoint lacks resumable training state; use a fresh output directory")
    # Checkpoints predating ordered reductions always used the standard rasterizer.
    if {"ordered_gradients": False, **training["config"]} != cfg.model_dump(exclude={"checkpoint_every", "log_every"}):
        raise ValueError("GPU checkpoint config changed; use a fresh output directory")
    for name, opt in optimizers.items():
        opt.load_state_dict(training["optimizers"][name])
    scheduler.load_state_dict(training["scheduler"])
    rng.bit_generator.state = training["rng"]
    torch.set_rng_state(training["torch_rng"])
    if training["cuda_rng"]:
        torch.cuda.set_rng_state_all(training["cuda_rng"])
    return dict(training["strategy"])


def train_gsplat(
    cfg: ReconConfig, ds: ColmapDataset, init: GaussianSet, run_dir: Path, budget: TimeBudget | None = None
) -> GaussianSet:
    """gsplat training with the MCMC strategy (CUDA). Checkpoints every ``checkpoint_every`` steps
    and on budget exhaustion; restores optimizer, schedule, strategy and RNG state."""
    # SSIM uses depthwise convolutions. Their input gradients must also be reproducible.
    flags = (
        torch.backends.cudnn.flags(enabled=True, benchmark=False, deterministic=True)
        if cfg.ordered_gradients
        else nullcontext()
    )
    with flags:
        return _train_gsplat(cfg, ds, init, run_dir, budget)


def _train_gsplat(
    cfg: ReconConfig, ds: ColmapDataset, init: GaussianSet, run_dir: Path, budget: TimeBudget | None
) -> GaussianSet:
    from gsplat import rasterization  # type: ignore[import-not-found]
    from gsplat.strategy import MCMCStrategy  # type: ignore[import-not-found]

    from world2.recon.ordered import OrderedSampling, ordered_rasterization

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
    training = None
    ck = _load_ckpt(run_dir, ds)
    if ck is not None:
        start, saved, _, training = ck
        for name in list(params.keys()):
            params[name] = torch.nn.Parameter(saved[name].to(dev))
        optimizers = {
            name: torch.optim.Adam([{"params": p, "lr": lrs[name], "name": name}], eps=1e-15)
            for name, p in params.items()
        }
        log.info("resumed from step %d with %d Gaussians", start, len(params["means"]))
    means_sched = torch.optim.lr_scheduler.ExponentialLR(optimizers["means"], gamma=0.01 ** (1.0 / cfg.max_steps))
    rng = np.random.default_rng(cfg.seed)
    if ck is not None:
        state = _restore_gsplat_training(training, optimizers, means_sched, rng, cfg)
    strategy.check_sanity(params, optimizers)
    bg = torch.tensor(cfg.background, dtype=torch.float32, device=dev)[None]
    t0 = time.time()
    completed = start

    def checkpoint() -> None:
        _save_ckpt(
            run_dir,
            dict(params.items()),
            completed,
            {**init.meta, **ds.checkpoint_meta, "backend": "gsplat"},
            _capture_gsplat_training(optimizers, means_sched, rng, state, cfg),
        )

    for step in range(start, cfg.max_steps):
        item = ds[int(rng.integers(len(ds)))]
        cam = item.camera
        target = item.image.to(dev)
        sh_deg = min(step // cfg.sh_degree_interval, cfg.sh_degree)
        colors = torch.cat([params["sh0"], params["shN"]], 1)
        viewmat = torch.as_tensor(cam.viewmat, dtype=torch.float32, device=dev)[None]
        K = torch.as_tensor(cam.K, dtype=torch.float32, device=dev)[None]
        raster_args = (
            params["means"],
            params["quats"],
            torch.exp(params["scales"]),
            torch.sigmoid(params["opacities"]),
            colors,
            viewmat,
            K,
            cam.w,
            cam.h,
        )
        if cfg.ordered_gradients:
            renders, alphas, info = ordered_rasterization(*raster_args, sh_degree=sh_deg)
        else:
            renders, alphas, info = rasterization(*raster_args, sh_degree=sh_deg, packed=False, render_mode="RGB")
        # background composited here, not through gsplat's ``backgrounds=`` (see render.backend)
        render = renders[0] + (1.0 - alphas[0]) * bg[0]
        valid = None if item.valid is None else item.valid.to(dev)
        loss = photometric_loss(render, target, cfg.ssim_weight, valid=valid)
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
        sampling = OrderedSampling() if cfg.ordered_gradients and step % cfg.refine_every == 0 else nullcontext()
        with sampling:
            strategy.step_post_backward(params, optimizers, state, step, info, lr=means_sched.get_last_lr()[0])
        means_sched.step()
        completed = step + 1
        if (step + 1) % cfg.log_every == 0:
            log.info(
                "step %d loss %.4f gaussians %d %.1fs",
                step + 1,
                float(loss.detach()),
                len(params["means"]),
                time.time() - t0,
            )
        if (step + 1) % cfg.checkpoint_every == 0 or budget.should_stop():
            checkpoint()
            if budget.should_stop():
                log.warning("time budget exhausted at step %d", step + 1)
                break
    checkpoint()
    out = GaussianSet(
        params["means"].detach(),
        params["quats"].detach(),
        params["scales"].detach(),
        params["opacities"].detach(),
        params["sh0"].detach(),
        params["shN"].detach(),
        torch.full((len(params["means"]),), -1, dtype=torch.int64, device=dev),
        {**init.meta, **ds.checkpoint_meta, "steps": completed, "backend": "gsplat"},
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
