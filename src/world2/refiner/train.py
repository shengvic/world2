"""Resumable LoRA training of the proxy-conditioned refiner (M5, ADR-011).

Pairs come from the rollouts stage (``data.extract_pairs``: ``clips_per_rollout`` clips of
``frames`` frames per rollout, native size, ``context_view`` = the clip's first rgb frame by
default), split by rollout into train / validation (``split_rollouts``: every ``val_split_every``-th
rollout is held out — 30 of 300), VAE-encoded once into ``latents/`` (``LatentCache``, resumable,
seeded from an earlier run with the same cache signature found under any input root). Training:
``accum`` micro-batches of ``batch`` cached latents per optimizer step, the probe's recipe (fp16
autocast, fp32 adapter masters, GradScaler, gradient clipping, AdamW), cosine learning rate with
warm-up (``lr_at``), the condition dropped with probability ``cond_dropout`` so classifier-free
guidance over the conditioning is defined at sampling time, validation velocity loss at fixed
noise levels every ``val_every`` steps, atomic checkpoints ``ckpt_latest.pt`` (adapter + optimizer +
scaler + step) every ``ckpt_every`` steps, ``lora.pt`` (adapter only, see ``model.py`` for the
format) at the end, ``status: partial`` when the budget runs out. With ``fit_steps_to_budget`` (default)
the run measures its first ``probe_steps`` steps and, when fewer than ``steps`` fit the remaining
budget (validations and checkpoints included, ``budget_reserve_s`` kept back), shortens the cosine
schedule to that count so the kernel still ends ``complete`` with a decayed learning rate
(``steps_requested`` / ``steps_fit`` in the metrics). Promoted latent caches (``latent_roots``) make the
VAE encode a one-off per rollouts version.
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from world2.common.budget import TimeBudget
from world2.common.io import load_json, load_torch, save_json, save_torch
from world2.common.log import get_logger
from world2.refiner.backends import RefinerBackend, get_backend
from world2.refiner.data import (
    LatentCache,
    cache_signature,
    encode_pair,
    encode_rollouts,
    list_rollouts,
    split_rollouts,
    synthetic_pairs,
)
from world2.refiner.flow import shift_sigma
from world2.refiner.lora import trainable_parameters
from world2.refiner.model import adapter_state_dict, flow_loss, load_adapter, prepare_model

log = get_logger(__name__)

VAL_SIGMAS = (0.25, 0.5, 0.75)


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def lr_at(step: int, steps: int, cfg: dict[str, Any]) -> float:
    """``lr_schedule: cosine`` — linear warm-up over ``warmup_steps``, then cosine decay from ``lr``
    to ``lr × lr_min_frac`` at ``steps``; ``constant`` — ``lr`` throughout. A resumed run continues
    the same curve because it is a function of the global step."""
    lr = float(cfg.get("lr", 1e-4))
    if str(cfg.get("lr_schedule", "cosine")) != "cosine":
        return lr
    warm = int(cfg.get("warmup_steps", 100))
    if step < warm:
        return lr * (step + 1) / max(warm, 1)
    frac = float(cfg.get("lr_min_frac", 0.1))
    t = min(1.0, (step - warm) / max(steps - warm, 1))
    return lr * (frac + (1.0 - frac) * 0.5 * (1.0 + math.cos(math.pi * t)))


def build_caches(
    backend: RefinerBackend,
    out_dir: Path,
    cfg: dict[str, Any],
    rollouts_dir: Path | None,
    device: torch.device,
    budget: TimeBudget | None,
    seed_roots: list[Path] | None = None,
    latent_roots: list[Path] | None = None,
) -> dict[str, Any]:
    """Encode the train / val pairs into ``out_dir/latents/{train,val}``; synthetic pairs when there
    are no rollouts (tests). Latents are seeded from earlier runs of the stage (``seed_roots``, their
    ``latents/{train,val}``) and from promoted caches (``latent_roots``: folders holding ``train/`` and
    ``val/`` directly — the ``world2-refiner-latents-<scene>`` dataset), signature permitting."""
    frames = int(cfg.get("frames", 17))
    width, height = cfg.get("width"), cfg.get("height")
    context_view = str(cfg.get("context_view", "first_frame"))
    sig = cache_signature(cfg, rollouts_dir)
    info: dict[str, Any] = {"frames": frames, "width": width, "height": height, "context_view": context_view}
    info["signature"] = sig
    caches = {k: LatentCache(out_dir / "latents" / k, sig) for k in ("train", "val")}
    for k, c in caches.items():
        n = c.seed_from([*(r / "latents" / k for r in (seed_roots or [])), *(r / k for r in (latent_roots or []))])
        if n:
            info[f"seeded_{k}"] = n
    if rollouts_dir is None:
        n_syn = int(cfg.get("n_synthetic", 4))
        pairs = synthetic_pairs(n_syn + 2, frames, int(width or 32), int(cfg.get("seed", 0)))
        for k, sub in (("train", pairs[:n_syn]), ("val", pairs[n_syn:])):
            for p in sub:
                if not caches[k].has(p["name"]):
                    caches[k].put(encode_pair(backend, p, device))
        info.update({"n_train": n_syn, "n_val": 2, "source": "synthetic"})
        return {**info, "caches": caches}
    dirs = list_rollouts(rollouts_dir)
    train_dirs, val_dirs = split_rollouts(
        dirs, int(cfg.get("val_split_every", 10)), cfg.get("max_train_rollouts"), cfg.get("max_val_rollouts", 30)
    )
    info["n_rollouts"] = len(dirs)
    info["val_rollouts"] = [d.name for d in val_dirs]
    splits: list[tuple[str, list[Path], int]] = [
        ("val", val_dirs, 1),
        ("train", train_dirs, int(cfg.get("clips_per_rollout", 1))),
    ]
    for k, sub_dirs, clips in splits:
        r = encode_rollouts(
            backend, sub_dirs, caches[k], frames, width, height, clips, device, budget, context_view=context_view
        )
        info[f"n_{k}"] = len(r["names"])
        info[f"encode_{k}"] = {kk: v for kk, v in r.items() if kk != "names"}
        if r["stopped"]:
            log.warning("budget: encoding of the %s split stopped after %d clips", k, len(r["names"]))
    info["source"] = str(rollouts_dir)
    return {**info, "caches": caches}


@torch.no_grad()
def validate(
    transformer: torch.nn.Module,
    cache: LatentCache,
    prompt: torch.Tensor,
    shift: float,
    device: torch.device,
    autocast: bool,
    max_pairs: int = 16,
    dtype: torch.dtype = torch.float32,
) -> dict[str, float]:
    """Mean velocity loss over the val pairs at fixed (shifted) noise levels, same noise seed each time."""
    transformer.eval()
    out: dict[str, float] = {}
    names = cache.names()[:max_pairs]
    for s in VAL_SIGMAS:
        losses = []
        for i, n in enumerate(names):
            d = cache.get(n, device, dtype)
            g = torch.Generator().manual_seed(1000 + i)
            sigma = shift_sigma(torch.full((1,), s), shift).to(device)
            losses.append(
                float(flow_loss(transformer, d["x0"], d["cond"], prompt, shift, g, sigma=sigma, autocast=autocast))
            )
        out[f"val_loss_s{s}"] = float(np.mean(losses)) if losses else float("nan")
    out["val_loss"] = float(np.mean([v for k, v in out.items() if k.startswith("val_loss_s")]))
    transformer.train()
    return out


def train_refiner(
    out_dir: Path,
    cfg: dict[str, Any],
    budget: TimeBudget | None = None,
    rollouts_dir: Path | None = None,
    resume_roots: list[Path] | None = None,
    latent_roots: list[Path] | None = None,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    device = _device()
    cuda = device.type == "cuda"
    backend_kind = str(cfg.get("backend", "auto"))
    if backend_kind == "auto" and not cuda:
        return {"complete": True, "status": "skipped: no CUDA"}
    t0 = time.time()
    backend = get_backend(backend_kind, cfg, device)
    if backend is None:
        return {"complete": True, "status": "skipped: diffusers not available"}
    res: dict[str, Any] = {"backend": backend.name, "shift": backend.shift, "load_s": time.time() - t0}
    res["env"] = {
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(device) if cuda else None,
    }
    res.update(prepare_model(backend, int(cfg.get("rank", 16)), float(cfg.get("alpha", 16)), cfg.get("lora_targets")))
    tr = backend.transformer
    seed_roots = [r for r in (resume_roots or []) if r.is_dir() and r != out_dir]
    lat_roots = [r for r in (latent_roots or []) if r.is_dir()]
    data = build_caches(backend, out_dir, cfg, rollouts_dir, device, budget, seed_roots, lat_roots)
    caches = data.pop("caches")
    res["data"] = data
    train_names = caches["train"].names()
    if not train_names:
        res["status"] = "failed: no training pairs"
        save_json(out_dir / "metrics.json", res)
        return {"complete": True, **res}
    backend.codec_to("cpu")
    if cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    params = list(trainable_parameters(tr))
    opt = torch.optim.AdamW(params, lr=float(cfg.get("lr", 1e-4)), weight_decay=float(cfg.get("weight_decay", 0.0)))
    scaler = torch.amp.GradScaler("cuda", enabled=cuda)
    prompt = backend.prompt_embeds.to(device)
    steps = int(cfg.get("steps", 3000))
    batch = int(cfg.get("batch", 2))
    accum = max(1, int(cfg.get("accum", 1)))  # optimizer steps count; each sees accum × batch clips
    cond_dropout = float(cfg.get("cond_dropout", 0.1))
    log_every, val_every, ckpt_every = (
        int(cfg.get(k, d)) for k, d in (("log_every", 25), ("val_every_steps", 500), ("ckpt_every", 250))
    )
    step = 0
    history: list[dict[str, Any]] = []
    val_history: list[dict[str, Any]] = []
    # resume: this run's folder first, then earlier runs under the input roots (same cache signature)
    for root in [out_dir, *seed_roots]:
        ck = root / "ckpt_latest.pt"
        if ck.exists():
            state = load_torch(ck)
            if "signature" in state and state["signature"] != data["signature"]:
                log.warning("not resuming from %s: signature %s differs", ck, state["signature"])
                continue
            load_adapter(tr, state["adapter"])
            opt.load_state_dict(state["optimizer"])
            scaler.load_state_dict(state["scaler"])
            step = int(state["step"])
            history, val_history = list(state.get("history", [])), list(state.get("val_history", []))
            res["resumed_from"] = f"{ck} (step {step})"
            log.info("resumed from %s at step %d", ck, step)
            break
    gen = torch.Generator().manual_seed(int(cfg.get("seed", 0)) + step)
    tr.train()
    times: list[float] = []
    stopped = False
    # pairs are small (fp16 latents): keep the whole train split on the device
    dtype = torch.float16 if cuda else torch.float32
    lat = {n: caches["train"].get(n, device, dtype) for n in train_names}

    def checkpoint() -> None:
        save_torch(
            out_dir / "ckpt_latest.pt",
            {
                "adapter": adapter_state_dict(tr),
                "optimizer": opt.state_dict(),
                "scaler": scaler.state_dict(),
                "step": step,
                "history": history[-2000:],
                "val_history": val_history,
                "config": {k: v for k, v in cfg.items() if isinstance(v, (int, float, str, bool, list))},
                "signature": data["signature"],
            },
        )
        save_json(out_dir / "state.json", {"step": step, "steps": steps})

    val_s = 0.0
    if step == 0 and val_every > 0 and caches["val"].names():
        t_val = time.time()
        v = validate(tr, caches["val"], prompt, backend.shift, device, cuda, dtype=dtype)
        val_s = time.time() - t_val
        val_history.append({"step": 0, **v})
        log.info("step 0 val %.4f (%.0f s)", v["val_loss"], val_s)
    steps_requested = steps
    probe_steps = int(cfg.get("probe_steps", 10))
    fit_to_budget = bool(cfg.get("fit_steps_to_budget", True)) and budget is not None and budget.deadline is not None
    while step < steps:
        if budget is not None and budget.should_stop():
            stopped = True
            break
        if fit_to_budget and len(times) == probe_steps:
            # the run has to end with a decayed schedule and `complete`: shorten the cosine curve to the
            # steps that fit the remaining budget at the measured pace (+ validations + checkpoints)
            assert budget is not None
            t_step = float(np.median(times[1:])) if len(times) > 1 else float(times[0])
            per_step = (
                t_step + (val_s / val_every if val_every > 0 else 0.0) + (2.0 / ckpt_every if ckpt_every > 0 else 0.0)
            )
            fit = step + int(
                max(0.0, budget.remaining() - float(cfg.get("budget_reserve_s", 120))) / max(per_step, 1e-6)
            )
            if fit < steps:
                log.warning(
                    "budget: %d of %d steps fit at %.2f s/step (+%.0f s per validation): schedule shortened",
                    fit,
                    steps,
                    t_step,
                    val_s,
                )
                steps = max(fit, step + 1)
            res["steps_fit"] = steps
            res["s_per_step_probe"] = t_step
        lr_now = lr_at(step, steps, cfg)
        for g in opt.param_groups:
            g["lr"] = lr_now
        if cuda:
            torch.cuda.synchronize(device)
        t1 = time.time()
        loss_sum = 0.0
        for _ in range(accum):
            idx = torch.randint(0, len(train_names), (batch,), generator=gen).tolist()
            x0 = torch.cat([lat[train_names[i]]["x0"] for i in idx], 0)
            cond = torch.cat([lat[train_names[i]]["cond"] for i in idx], 0)
            loss = flow_loss(tr, x0, cond, prompt, backend.shift, gen, autocast=cuda, cond_dropout=cond_dropout)
            scaler.scale(loss / accum).backward()
            loss_sum += float(loss.item()) / accum
        scaler.unscale_(opt)
        gn = torch.nn.utils.clip_grad_norm_(params, float(cfg.get("grad_clip", 1.0)))
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        if cuda:
            torch.cuda.synchronize(device)
        times.append(time.time() - t1)
        step += 1
        history.append({"step": step, "loss": loss_sum, "grad_norm": float(gn), "lr": lr_now})
        if step % log_every == 0 or step == 1:
            recent = [h["loss"] for h in history[-log_every:]]
            log.info(
                "step %d/%d loss %.4f (mean %.4f) lr %.2e %.2f s/step",
                step,
                steps,
                history[-1]["loss"],
                float(np.mean(recent)),
                lr_now,
                float(np.mean(times[-log_every:])),
            )
        if val_every > 0 and step % val_every == 0 and caches["val"].names():
            v = validate(tr, caches["val"], prompt, backend.shift, device, cuda, dtype=dtype)
            val_history.append({"step": step, **v})
            log.info(
                "step %d val %.4f (%s)", step, v["val_loss"], {k: round(x, 4) for k, x in v.items() if k != "val_loss"}
            )
        if ckpt_every > 0 and step % ckpt_every == 0:
            checkpoint()
    if val_every > 0 and caches["val"].names() and (not val_history or val_history[-1]["step"] != step):
        v = validate(tr, caches["val"], prompt, backend.shift, device, cuda, dtype=dtype)
        val_history.append({"step": step, **v})
    checkpoint()
    save_torch(
        out_dir / "lora.pt",
        {
            "adapter": adapter_state_dict(tr),
            "step": step,
            "rank": int(cfg.get("rank", 16)),
            "alpha": float(cfg.get("alpha", 16)),
            "lora_targets": cfg.get("lora_targets"),
            "frames": data["frames"],
            "width": data["width"],
            "height": data["height"],
            "model": cfg.get("model"),
            "context_view": data["context_view"],
            "cond_dropout": cond_dropout,
            "signature": data["signature"],
        },
    )
    k = max(1, min(50, len(history) // 10))
    res.update(
        {
            "step": step,
            "steps": steps,
            "steps_requested": steps_requested,
            "first_step_s": float(times[0]) if times else None,
            "val_s": val_s,
            "batch": batch,
            "accum": accum,
            "cond_dropout": cond_dropout,
            "lr_schedule": str(cfg.get("lr_schedule", "cosine")),
            "s_per_step": float(np.mean(times[1:])) if len(times) > 1 else (float(times[0]) if times else None),
            "steps_this_run": len(times),
            "loss_start": float(np.mean([h["loss"] for h in history[:k]])) if history else None,
            "loss_end": float(np.mean([h["loss"] for h in history[-k:]])) if history else None,
            "val": val_history,
            "val_start": val_history[0]["val_loss"] if val_history else None,
            "val_end": val_history[-1]["val_loss"] if val_history else None,
            "history": history[:: max(1, len(history) // 300)],
            "seconds": time.time() - t0,
            "complete": not stopped and step >= steps,
            "status": "ok" if (not stopped and step >= steps) else "partial",
        }
    )
    if cuda:
        res["peak_gb"] = torch.cuda.max_memory_allocated(device) / 1e9
    save_json(out_dir / "history.json", {"loss": history, "val": val_history})  # the stage runner drops `history`
    save_json(out_dir / "metrics.json", res)
    return res


def find_checkpoint(train_dir: Path) -> Path | None:
    for name in ("lora.pt", "ckpt_latest.pt"):
        if (train_dir / name).exists():
            return train_dir / name
    return None


def train_state(train_dir: Path) -> dict[str, Any]:
    p = train_dir / "state.json"
    return load_json(p) if p.exists() else {}
