"""T4 feasibility probe for the optional proxy-conditioned video refiner (ADR-002 gate, ADR-011).

Measures what a LoRA fine-tune of Wan2.1-T2V-1.3B costs on real (proxy video, context view) →
photoreal video pairs from the rollouts stage: peak GPU memory and seconds per training step at
``frames × size × size`` (default 17 × 256 × 256: the VAE needs ``4 k + 1`` frames, 17 is the valid
length nearest the 16-frame gate), the loss trend over ≥ 20 steps, the time of a 20-step inference,
and one qualitative grid (proxy | refined | target). Go/no-go: ``peak_gb < max_gb`` (14) and
``s_per_step < max_s_per_step`` (8). If the first configuration runs out of memory, ONE fallback
(fewer frames) is tried and both attempts are recorded. Writes ``probe.json`` and ``sample_grid.png``.

Recipe (per docs/01 §9 and the roadmap's risk table): transformer + VAE only in fp16 (the ≈ 11 GB
umT5 text encoder never loads — ``fetch_models`` stores the fixed prompt embedding next to the
snapshot), LoRA on the attention projections with fp32 master weights + GradScaler, gradient
checkpointing, conditioning by channel concatenation through a zero-initialised widened patch
embedding, rectified-flow loss with the pipeline's shifted schedule, VAE off the GPU while training.
"""

from __future__ import annotations

import gc
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from world2.common.budget import TimeBudget
from world2.common.io import read_mp4, save_json, write_image
from world2.common.log import get_logger
from world2.refiner.backends import RefinerBackend, get_backend
from world2.refiner.conditioning import build_condition, expand_patch_embedding, with_condition
from world2.refiner.flow import add_noise, euler_step, inference_sigmas, sample_sigmas, velocity_target
from world2.refiner.lora import inject_lora, trainable_parameters

log = get_logger(__name__)

DEFAULT_MODEL = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"


# ------------------------------------------------------------------------------------------------
# data: (proxy clip, target clip, context view) from rendered rollouts


def _resize_clip(frames_u8: np.ndarray, size: int) -> np.ndarray:
    import cv2

    if frames_u8.shape[1] == size and frames_u8.shape[2] == size:
        return frames_u8
    return np.stack([cv2.resize(f, (size, size), interpolation=cv2.INTER_AREA) for f in frames_u8])


def _to_video_tensor(frames_u8: np.ndarray) -> torch.Tensor:
    """uint8 (F, H, W, 3) → float (1, 3, F, H, W) in [−1, 1]."""
    t = torch.from_numpy(np.ascontiguousarray(frames_u8)).float().div_(127.5).sub_(1.0)
    return t.permute(3, 0, 1, 2).unsqueeze(0)


def _to_u8(video: torch.Tensor) -> np.ndarray:
    """(1, 3, F, H, W) in [−1, 1] → uint8 (F, H, W, 3)."""
    v = ((video[0].detach().float().clamp(-1, 1) + 1.0) * 127.5).round().permute(1, 2, 3, 0).cpu().numpy()
    return v.astype(np.uint8)


def load_pairs(
    rollouts_dir: Path, n_pairs: int, frames: int, size: int, context_offset: int = 10
) -> list[dict[str, Any]]:
    """The first ``frames`` frames of ``proxy.mp4`` / ``rgb.mp4`` of ``n_pairs`` rollouts spread over
    the stage output, plus a context view: the rgb frame ``context_offset`` frames after the clip
    (a real render of the same scene that is not one of the target frames)."""
    root = rollouts_dir / "rollouts" if (rollouts_dir / "rollouts").is_dir() else rollouts_dir
    dirs = sorted(d for d in root.iterdir() if d.is_dir() and (d / "proxy.mp4").exists() and (d / "rgb.mp4").exists())
    if not dirs:
        raise FileNotFoundError(f"no rollouts with proxy.mp4 + rgb.mp4 under {root}")
    step = max(1, len(dirs) // max(n_pairs, 1))
    pairs: list[dict[str, Any]] = []
    for d in dirs[::step][:n_pairs]:
        proxy = read_mp4(d / "proxy.mp4")
        rgb = read_mp4(d / "rgb.mp4")
        n = min(len(proxy), len(rgb))
        if n < frames:
            continue
        ctx_idx = min(frames - 1 + context_offset, n - 1)
        pairs.append(
            {
                "name": d.name,
                "proxy": _resize_clip(proxy[:frames], size),
                "target": _resize_clip(rgb[:frames], size),
                "context": _resize_clip(rgb[ctx_idx : ctx_idx + 1], size),
            }
        )
    if not pairs:
        raise ValueError(f"no rollout under {root} has {frames} frames")
    return pairs


def synthetic_pairs(n_pairs: int, frames: int, size: int, seed: int = 0) -> list[dict[str, Any]]:
    """Stand-in pairs (tests / no rollouts): flat-colour moving blocks as the proxy, a shaded,
    textured version of the same frames as the target."""
    rng = np.random.default_rng(seed)
    out: list[dict[str, Any]] = []
    yy, xx = np.mgrid[0:size, 0:size]
    for _ in range(n_pairs):
        colour = rng.integers(60, 220, size=3)
        bg = rng.integers(20, 120, size=3)
        proxy = np.zeros((frames + 20, size, size, 3), np.uint8)
        target = np.zeros_like(proxy)
        for f in range(frames + 20):
            cx = size // 4 + (size // 2) * f / (frames + 20)
            box = (np.abs(xx - cx) < size // 6) & (np.abs(yy - size // 2) < size // 5)
            proxy[f] = np.where(box[..., None], colour, bg)
            shade = (0.6 + 0.4 * (xx / size))[..., None]
            tex = (10 * np.sin(xx / 3.0) * np.cos(yy / 5.0))[..., None]
            target[f] = np.clip(proxy[f] * shade + tex, 0, 255)
        out.append(
            {
                "name": f"synthetic{len(out)}",
                "proxy": proxy[:frames],
                "target": target[:frames],
                "context": target[frames + 9 : frames + 10],
            }
        )
    return out


# ------------------------------------------------------------------------------------------------


class _OOMError(RuntimeError):
    pass


def _is_oom(e: BaseException) -> bool:
    return isinstance(e, torch.cuda.OutOfMemoryError) or ("out of memory" in str(e).lower())


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def prepare_model(backend: RefinerBackend, rank: int, alpha: float, targets: list[str]) -> dict[str, Any]:
    """LoRA on the attention projections + the widened, zero-initialised patch embedding (2 z extra
    channels). Everything else frozen."""
    tr = backend.transformer
    n_lora = inject_lora(tr, targets, r=rank, alpha=alpha)
    expand_patch_embedding(tr, 2 * backend.z_dim)
    n_train = sum(p.numel() for p in trainable_parameters(tr))
    n_total = sum(p.numel() for p in tr.parameters())
    return {"lora_layers": n_lora, "n_trainable": int(n_train), "n_params": int(n_total)}


def _encode_pairs(backend: RefinerBackend, pairs: list[dict[str, Any]], device: torch.device) -> list[dict[str, Any]]:
    enc = []
    with torch.no_grad():
        for p in pairs:
            x0 = backend.encode(_to_video_tensor(p["target"]).to(device)).detach()
            proxy = backend.encode(_to_video_tensor(p["proxy"]).to(device)).detach()
            ctx = backend.encode(_to_video_tensor(p["context"]).to(device)).detach()
            enc.append({"name": p["name"], "x0": x0, "cond": build_condition(proxy, ctx)})
    return enc


def run_attempt(
    backend: RefinerBackend,
    pairs: list[dict[str, Any]],
    cfg: dict[str, Any],
    device: torch.device,
    out_dir: Path,
    budget: TimeBudget | None,
    tag: str,
) -> dict[str, Any]:
    """One configuration: encode the pairs, ``steps`` LoRA steps (timed, peak memory), a timed
    ``infer_steps``-step sampling of pair 0, its grid. Raises ``_OOMError`` on CUDA OOM."""
    tr = backend.transformer
    cuda = device.type == "cuda"
    frames, size = int(pairs[0]["target"].shape[0]), int(pairs[0]["target"].shape[1])
    res: dict[str, Any] = {"tag": tag, "frames": frames, "size": size, "n_pairs": len(pairs)}
    gen = torch.Generator().manual_seed(int(cfg.get("seed", 0)))
    try:
        t0 = time.time()
        enc = _encode_pairs(backend, pairs, device)
        _sync(device)
        res["encode_s"] = time.time() - t0
        res["latent_shape"] = list(enc[0]["x0"].shape[1:])
        backend.codec_to("cpu")  # the VAE is not part of a training step
        if cuda:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        params = list(trainable_parameters(tr))
        opt = torch.optim.AdamW(params, lr=float(cfg.get("lr", 1e-4)), weight_decay=0.0)
        scaler = torch.amp.GradScaler("cuda", enabled=cuda)
        prompt = backend.prompt_embeds.to(device)
        steps = int(cfg.get("steps", 40))
        losses: list[float] = []
        times: list[float] = []
        tr.train()
        for step in range(steps):
            p = enc[step % len(enc)]
            x0 = p["x0"]
            sigma = sample_sigmas(1, backend.shift, gen).to(device)
            noise = torch.randn(x0.shape, generator=gen).to(device, x0.dtype)
            x_t = add_noise(x0, noise, sigma)
            target = velocity_target(x0, noise)
            _sync(device)
            t1 = time.time()
            with torch.autocast("cuda", dtype=torch.float16, enabled=cuda):
                pred = tr(
                    hidden_states=with_condition(x_t, p["cond"]),
                    timestep=(sigma * 1000.0).to(device),
                    encoder_hidden_states=prompt,
                    return_dict=False,
                )[0]
            loss = torch.nn.functional.mse_loss(pred.float(), target.float())
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            _sync(device)
            times.append(time.time() - t1)
            losses.append(float(loss.item()))
            if step % 5 == 0 or step == steps - 1:
                log.info("%s step %d/%d loss %.4f (%.2f s)", tag, step + 1, steps, losses[-1], times[-1])
            if budget is not None and budget.should_stop() and step + 1 >= int(cfg.get("min_steps", 20)):
                log.warning("budget: stopping after %d steps", step + 1)
                break
        res["steps"] = len(losses)
        res["s_per_step"] = float(np.mean(times[1:])) if len(times) > 1 else float(times[0])
        res["s_per_step_first"] = float(times[0])
        res["loss"] = losses
        k = max(1, min(5, len(losses) // 4))
        res["loss_start"], res["loss_end"] = float(np.mean(losses[:k])), float(np.mean(losses[-k:]))
        if cuda:
            res["peak_gb"] = torch.cuda.max_memory_allocated(device) / 1e9
            res["peak_reserved_gb"] = torch.cuda.max_memory_reserved(device) / 1e9
        del opt
        # inference: pair 0, `infer_steps` Euler steps, no classifier-free guidance (fixed prompt)
        tr.eval()
        n_inf = int(cfg.get("infer_steps", 20))
        sig = inference_sigmas(n_inf, backend.shift).tolist()
        p0 = enc[0]
        x = torch.randn(p0["x0"].shape, generator=gen).to(device, p0["x0"].dtype)
        _sync(device)
        t2 = time.time()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=cuda):
            for i in range(n_inf):
                t = torch.full((1,), sig[i] * 1000.0, device=device)
                v = tr(
                    hidden_states=with_condition(x, p0["cond"]),
                    timestep=t,
                    encoder_hidden_states=prompt,
                    return_dict=False,
                )[0]
                x = euler_step(x, v, sig[i], sig[i + 1])
        _sync(device)
        res["infer_s"] = time.time() - t2
        res["infer_steps"] = n_inf
        if cuda:
            res["peak_infer_gb"] = torch.cuda.max_memory_allocated(device) / 1e9
        backend.codec_to(device)
        t3 = time.time()
        with torch.no_grad():
            refined = _to_u8(backend.decode(x))
        _sync(device)
        res["decode_s"] = time.time() - t3
        grid_path = out_dir / f"sample_grid{'' if tag == 'primary' else '_' + tag}.png"
        res["grid"] = str(_write_grid(grid_path, pairs[0], refined, cfg.get("grid_frames")))
        res["refined_vs_target_mae"] = float(
            np.abs(refined.astype(np.float32) - pairs[0]["target"].astype(np.float32)).mean()
        )
        res["proxy_vs_target_mae"] = float(
            np.abs(pairs[0]["proxy"].astype(np.float32) - pairs[0]["target"].astype(np.float32)).mean()
        )
        if cuda:
            res["peak_total_gb"] = torch.cuda.max_memory_allocated(device) / 1e9
        res["status"] = "ok"
        return res
    except Exception as e:
        if _is_oom(e):
            res["status"] = f"oom: {str(e)[:300]}"
            if cuda:
                res["peak_gb_at_oom"] = torch.cuda.max_memory_allocated(device) / 1e9
            raise _OOMError(res["status"]) from e
        raise


def _write_grid(path: Path, pair: dict[str, Any], refined: np.ndarray, frame_idx: list[int] | None) -> Path:
    """Rows = frames, columns = proxy | refined | target."""
    n = refined.shape[0]
    idx = [i for i in (frame_idx or [0, n // 3, 2 * n // 3, n - 1]) if 0 <= i < n]
    rows = [np.concatenate([pair["proxy"][i], refined[i], pair["target"][i]], axis=1) for i in idx]
    write_image(path, np.concatenate(rows, axis=0))
    return path


def run_probe(
    out_dir: Path, cfg: dict[str, Any], budget: TimeBudget | None = None, rollouts_dir: Path | None = None
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    result: dict[str, Any] = {
        "model": cfg.get("model", DEFAULT_MODEL),
        "backend": cfg.get("backend", "auto"),
        "frames": int(cfg.get("frames", 17)),
        "size": int(cfg.get("size", 256)),
        "rank": int(cfg.get("rank", 16)),
        "max_gb": float(cfg.get("max_gb", 14.0)),
        "max_s_per_step": float(cfg.get("max_s_per_step", 8.0)),
        "go": False,
        "attempts": [],
    }
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backend_kind = str(cfg.get("backend", "auto"))
    if backend_kind == "auto" and device.type != "cuda":
        result["status"] = "skipped: no CUDA"
        save_json(out_dir / "probe.json", result)
        return {"complete": True, **result}
    t0 = time.time()
    try:
        from world2.common.paths import kaggle_mounts, models_dir

        root = models_dir()
        snaps = (
            sorted(str(p.relative_to(root)) for p in (root / "hf").glob("*/*"))
            if root and (root / "hf").is_dir()
            else []
        )
        log.info("models dir %s: %s; kaggle mounts: %s", root, snaps, [str(m) for m in kaggle_mounts()][:12])
        result["models_dir"], result["snapshots"] = str(root), snaps
        backend = get_backend(backend_kind, cfg, device)
        if backend is None:
            result["status"] = "skipped: diffusers not available"
            save_json(out_dir / "probe.json", result)
            return {"complete": True, **result}
        result["backend"] = backend.name
        result["shift"] = backend.shift
        result["load_s"] = time.time() - t0
        if device.type == "cuda":
            result["weights_gb"] = torch.cuda.memory_allocated(device) / 1e9
            result["gpu"] = torch.cuda.get_device_name(device)
        result.update(
            prepare_model(
                backend,
                result["rank"],
                float(cfg.get("alpha", 16)),
                list(cfg.get("lora_targets", ["to_q", "to_k", "to_v", "to_out.0"])),
            )
        )
        configs = [{"tag": "primary", "frames": result["frames"], "size": result["size"]}]
        fb = cfg.get("fallback", {"frames": 9, "size": 256})
        if fb:
            configs.append({"tag": "fallback", **{k: int(v) for k, v in fb.items()}})
        n_pairs = int(cfg.get("n_pairs", 8))
        final: dict[str, Any] | None = None
        for attempt in configs:
            frames, size = int(attempt["frames"]), int(attempt["size"])
            if rollouts_dir is not None:
                pairs = load_pairs(rollouts_dir, n_pairs, frames, size, int(cfg.get("context_offset", 10)))
            else:
                pairs = synthetic_pairs(n_pairs, frames, size, int(cfg.get("seed", 0)))
            result["pairs"] = [p["name"] for p in pairs]
            try:
                res = run_attempt(backend, pairs, cfg, device, out_dir, budget, attempt["tag"])
                result["attempts"].append(res)
                final = res
                break
            except _OOMError as e:
                log.warning("%s configuration OOM: %s", attempt["tag"], e)
                result["attempts"].append(
                    {"tag": attempt["tag"], "frames": frames, "size": size, "status": str(e), **_oom_info(device)}
                )
                backend.transformer.zero_grad(set_to_none=True)
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
        if final is not None:
            for k in ("peak_gb", "s_per_step", "loss_start", "loss_end", "infer_s", "steps", "peak_total_gb"):
                if k in final:
                    result[k] = final[k]
            result["status"] = "ok" if final["tag"] == "primary" else "ok(fallback)"
            gate_cfg = final["tag"] == "primary"  # the gate is defined at the primary configuration
            result["go"] = bool(
                gate_cfg
                and final.get("peak_gb", float("inf")) < result["max_gb"]
                and final["s_per_step"] < result["max_s_per_step"]
            )
            result["gate"] = (
                f"{'go' if result['go'] else 'no-go'}: peak {final.get('peak_gb', float('nan')):.2f} GB "
                f"(< {result['max_gb']}), {final['s_per_step']:.2f} s/step (< {result['max_s_per_step']}) "
                f"at {final['frames']}×{final['size']}×{final['size']}"
                + ("" if gate_cfg else " — measured on the fallback configuration only")
            )
        else:
            result["status"] = "failed: every configuration ran out of memory"
    except Exception as e:
        log.exception("refiner probe failed")
        result["status"] = f"failed: {e!r}"[:800]
    result["seconds"] = time.time() - t0
    save_json(out_dir / "probe.json", result)
    return {"complete": True, **result}


def _oom_info(device: torch.device) -> dict[str, Any]:
    if device.type != "cuda":
        return {}
    return {
        "peak_gb_at_oom": torch.cuda.max_memory_allocated(device) / 1e9,
        "reserved_gb_at_oom": torch.cuda.max_memory_reserved(device) / 1e9,
    }
