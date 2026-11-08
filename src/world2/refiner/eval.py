"""Refiner quality eval on held-out rollouts (docs/03 M5 quality gate).

Loads the trained adapter (``lora.pt`` of the ``refiner_train`` stage), samples refined clips for
``n_clips`` validation pairs (the same rollout split and context-view rule as training, read from
the adapter file) and compares, per clip and on average, refined → target against proxy → target
with LPIPS (AlexNet, the ``lpips`` package; a pixel-MSE stand-in on machines without it, flagged in
``metric``), PSNR and SSIM. Also reports the VAE round trip of the target (encode → decode), the
best any latent refiner can do. The headline sampler is ``sampler`` (``unipc``) at ``cfg_scale``;
every entry of ``ablations`` (a name plus overrides of ``sampler`` / ``cfg_scale`` / ``infer_steps``)
samples the same clips again and adds ``<metric>_refined_<name>`` columns. Gate:
``lpips_refined < lpips_proxy``. Writes ``metrics.json``, ``clips.json``, a 3-row grid
(proxy | refined | target × ``grid_frames``) and mp4s for every ``grid_every``-th clip.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from world2.common.budget import TimeBudget
from world2.common.io import load_torch, save_json, write_image, write_mp4
from world2.common.log import get_logger
from world2.refiner.backends import get_backend
from world2.refiner.conditioning import build_condition
from world2.refiner.data import extract_pairs, list_rollouts, split_rollouts, synthetic_pairs, to_u8, to_video_tensor
from world2.refiner.model import load_adapter, prepare_model, resolve_sampler, sample_latents
from world2.refiner.train import find_checkpoint

log = get_logger(__name__)


class PerceptualMetric:
    """LPIPS (AlexNet) when the ``lpips`` package imports, else mean squared error in [−1, 1]
    pixel space (``name = "mse"``) so the stage still runs on CPU tests. The AlexNet weights come
    from ``$TORCH_HOME/hub/checkpoints`` (cached in ``world2-models`` by ``fetch_models``)."""

    def __init__(self, device: torch.device | str) -> None:
        self.device = torch.device(device)
        self.fn: Any = None
        try:
            import lpips  # type: ignore[import-not-found]

            self.fn = lpips.LPIPS(net="alex", verbose=False).to(self.device).eval()
            self.name = "lpips_alex"
        except Exception as e:  # pragma: no cover - depends on the environment
            log.warning("lpips unavailable (%r): using pixel MSE as the perceptual stand-in", e)
            self.name = "mse"

    @torch.no_grad()
    def __call__(self, a_u8: np.ndarray, b_u8: np.ndarray) -> float:
        """Mean over frames; inputs uint8 (F, H, W, 3)."""
        a = to_video_tensor(a_u8)[0].permute(1, 0, 2, 3).to(self.device)  # (F, 3, H, W) in [−1, 1]
        b = to_video_tensor(b_u8)[0].permute(1, 0, 2, 3).to(self.device)
        if self.fn is None:
            return float(((a - b) ** 2).mean())
        vals = [float(self.fn(a[i : i + 8], b[i : i + 8]).mean()) for i in range(0, a.shape[0], 8)]
        return float(np.mean(vals))


def psnr_u8(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float32) / 255.0 - b.astype(np.float32) / 255.0) ** 2))
    return float(10 * np.log10(1.0 / max(mse, 1e-10)))


def ssim_u8(a: np.ndarray, b: np.ndarray) -> float:
    from world2.recon.losses import ssim

    vals = [
        float(ssim(torch.from_numpy(a[i]).float() / 255.0, torch.from_numpy(b[i]).float() / 255.0))
        for i in range(a.shape[0])
    ]
    return float(np.mean(vals))


def write_grid(path: Path, rows: list[np.ndarray], frame_idx: list[int]) -> Path:
    """One row per video (uint8 (F, H, W, 3) each: proxy | refined | target), one column per frame
    of ``frame_idx``."""
    n = rows[0].shape[0]
    idx = [i for i in frame_idx if 0 <= i < n] or [0, n - 1]
    strips = [np.concatenate([r[i] for i in idx], axis=1) for r in rows]
    write_image(path, np.concatenate(strips, axis=0))
    return path


def _ablations(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    out = []
    for a in cfg.get("ablations") or []:
        if isinstance(a, dict) and a.get("name"):
            out.append(dict(a))
    return out


def evaluate_refiner(
    out_dir: Path,
    cfg: dict[str, Any],
    budget: TimeBudget | None = None,
    rollouts_dir: Path | None = None,
    train_dir: Path | None = None,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cuda = device.type == "cuda"
    backend_kind = str(cfg.get("backend", "auto"))
    if backend_kind == "auto" and not cuda:
        return {"complete": True, "status": "skipped: no CUDA"}
    t0 = time.time()
    backend = get_backend(backend_kind, cfg, device)
    if backend is None:
        return {"complete": True, "status": "skipped: diffusers not available"}
    res: dict[str, Any] = {"backend": backend.name, "load_s": time.time() - t0}
    ck = find_checkpoint(train_dir) if train_dir is not None else None
    if ck is None:
        res["status"] = f"failed: no lora.pt / ckpt_latest.pt under {train_dir}"
        save_json(out_dir / "metrics.json", res)
        return {"complete": True, **res}
    state = load_torch(ck)
    rank, alpha = int(state.get("rank", cfg.get("rank", 16))), float(state.get("alpha", cfg.get("alpha", 16)))
    res.update(prepare_model(backend, rank, alpha, state.get("lora_targets") or cfg.get("lora_targets")))
    res["adapter_tensors"] = load_adapter(backend.transformer, state["adapter"])
    res["checkpoint"], res["train_step"] = str(ck), int(state.get("step", -1))
    frames = int(state.get("frames") or cfg.get("frames", 17))
    width, height = state.get("width", cfg.get("width")), state.get("height", cfg.get("height"))
    # the context-view rule the adapter was trained with (adapters before 2026-11-08 carry none and
    # were trained with a frame outside the clip)
    context_view = str(state.get("context_view") or cfg.get("context_view", "outside_clip"))
    res["context_view"], res["cond_dropout_trained"] = context_view, state.get("cond_dropout")
    n_clips = int(cfg.get("n_clips", 30))
    if rollouts_dir is None:
        pairs = synthetic_pairs(n_clips + 2, frames, int(width or 32), int(cfg.get("seed", 0)))[-n_clips:]
    else:
        _, val_dirs = split_rollouts(
            list_rollouts(rollouts_dir), int(cfg.get("val_split_every", 10)), None, cfg.get("max_val_rollouts", 30)
        )
        pairs = []
        for d in val_dirs:
            pairs.extend(extract_pairs(d, frames, width, height, 1, context_view))
            if len(pairs) >= n_clips:
                break
        pairs = pairs[:n_clips]
    metric = PerceptualMetric(device)
    res["metric"] = metric.name
    tr = backend.transformer
    tr.eval()
    steps = int(cfg.get("infer_steps", 20))
    sampler = resolve_sampler(str(cfg.get("sampler", "unipc")))
    cfg_scale = float(cfg.get("cfg_scale", 1.0))
    if cfg_scale != 1.0 and not state.get("cond_dropout"):
        log.warning(
            "cfg_scale %.1f on an adapter trained without conditioning dropout: ill-defined guidance", cfg_scale
        )
    variants: list[dict[str, Any]] = [{"name": "", "sampler": sampler, "cfg_scale": cfg_scale, "infer_steps": steps}]
    for a in _ablations(cfg):
        variants.append(
            {
                "name": str(a["name"]),
                "sampler": resolve_sampler(str(a.get("sampler", sampler))),
                "cfg_scale": float(str(a.get("cfg_scale", cfg_scale))),
                "infer_steps": int(str(a.get("infer_steps", steps))),
            }
        )
    res["sampler"], res["cfg_scale"], res["variants"] = sampler, cfg_scale, variants
    rows: list[dict[str, Any]] = []
    grid_frames = list(cfg.get("grid_frames", [0, frames // 3, 2 * frames // 3, frames - 1]))
    grid_every = int(cfg.get("grid_every", 5))
    fps = int(cfg.get("fps", 12))
    for i, p in enumerate(pairs):
        if budget is not None and budget.should_stop() and rows:
            log.warning("budget: stopping after %d clips", len(rows))
            res["partial"] = True
            break
        t1 = time.time()
        target, proxy = p["target"], p["proxy"]
        row: dict[str, Any] = {"name": p["name"], "rollout": p.get("rollout", p["name"]), "start": p.get("start", 0)}
        with torch.no_grad():
            x0 = backend.encode(to_video_tensor(target).to(device))
            proxy_lat = backend.encode(to_video_tensor(proxy).to(device))
            ctx_lat = backend.encode(to_video_tensor(p["context"]).to(device))
            cond = build_condition(proxy_lat, ctx_lat)
            row["encode_s"] = time.time() - t1
            roundtrip = to_u8(backend.decode(x0))
            refined_main: np.ndarray | None = None
            for v in variants:
                suffix = f"_{v['name']}" if v["name"] else ""
                gen = torch.Generator().manual_seed(int(cfg.get("seed", 0)) + i)
                t2 = time.time()
                lat = sample_latents(
                    tr,
                    cond,
                    backend.prompt_embeds.to(device),
                    backend.shift,
                    int(v["infer_steps"]),
                    gen,
                    dtype=x0.dtype,
                    autocast=cuda,
                    sampler=str(v["sampler"]),
                    cfg_scale=float(v["cfg_scale"]),
                )
                if cuda:
                    torch.cuda.synchronize(device)
                row[f"sample_s{suffix}"] = time.time() - t2
                t3 = time.time()
                refined = to_u8(backend.decode(lat))
                row[f"decode_s{suffix}"] = time.time() - t3
                row[f"lpips_refined{suffix}"] = metric(refined, target)
                row[f"psnr_refined{suffix}"] = psnr_u8(refined, target)
                row[f"ssim_refined{suffix}"] = ssim_u8(refined, target)
                if not v["name"]:
                    refined_main = refined
                elif i % grid_every == 0:
                    write_mp4(out_dir / f"refined_{p['name']}{suffix}.mp4", refined, fps=fps)
        assert refined_main is not None
        row.update(
            {
                "lpips_proxy": metric(proxy, target),
                "lpips_vae_roundtrip": metric(roundtrip, target),
                "psnr_proxy": psnr_u8(proxy, target),
                "psnr_vae_roundtrip": psnr_u8(roundtrip, target),
                "ssim_proxy": ssim_u8(proxy, target),
                "seconds": time.time() - t1,
            }
        )
        rows.append(row)
        log.info(
            "clip %d %s: %s refined %.4f proxy %.4f roundtrip %.4f | psnr %.2f / %.2f | %.1f s sampling",
            i,
            p["name"],
            metric.name,
            row["lpips_refined"],
            row["lpips_proxy"],
            row["lpips_vae_roundtrip"],
            row["psnr_refined"],
            row["psnr_proxy"],
            row["sample_s"],
        )
        if i % grid_every == 0:
            write_grid(out_dir / f"grid_{p['name']}.png", [proxy, refined_main, target], grid_frames)
            write_mp4(out_dir / f"refined_{p['name']}.mp4", refined_main, fps=fps)
            side_by_side = np.concatenate([proxy, refined_main, target], axis=2)
            write_mp4(out_dir / f"compare_{p['name']}.mp4", side_by_side, fps=fps)
    keys = [k for k in rows[0] if isinstance(rows[0][k], (int, float)) and k not in ("start",)] if rows else []
    mean = {k: float(np.mean([r[k] for r in rows])) for k in keys}
    res.update(
        {
            "n_clips": len(rows),
            "infer_steps": steps,
            "frames": frames,
            "width": width,
            "height": height,
            "clips": rows,
            **mean,
            "infer_s_per_clip": mean.get("sample_s", float("nan")) + mean.get("decode_s", 0.0),
            "wins": int(sum(r["lpips_refined"] < r["lpips_proxy"] for r in rows)),
            "gate_pass": bool(rows) and mean["lpips_refined"] < mean["lpips_proxy"],
            "seconds": time.time() - t0,
            "status": "ok" if rows else "failed: no clips",
        }
    )
    for v in variants[1:]:
        res[f"wins_{v['name']}"] = int(sum(r[f"lpips_refined_{v['name']}"] < r["lpips_proxy"] for r in rows))
    nan = float("nan")
    res["gate"] = (
        f"{'pass' if res['gate_pass'] else 'fail'}: {metric.name}(refined, target) "
        f"{mean.get('lpips_refined', nan):.4f} "
        f"vs {metric.name}(proxy, target) {mean.get('lpips_proxy', nan):.4f} over {len(rows)} held-out clips "
        f"({res['wins']} wins; VAE round trip {mean.get('lpips_vae_roundtrip', nan):.4f}; "
        f"{sampler}, cfg {cfg_scale:g}, {steps} steps)"
    )
    if cuda:
        res["peak_gb"] = torch.cuda.max_memory_allocated(device) / 1e9
    save_json(out_dir / "clips.json", rows)  # the stage runner rewrites metrics.json without the rows
    save_json(out_dir / "metrics.json", res)
    return {"complete": True, **res}
