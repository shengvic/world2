"""Encode rendered rollouts into latent clips: latents/<rollout>.npz {z (T', N, D) fp16, action (T', A),
pose (T', 3) world-frame robot (x, y, yaw) at the first frame of each tubelet, blocked (T',) fraction of
the tubelet's frames whose move the executor refused}."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from world2.common.budget import TimeBudget
from world2.common.io import load_json, load_npz, read_mp4, save_json, save_npz
from world2.common.log import get_logger
from world2.jepa.encoder import VideoEncoder

log = get_logger("world2.jepa")


def frames_to_tensor(frames_u8: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(frames_u8).permute(0, 3, 1, 2).float() / 255.0  # (T, 3, H, W)


def encode_rollout(
    encoder: VideoEncoder, rollout_dir: Path, clip_len: int = 16, device: str = "cpu"
) -> dict[str, np.ndarray]:
    frames = read_mp4(rollout_dir / "rgb.mp4") if (rollout_dir / "rgb.mp4").exists() else read_mp4(rollout_dir / "rgb")
    rollout = load_npz(rollout_dir / "rollout.npz")
    actions = rollout["action"]
    t = min(frames.shape[0], actions.shape[0])
    t = (t // encoder.tubelet) * encoder.tubelet
    frames, actions = frames[:t], actions[:t]
    zs = []
    for s in range(0, t, clip_len):
        clip = frames_to_tensor(frames[s : s + clip_len])[None].to(device)
        if clip.shape[1] < encoder.tubelet:
            break
        zs.append(encoder.encode(clip)[0].cpu())
    z = torch.cat(zs, 0).numpy().astype(np.float16)
    a = actions.reshape(-1, encoder.tubelet, actions.shape[1]).mean(1).astype(np.float32)[: z.shape[0]]
    out: dict[str, np.ndarray] = {"z": z, "action": a}
    if "robot_base" in rollout:  # world-frame robot pose (x, y, yaw) per latent step: pose-head labels
        from world2.jepa.data import poses_from_robot_base

        out["pose"] = poses_from_robot_base(rollout["robot_base"], z.shape[0], encoder.tubelet)
    if "blocked" in rollout:  # blocked-step labels (ADR-013): share of the step's frames that were refused
        from world2.jepa.data import blocked_from_frames

        out["blocked"] = blocked_from_frames(rollout["blocked"], z.shape[0], encoder.tubelet)
    return out


def write_norm(out_dir: Path, rollout_names: list[str]) -> dict[str, Any]:
    """Per-dimension mean/std over every encoded rollout in ``rollout_names`` (skips missing ones)."""
    sums = None
    sq = None
    count = 0
    n_found = 0
    for name in rollout_names:
        target = out_dir / f"{name}.npz"
        if not target.exists():
            continue
        n_found += 1
        d = load_npz(target)
        z = d["z"].astype(np.float32).reshape(-1, d["z"].shape[-1])
        sums = z.sum(0) if sums is None else sums + z.sum(0)
        sq = (z**2).sum(0) if sq is None else sq + (z**2).sum(0)
        count += z.shape[0]
    assert sums is not None and sq is not None and count > 0, "no encoded rollouts"
    mean = sums / count
    std = np.sqrt(np.maximum(sq / count - mean**2, 1e-8))
    norm = {
        "mean": mean.tolist(),
        "std": std.tolist(),
        "n_rollouts": n_found,
        "latent_dim": int(mean.shape[0]),
        "finite": bool(np.isfinite(mean).all() and np.isfinite(std).all()),
    }
    save_json(out_dir / "norm.json", norm)
    return norm


def encode_rollouts(
    encoder: VideoEncoder,
    rollout_dirs: list[Path],
    out_dir: Path,
    clip_len: int = 16,
    device: str = "cpu",
    skip_existing: bool = True,
    budget: TimeBudget | None = None,
    write_norm_json: bool = True,
) -> dict[str, Any]:
    """Encode every rollout in ``rollout_dirs`` (skipping those whose ``.npz`` exists) and write
    ``norm.json`` over all of them. Stops early (``complete: false``) when ``budget`` says so."""
    budget = budget or TimeBudget.unlimited()
    out_dir.mkdir(parents=True, exist_ok=True)
    done = 0
    n_nonfinite = 0
    t0 = time.time()
    enc_s = 0.0
    n_steps = 0
    stopped = False
    for rd in rollout_dirs:
        target = out_dir / f"{rd.name}.npz"
        if skip_existing and target.exists():
            continue
        if budget.should_stop():
            log.warning("budget exhausted after %d rollouts", done)
            stopped = True
            break
        t1 = time.time()
        d = encode_rollout(encoder, rd, clip_len, device)
        enc_s += time.time() - t1
        n_steps += int(d["z"].shape[0])
        if not np.isfinite(d["z"].astype(np.float32)).all():
            n_nonfinite += 1
            log.warning("non-finite latents in %s", rd.name)
        save_npz(target, **d)
        done += 1
        if done == 1 or done % 25 == 0:
            log.info(
                "encoded %d/%d rollouts (%.0fs, %.2f s/rollout, latent steps %d)",
                done,
                len(rollout_dirs),
                time.time() - t0,
                enc_s / done,
                n_steps,
            )
    n_present = sum((out_dir / f"{rd.name}.npz").exists() for rd in rollout_dirs)
    info: dict[str, Any] = {
        "encoded": done,
        "n_rollouts": n_present,
        "requested": len(rollout_dirs),
        "n_nonfinite": n_nonfinite,
        "s_per_rollout": enc_s / max(done, 1),
        "complete": not stopped and n_present >= len(rollout_dirs),
    }
    if write_norm_json and n_present:
        norm = write_norm(out_dir, [rd.name for rd in rollout_dirs])
        info["latent_dim"] = norm["latent_dim"]
        info["finite"] = norm["finite"]
    elif n_present:
        info["latent_dim"] = int(load_npz(out_dir / f"{rollout_dirs[0].name}.npz")["z"].shape[-1])
    if (out_dir / "norm.json").exists() and "latent_dim" not in info:
        info["latent_dim"] = int(load_json(out_dir / "norm.json")["latent_dim"])
    return info
