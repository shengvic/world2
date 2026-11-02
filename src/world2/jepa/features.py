"""Encode rendered rollouts into latent clips: latents/<rollout>.npz {z (T', N, D) fp16, action (T', A)}."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from world2.common.io import load_npz, read_mp4, save_json, save_npz
from world2.jepa.encoder import VideoEncoder


def frames_to_tensor(frames_u8: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(frames_u8).permute(0, 3, 1, 2).float() / 255.0  # (T, 3, H, W)


def encode_rollout(
    encoder: VideoEncoder, rollout_dir: Path, clip_len: int = 16, device: str = "cpu"
) -> dict[str, np.ndarray]:
    frames = read_mp4(rollout_dir / "rgb.mp4") if (rollout_dir / "rgb.mp4").exists() else read_mp4(rollout_dir / "rgb")
    actions = load_npz(rollout_dir / "rollout.npz")["action"]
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
    return {"z": z, "action": a}


def encode_rollouts(
    encoder: VideoEncoder,
    rollout_dirs: list[Path],
    out_dir: Path,
    clip_len: int = 16,
    device: str = "cpu",
    skip_existing: bool = True,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    done = 0
    sums = None
    sq = None
    count = 0
    for rd in rollout_dirs:
        target = out_dir / f"{rd.name}.npz"
        if skip_existing and target.exists():
            d = load_npz(target)
        else:
            d = encode_rollout(encoder, rd, clip_len, device)
            save_npz(target, **d)
            done += 1
        z = d["z"].astype(np.float32).reshape(-1, d["z"].shape[-1])
        sums = z.sum(0) if sums is None else sums + z.sum(0)
        sq = (z**2).sum(0) if sq is None else sq + (z**2).sum(0)
        count += z.shape[0]
    assert sums is not None and sq is not None and count > 0
    mean = sums / count
    std = np.sqrt(np.maximum(sq / count - mean**2, 1e-8))
    norm = {
        "mean": mean.tolist(),
        "std": std.tolist(),
        "n_rollouts": len(rollout_dirs),
        "latent_dim": int(mean.shape[0]),
    }
    save_json(out_dir / "norm.json", norm)
    return {"encoded": done, "n_rollouts": len(rollout_dirs), "latent_dim": int(mean.shape[0])}
