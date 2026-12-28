"""(proxy clip, target clip, context view) pairs from rendered rollouts, and their latent cache.

A pair is ``frames`` consecutive frames of ``proxy.mp4`` (the flat-colour proxy render) and
``rgb.mp4`` (the splat render, the target) of one rollout, plus one *context view*: a real rgb frame
of the same rollout — the appearance reference the refiner conditions on (ADR-011). ``context_view``
selects it: ``first_frame`` (the clip's own first rgb frame: the refiner continues a known view along
the proxy, as an image-to-video model does; the v2 recipe) or ``outside_clip`` (the last frame of the
rollout for a clip at the start, the first frame otherwise; the v1 recipe). Clips are used at the
rollouts' native size unless ``width``/``height`` are given (Wan: multiples of 16; frames ``4k + 1``).

The latent cache (``LatentCache``) VAE-encodes every pair once into ``<dir>/<name>.npz`` (fp16
``x0`` and ``cond``), so training never touches the VAE or the mp4s again and a re-run resumes
where the encode stopped. ``meta.json`` next to the files is the cache *signature* (frames, size,
context mode, rollouts source): a resumed run only seeds its cache from an earlier run with the
same signature, so latents of another recipe or another rollouts version are never mixed in.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from world2.common.budget import TimeBudget
from world2.common.io import load_npz, read_mp4, save_npz
from world2.common.log import get_logger
from world2.refiner.backends import RefinerBackend
from world2.refiner.conditioning import build_condition
from world2.sim.generation import finished_rollouts

log = get_logger(__name__)


def resize_clip(frames_u8: np.ndarray, width: int | None, height: int | None) -> np.ndarray:
    """uint8 (F, H, W, 3) → (F, height, width, 3); ``None`` keeps a dimension."""
    import cv2

    h = int(height or frames_u8.shape[1])
    w = int(width or frames_u8.shape[2])
    if frames_u8.shape[1] == h and frames_u8.shape[2] == w:
        return frames_u8
    return np.stack([cv2.resize(f, (w, h), interpolation=cv2.INTER_AREA) for f in frames_u8])


def to_video_tensor(frames_u8: np.ndarray) -> torch.Tensor:
    """uint8 (F, H, W, 3) → float (1, 3, F, H, W) in [−1, 1]."""
    t = torch.from_numpy(np.ascontiguousarray(frames_u8)).float().div_(127.5).sub_(1.0)
    return t.permute(3, 0, 1, 2).unsqueeze(0)


def to_u8(video: torch.Tensor) -> np.ndarray:
    """(1, 3, F, H, W) in [−1, 1] → uint8 (F, H, W, 3)."""
    v = ((video[0].detach().float().clamp(-1, 1) + 1.0) * 127.5).round().permute(1, 2, 3, 0).cpu().numpy()
    return v.astype(np.uint8)


def list_rollouts(rollouts_dir: Path) -> list[Path]:
    root = rollouts_dir / "rollouts" if (rollouts_dir / "rollouts").is_dir() else rollouts_dir
    dirs = [d for d in finished_rollouts(root) if (d / "proxy.mp4").exists() and (d / "rgb.mp4").exists()]
    if not dirs:
        raise FileNotFoundError(f"no finished rollouts with proxy.mp4 + rgb.mp4 under {root}")
    return dirs


def split_rollouts(
    dirs: list[Path], val_every: int = 10, max_train: int | None = None, max_val: int | None = None
) -> tuple[list[Path], list[Path]]:
    """Held-out split by rollout index: every ``val_every``-th rollout (starting at the last of the
    first group) is validation, the rest training — the same rule for the trainer and the eval."""
    val = [d for i, d in enumerate(dirs) if val_every > 0 and i % val_every == val_every - 1]
    train = [d for d in dirs if d not in set(val)]
    if max_train is not None:
        train = train[:max_train]
    if max_val is not None:
        val = val[:max_val]
    return train, val


def clip_starts(n_frames: int, frames: int, clips_per_rollout: int) -> list[int]:
    """Evenly spread clip starts (the first at 0); fewer when the rollout is short."""
    if n_frames < frames:
        return []
    if clips_per_rollout <= 1 or n_frames == frames:
        return [0]
    last = n_frames - frames
    k = min(clips_per_rollout, last + 1)
    return sorted({int(round(i * last / (k - 1))) for i in range(k)})


CONTEXT_MODES = ("first_frame", "outside_clip")


def context_index(start: int, frames: int, n_frames: int, context_view: str) -> int:
    """Frame index of the context view for a clip ``[start, start + frames)`` of ``n_frames``."""
    if context_view == "first_frame":
        return start
    if context_view == "outside_clip":
        return n_frames - 1 if start < frames else 0  # a real frame outside the clip
    raise ValueError(f"context_view must be one of {CONTEXT_MODES}, got {context_view!r}")


def extract_pairs(
    rollout_dir: Path,
    frames: int,
    width: int | None,
    height: int | None,
    clips_per_rollout: int = 1,
    context_view: str = "first_frame",
) -> list[dict[str, Any]]:
    proxy = read_mp4(rollout_dir / "proxy.mp4")
    rgb = read_mp4(rollout_dir / "rgb.mp4")
    n = min(len(proxy), len(rgb))
    out = []
    for k, s in enumerate(clip_starts(n, frames, clips_per_rollout)):
        ctx_idx = context_index(s, frames, n, context_view)
        out.append(
            {
                "name": f"{rollout_dir.name}_c{k}",
                "rollout": rollout_dir.name,
                "start": s,
                "context_frame": ctx_idx,
                "proxy": resize_clip(proxy[s : s + frames], width, height),
                "target": resize_clip(rgb[s : s + frames], width, height),
                "context": resize_clip(rgb[ctx_idx : ctx_idx + 1], width, height),
            }
        )
    return out


def load_pairs(
    rollouts_dir: Path, n_pairs: int, frames: int, size: int, context_offset: int = 10
) -> list[dict[str, Any]]:
    """Probe pairs: the first ``frames`` frames of ``n_pairs`` rollouts spread over the stage output,
    resized to ``size × size``, the context view ``context_offset`` frames after the clip."""
    dirs = list_rollouts(rollouts_dir)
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
                "proxy": resize_clip(proxy[:frames], size, size),
                "target": resize_clip(rgb[:frames], size, size),
                "context": resize_clip(rgb[ctx_idx : ctx_idx + 1], size, size),
            }
        )
    if not pairs:
        raise ValueError(f"no rollout under {rollouts_dir} has {frames} frames")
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


@torch.no_grad()
def encode_pair(backend: RefinerBackend, pair: dict[str, Any], device: torch.device | str) -> dict[str, Any]:
    """VAE-encode one pair: ``x0`` (target latents) and ``cond`` (proxy + context latents)."""
    x0 = backend.encode(to_video_tensor(pair["target"]).to(device)).detach()
    proxy = backend.encode(to_video_tensor(pair["proxy"]).to(device)).detach()
    ctx = backend.encode(to_video_tensor(pair["context"]).to(device)).detach()
    return {"name": pair["name"], "x0": x0, "cond": build_condition(proxy, ctx)}


def cache_signature(cfg: dict[str, Any], rollouts_dir: Path | None) -> dict[str, Any]:
    """What must match for cached latents to be interchangeable between runs. The rollouts are
    identified by their manifest (commit + started time) when there is one: every Kaggle mount of a
    rollouts kernel has the same folder name whatever its version."""
    source = "synthetic"
    if rollouts_dir is not None:
        source = rollouts_dir.name
        from world2.kaggle.artifacts import read_manifest

        m = read_manifest(rollouts_dir)
        if m:
            source = f"{rollouts_dir.name}@{str(m.get('commit', ''))[:12]}/{m.get('started', '')}"
    return {
        "frames": int(cfg.get("frames", 17)),
        "width": cfg.get("width"),
        "height": cfg.get("height"),
        "context_view": str(cfg.get("context_view", "first_frame")),
        "clips_per_rollout": int(cfg.get("clips_per_rollout", 1)),
        "val_split_every": int(cfg.get("val_split_every", 10)),
        "model": str(cfg.get("model", "")),
        "source": source,
    }


class LatentCache:
    """``<dir>/<pair name>.npz`` with fp16 ``x0`` (z, f, h, w) and ``cond`` (2 z, f, h, w), plus
    ``meta.json`` (the signature of the run that filled it)."""

    META = "meta.json"

    def __init__(self, root: Path, signature: dict[str, Any] | None = None) -> None:
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self.signature = signature
        if signature is not None:
            from world2.common.io import save_json

            own = self.read_meta(self.root)
            if own is not None and own != signature:
                raise ValueError(f"latent cache {self.root} was filled under another signature: {own} != {signature}")
            save_json(self.root / self.META, signature)

    @classmethod
    def read_meta(cls, root: Path) -> dict[str, Any] | None:
        from world2.common.io import load_json

        p = root / cls.META
        return dict(load_json(p)) if p.exists() else None

    def path(self, name: str) -> Path:
        return self.root / f"{name}.npz"

    def has(self, name: str) -> bool:
        return self.path(name).exists()

    def names(self) -> list[str]:
        return sorted(p.stem for p in self.root.glob("*.npz"))

    def put(self, enc: dict[str, Any]) -> None:
        save_npz(
            self.path(enc["name"]),
            x0=enc["x0"][0].to(torch.float16).cpu().numpy(),
            cond=enc["cond"][0].to(torch.float16).cpu().numpy(),
        )

    def get(
        self, name: str, device: torch.device | str = "cpu", dtype: torch.dtype = torch.float32
    ) -> dict[str, torch.Tensor]:
        """fp16 on a GPU under autocast, fp32 on the CPU stand-in (its convolutions are fp32)."""
        d = load_npz(self.path(name))
        return {k: torch.from_numpy(d[k]).unsqueeze(0).to(device, dtype) for k in ("x0", "cond")}

    def seed_from(self, roots: list[Path]) -> int:
        """Copy cached latents of an earlier run (resume) whose signature matches this cache's (an
        unsigned cache — before 2026-11-08 — or one of another recipe is skipped)."""
        import shutil

        n = 0
        for r in roots:
            if r.is_dir() and r != self.root:
                if self.signature is not None and self.read_meta(r) != self.signature:
                    log.warning("not seeding latents from %s: signature %s differs", r, self.read_meta(r))
                    continue
                for p in r.glob("*.npz"):
                    if not self.has(p.stem):
                        shutil.copy2(p, self.path(p.stem))
                        n += 1
        return n


def encode_rollouts(
    backend: RefinerBackend,
    dirs: list[Path],
    cache: LatentCache,
    frames: int,
    width: int | None,
    height: int | None,
    clips_per_rollout: int,
    device: torch.device | str,
    budget: TimeBudget | None = None,
    context_view: str = "first_frame",
) -> dict[str, Any]:
    """Encode every clip of ``dirs`` not yet in ``cache``. Returns the pair names (in order) and
    whether the budget cut it short."""
    import time

    names: list[str] = []
    n_new, t0, stopped = 0, time.time(), False
    for i, d in enumerate(dirs):
        expected = [f"{d.name}_c{k}" for k in range(len(clip_starts(_n_frames(d), frames, clips_per_rollout)))]
        if all(cache.has(n) for n in expected):
            names.extend(expected)
            continue
        if budget is not None and budget.should_stop():
            stopped = True
            break
        for pair in extract_pairs(d, frames, width, height, clips_per_rollout, context_view):
            if not cache.has(pair["name"]):
                cache.put(encode_pair(backend, pair, device))
                n_new += 1
            names.append(pair["name"])
        if n_new and n_new % 20 == 0:
            log.info(
                "encoded %d clips (%d/%d rollouts, %.1f s per clip)",
                n_new,
                i + 1,
                len(dirs),
                (time.time() - t0) / n_new,
            )
    return {"names": names, "n_new": n_new, "encode_s": time.time() - t0, "stopped": stopped}


def _n_frames(rollout_dir: Path) -> int:
    """Frame count without decoding the whole video (meta.json, else the mp4)."""
    from world2.common.io import load_json

    meta = rollout_dir / "meta.json"
    if meta.exists():
        m = load_json(meta)
        for k in ("n_frames", "frames", "T"):
            if isinstance(m.get(k), int):
                return int(m[k])
    return int(len(read_mp4(rollout_dir / "rgb.mp4")))
