"""Strict partitioning and checkpoint provenance checks, without a Torch dependency."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

SPLITS = ("rollout", "window")


def split_indices(
    index: Sequence[tuple[int, int]],
    n_clips: int,
    val_frac: float,
    seed: int,
    split: str = "rollout",
    val_pool: int | None = None,
) -> tuple[list[int], list[int]]:
    """Return train/validation window indices; never downgrade trajectory isolation.

    ``val_pool`` draws the held-out rollouts from the first ``val_pool`` clips only, exactly as a split of those
    clips alone would. Later clips are only trained on, so runs before and after adding clips share one held-out
    set."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    if not 0 < val_frac < 1:
        raise ValueError("val_frac must be strictly between 0 and 1")
    if len(index) < 2:
        raise ValueError("a training/validation split needs at least two windows")
    if val_pool is not None and split != "rollout":
        raise ValueError("val_pool applies only to the rollout split")
    if val_pool is not None and not 2 <= val_pool <= n_clips:
        raise ValueError(f"val_pool must be between 2 and the number of rollouts ({n_clips}), got {val_pool}")
    rng = np.random.default_rng(seed)
    if split == "window":
        perm = rng.permutation(len(index))
        n_val = min(len(index) - 1, max(1, int(len(index) * val_frac)))
        return perm[n_val:].tolist(), perm[:n_val].tolist()
    if n_clips < 2:
        raise ValueError("rollout validation needs at least two rollouts; window overlap is not a clean holdout")
    pool = n_clips if val_pool is None else val_pool
    perm = rng.permutation(pool)
    n_val = min(pool - 1, max(1, int(round(pool * val_frac))))
    val_clips = set(perm[:n_val].tolist())
    train = [i for i, (ci, _start) in enumerate(index) if ci not in val_clips]
    val = [i for i, (ci, _start) in enumerate(index) if ci in val_clips]
    if not train or not val:
        raise ValueError("both partitions must contain usable windows")
    return train, val


def validate_resume(checkpoint: dict[str, Any], provenance: dict[str, Any], norm: dict[str, Any] | None = None) -> None:
    """Changing a dataset/split cannot retroactively make a checkpoint clean."""
    previous = checkpoint.get("split_provenance")
    if not previous or previous != provenance:
        raise ValueError("checkpoint split/data provenance differs or is missing; train in a fresh output directory")
    if norm is not None and checkpoint.get("norm") != norm:
        raise ValueError("checkpoint normalization differs or is missing; train in a fresh output directory")


def data_signature(clips: Sequence[Sequence[np.ndarray]], names: Sequence[str]) -> str:
    """Fingerprint the actual feature/action/label arrays, not just their filenames."""
    import hashlib
    import json

    digest = hashlib.sha256()
    for name, clip in zip(names, clips, strict=True):
        digest.update(json.dumps(name).encode())
        for array in clip:
            contiguous = np.ascontiguousarray(array)
            digest.update(json.dumps([str(contiguous.dtype), contiguous.shape]).encode())
            digest.update(contiguous.tobytes())
    return digest.hexdigest()


def split_provenance(
    clips: Sequence[Sequence[np.ndarray]],
    names: Sequence[str],
    index: Sequence[tuple[int, int]],
    train: Sequence[int],
    val: Sequence[int],
    config: dict[str, Any],
) -> dict[str, Any]:
    train_names = sorted({names[index[i][0]] for i in train})
    val_names = sorted({names[index[i][0]] for i in val})
    return {
        **config,
        "version": 1,
        "data_sha256": data_signature(clips, names),
        "train_rollouts": train_names,
        "val_rollouts": val_names,
        "overlap_rollouts": sorted(set(train_names) & set(val_names)),
        "normalization": "training_frames",
    }


def fit_normalization(
    clips: Sequence[Sequence[np.ndarray]], index: Sequence[tuple[int, int]], train: Sequence[int], window: int
) -> dict[str, Any]:
    """Per-feature population mean/std over unique frames actually used for training."""
    used: dict[int, np.ndarray] = {}
    for i in train:
        ci, start = index[i]
        if ci not in used:
            used[ci] = np.zeros(len(clips[ci][0]), dtype=bool)
        used[ci][start : start + window] = True
    count = 0
    mean = np.zeros(clips[0][0].shape[-1], dtype=np.float64)
    m2 = np.zeros_like(mean)
    for ci, mask in used.items():
        values = clips[ci][0][mask].astype(np.float64).reshape(-1, len(mean))
        if not np.isfinite(values).all():
            raise ValueError("training latents must be finite")
        n = len(values)
        delta = values.mean(0) - mean
        m2 += values.var(0) * n + delta**2 * count * n / (count + n)
        mean += delta * n / (count + n)
        count += n
    if not count:
        raise ValueError("normalization requires training frames")
    std = np.maximum(np.sqrt(m2 / count), 1e-6)
    return {"mean": mean.tolist(), "std": std.tolist(), "scope": "training_frames"}
