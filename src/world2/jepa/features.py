"""Encode rendered rollouts into latent clips: latents/<rollout>.npz {z (T', N, D) fp16, action (T', A),
pose (T', 3) world-frame robot (x, y, yaw) at the first frame of each tubelet, blocked (T',) fraction of
the tubelet's frames whose move the executor refused}, each with its source record
latents/<rollout>.source.json (the rollout files, ``clip_len`` and the encoder it was made from)."""

from __future__ import annotations

import json
import tempfile
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch

from world2.common.budget import TimeBudget
from world2.common.io import load_json, load_npz, read_mp4, save_json, save_npz, sha256_file, sha256_json
from world2.common.log import get_logger
from world2.jepa.encoder import VideoEncoder
from world2.sim.generation import npz_sha256, snapshot

log = get_logger("world2.jepa")

SOURCE_SCHEMA = "world2.latent-source/1"


def source_path(out_dir: Path, name: str) -> Path:
    return out_dir / f"{name}.source.json"


def rollout_files(rollout_dir: Path) -> dict[str, str]:
    """Content hashes of the rollout files a latent is made from: the arrays of ``rollout.npz`` and the bytes of
    the rgb video (or of its PNG frames). Rollouts made again from the same generation key give the same hashes
    (measured on the CPU renderer; ``docs/01`` §6.5)."""
    out = {"rollout.npz": npz_sha256(rollout_dir / "rollout.npz")}
    if (rollout_dir / "rgb.mp4").exists():
        out["rgb.mp4"] = sha256_file(rollout_dir / "rgb.mp4")
    else:
        out["rgb"] = sha256_json({p.name: sha256_file(p) for p in sorted((rollout_dir / "rgb").glob("*.png"))})
    return out


def latent_source(rollout_dir: Path, clip_len: int, encoding: Mapping[str, Any]) -> dict[str, Any]:
    """The source record of the latent of ``rollout_dir``: its files, ``clip_len`` and ``encoding`` (the requested
    encoder ``kind`` and ``kwargs``, and the ``class`` it resolved to)."""
    src = {
        "schema": SOURCE_SCHEMA,
        "rollout_files": rollout_files(rollout_dir),
        "clip_len": int(clip_len),
        "encoder": dict(encoding),
    }
    return dict(json.loads(json.dumps(src)))


def _listed(items: list[str], limit: int = 8) -> str:
    return ", ".join(items[:limit]) + (f" and {len(items) - limit} more" if len(items) > limit else "")


def check_latents(
    out_dir: Path, rollout_dirs: list[Path], clip_len: int, encoding: Mapping[str, Any], *, orphans: bool = True
) -> None:
    """Raise ``RuntimeError`` unless every latent in ``out_dir`` of a rollout in ``rollout_dirs`` has a source
    record equal to the one this run would write, the latents there come from one encoder class, and (with
    ``orphans``) no latent there belongs to a rollout outside ``rollout_dirs``. ``encoding`` without ``class``
    (a parent that has not built its encoder) leaves the class out of the comparison. Nothing is changed."""
    from world2.eval.relocalize_real import key_differences

    if not out_dir.is_dir():
        return
    names = {rd.name for rd in rollout_dirs}
    if orphans:
        extra = sorted(p.stem for p in out_dir.glob("*.npz") if p.stem not in names)
        if extra:
            raise RuntimeError(
                f"jepa_features: {out_dir} holds latents of rollouts that are not in this run's input "
                f"({_listed(extra)}); training reads every latent there. No latent was deleted or overwritten. "
                "Run in a fresh workspace or move that folder aside."
            )
    legacy: list[str] = []
    differ: list[str] = []
    classes: set[str] = set()
    for rd in rollout_dirs:
        if not (out_dir / f"{rd.name}.npz").exists():
            continue
        path = source_path(out_dir, rd.name)
        if not path.is_file():
            legacy.append(rd.name)
            continue
        prev = load_json(path)
        enc = prev.get("encoder") if isinstance(prev, Mapping) else None
        if isinstance(enc, Mapping):
            classes.add(str(enc.get("class")))
            if "class" not in encoding:
                prev = {**prev, "encoder": {k: v for k, v in enc.items() if k != "class"}}
        diffs = key_differences(prev, latent_source(rd, clip_len, encoding))
        if diffs:
            differ.append(f"{rd.name} ({', '.join(diffs)})")
    if legacy:
        raise RuntimeError(
            f"jepa_features: latents in {out_dir} have no source record (<rollout>.source.json), so nothing shows "
            f"they were made from this run's rollouts and encoder ({_listed(legacy)}). No latent was deleted or "
            "overwritten. Run in a fresh workspace or move that folder aside."
        )
    if differ:
        raise RuntimeError(
            f"jepa_features: latents in {out_dir} were made from other rollouts or settings ({_listed(differ, 4)}). "
            "No latent was deleted or overwritten. Run in a fresh workspace, move that folder aside, or rerun with "
            "the inputs their source records name."
        )
    if len(classes) > 1:
        raise RuntimeError(
            f"jepa_features: latents in {out_dir} come from {len(classes)} encoder classes "
            f"({_listed(sorted(classes))}). No latent was deleted or overwritten. Run in a fresh workspace or move "
            "that folder aside."
        )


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
    *,
    encoding: Mapping[str, Any],
) -> dict[str, Any]:
    """Encode every rollout in ``rollout_dirs`` (skipping those whose ``.npz`` exists) and write
    ``norm.json`` over all of them. Stops early (``complete: false``) when ``budget`` says so.
    ``encoding`` is the requested encoder (``kind``, ``kwargs``): each latent's source record is written
    before the latent, and an existing latent is skipped only when its record matches this run's
    (``check_latents``, done before anything is encoded). Each rollout is encoded from a private copy of the
    files it is read from (``generation.snapshot``), checked against the rollout's state, and its record is
    hashed from that copy, so the record describes the files the latent was made from even when the rollout's
    folder changes meanwhile; a rollout whose files no longer match its state is refused (``RuntimeError``) and
    neither a latent nor a record of it is written. A latent is replaced only after the new one is encoded: the
    old latent goes, then the new record is written, then the new latent, so an encode that fails keeps the old
    latent and its record, and a cut-off overwrite never leaves an old latent under a new record."""
    budget = budget or TimeBudget.unlimited()
    out_dir.mkdir(parents=True, exist_ok=True)
    full = {**encoding, "class": type(encoder).__name__}
    if skip_existing:
        check_latents(out_dir, rollout_dirs, clip_len, full, orphans=False)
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
        read = ("rollout.npz", "rgb.mp4") if (rd / "rgb.mp4").exists() else ("rollout.npz", "rgb")
        with tempfile.TemporaryDirectory(prefix="world2-rollout-") as tmp:
            snap = snapshot(rd, Path(tmp), read, reader="jepa_features")  # one version: record and latent
            source = latent_source(snap, clip_len, full)
            d = encode_rollout(encoder, snap, clip_len, device)
        enc_s += time.time() - t1
        n_steps += int(d["z"].shape[0])
        if not np.isfinite(d["z"].astype(np.float32)).all():
            n_nonfinite += 1
            log.warning("non-finite latents in %s", rd.name)
        target.unlink(missing_ok=True)  # an overwrite: the old latent goes before the new record
        save_json(source_path(out_dir, rd.name), source)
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
        first = next(rd for rd in rollout_dirs if (out_dir / f"{rd.name}.npz").exists())
        info["latent_dim"] = int(load_npz(out_dir / f"{first.name}.npz")["z"].shape[-1])
    if (out_dir / "norm.json").exists() and "latent_dim" not in info:
        info["latent_dim"] = int(load_json(out_dir / "norm.json")["latent_dim"])
    return info


VERIFIED = "every latent's source record matches a finished rollout of the rollouts input"


def _record(latent_dir: Path, name: str, stage: str) -> dict[str, Any]:
    """The source record of latent ``name``, with every field of a record: ``RuntimeError`` when it is not one."""
    path = source_path(latent_dir, name)
    try:
        rec = load_json(path)
    except ValueError:
        rec = None
    ok = isinstance(rec, Mapping) and rec.get("schema") == SOURCE_SCHEMA
    clip = rec.get("clip_len") if ok else None
    enc = rec.get("encoder") if ok else None
    files = rec.get("rollout_files") if ok else None
    ok = ok and isinstance(clip, int) and not isinstance(clip, bool) and clip > 0
    ok = ok and isinstance(enc, Mapping) and isinstance(enc.get("kind"), str)
    ok = (
        ok and isinstance(enc, Mapping) and isinstance(enc.get("kwargs"), Mapping) and isinstance(enc.get("class"), str)
    )
    ok = ok and isinstance(files, Mapping) and bool(files)
    ok = ok and isinstance(files, Mapping) and all(isinstance(k, str) and isinstance(v, str) for k, v in files.items())
    if not ok:
        raise RuntimeError(
            f"{stage}: {path} is not a {SOURCE_SCHEMA} record. Nothing was read or changed. Run jepa_features again "
            "in a fresh workspace."
        )
    return dict(rec)


def verify_latents(latent_dir: Path, rollout_dirs: list[Path] | None, stage: str) -> tuple[bool, str]:
    """The check of a stage that reads the latents of a ``jepa_features`` input: every latent there must have
    a source record matching a finished rollout of the ``rollouts`` input it reads beside them (``check_latents``,
    with orphans and the encoder; ``clip_len`` and the encoder come from the records). ``RuntimeError`` before
    anything is read or written when a record is not a whole record (each is checked, not the first only), when
    the records name more than one ``clip_len`` or encoder, when latents with and without records are mixed, or
    when a record does not match. Returns ``(verified, reason)``: verified only when every latent was checked
    against the rollouts input (``reason`` then says so); otherwise ``False`` with a warning and the reason a
    consumer records as ``latents_reason``: no latent, no record on any latent (legacy features, made before
    records existed), or no ``rollouts`` input."""
    names = sorted(p.stem for p in latent_dir.glob("*.npz")) if latent_dir.is_dir() else []
    if not names:
        reason = "no latent in the jepa_features input, so none was checked"
        log.warning("%s: %s", stage, reason)
        return False, reason
    recorded = [n for n in names if source_path(latent_dir, n).is_file()]
    if not recorded:
        reason = f"the {len(names)} latents have no source record (legacy features, made before records existed)"
        log.warning("%s: %s; they are read unverified", stage, reason)
        return False, reason
    if len(recorded) < len(names):
        bare = [n for n in names if n not in recorded]
        raise RuntimeError(
            f"{stage}: the latents in {latent_dir} mix latents with and without source records (no record: "
            f"{_listed(bare)}), so some come from another run. Nothing was read or changed. Use features made in "
            "one run, or run jepa_features again in a fresh workspace."
        )
    records = {n: _record(latent_dir, n, stage) for n in recorded}
    clip_lens = sorted({int(r["clip_len"]) for r in records.values()})
    if len(clip_lens) > 1:
        raise RuntimeError(
            f"{stage}: the latents in {latent_dir} were made with more than one clip_len "
            f"({', '.join(map(str, clip_lens))}), so they come from more than one run. Nothing was read or changed. "
            "Use features made in one run, or run jepa_features again in a fresh workspace."
        )
    encoders = sorted({json.dumps(r["encoder"], sort_keys=True) for r in records.values()})
    if len(encoders) > 1:
        raise RuntimeError(
            f"{stage}: the latents in {latent_dir} were made with more than one encoder ({_listed(encoders, 4)}), "
            "so they come from more than one run. Nothing was read or changed. Use features made in one run, or run "
            "jepa_features again in a fresh workspace."
        )
    if rollout_dirs is None:
        reason = "no rollouts input, so the latents' source records were not checked against rollouts"
        log.warning("%s: %s", stage, reason)
        return False, reason
    try:
        check_latents(latent_dir, rollout_dirs, clip_lens[0], records[recorded[0]]["encoder"])
    except RuntimeError as e:
        raise RuntimeError(
            f"{stage}: the latents of the jepa_features input do not match the rollouts input it reads beside "
            f"them. Nothing was read or changed. Use the features made from this rollouts artifact, or run "
            f"jepa_features again. ({e})"
        ) from e
    return True, VERIFIED


def encoding_differences(latent_dir: Path, clip_len: int, encoding: Mapping[str, Any]) -> list[str]:
    """How the ``clip_len`` and encoder the latents were made with (their source records, one of each as
    ``verify_latents`` checked) differ from a reader's own ``clip_len`` and ``encoding`` (``kind``, ``kwargs``,
    ``class``): the comparison ``check_latents`` makes between runs of ``jepa_features``. Empty when they agree or
    no latent has a record."""
    names = sorted(p.stem for p in latent_dir.glob("*.npz")) if latent_dir.is_dir() else []
    first = next((n for n in names if source_path(latent_dir, n).is_file()), None)
    if first is None:
        return []
    rec = load_json(source_path(latent_dir, first))
    diffs: list[str] = []
    if int(rec["clip_len"]) != int(clip_len):
        diffs.append(f"clip_len {int(rec['clip_len'])} in the latents' records, {int(clip_len)} here")
    made, mine = json.dumps(rec["encoder"], sort_keys=True), json.dumps(dict(encoding), sort_keys=True)
    if made != mine:
        diffs.append(f"encoder {made} in the latents' records, {mine} here")
    return diffs
