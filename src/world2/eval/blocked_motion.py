"""Blocked-motion diagnostics for the closed-loop planning eval (S2).

``replay-check`` re-draws the episodes of a recorded ``jepa_plan_eval`` run with the shared sampler
(``planning_eval.sample_episodes``) and checks them against the run's per-goal ``start`` /
``goal_xy`` / ``yaw_off`` at the 3 decimals they were written with, so later S2 experiments can rely
on replaying exactly the audited episodes::

    python -m world2.eval.blocked_motion replay-check --trace <metrics.json> --sha256 <hex> \\
        --seed 0 --n-goals 20 --proxy <proxy artifact dir>

The planning grid needs the scene program and the splats the run planned on (``--proxy``: the proxy
artifact directory with ``scene_program.json`` and ``splats.pt``); ``yaw_noise``, ``coverage_mask``
and ``coverage_min_frac`` come from the run's ``manifest.json`` next to the trace (the stage
defaults otherwise). Exit status: 0 all goals match, 1 a goal differs, 2 the trace's sha256 differs.

The experiment arms (S2 plan D6) are overrides of the headline protocol and its ``cem`` block: ``ARMS``,
``build_arm`` (strict about keys), ``check_pairing`` (the arms ran the same episodes) and
``default_policy_arm`` (which arm the committed ``jepa_plan_eval`` config runs).

Fix B (S2 §6.4 B, plan D8): ``calibrate_posterior`` scores ``planner.posterior_check`` causally on the
validation rollouts, ``choose_margin`` picks the margin with the best F1; ``calibrate_posterior_cached`` does the
same on cached latents, for CPU tests and diagnostics only.

The stage ``blocked_motion`` (``world2.stages``, S2 §6.3) writes its files with the helpers below:
``episodes_json`` / ``canonical_json`` (byte-stable JSON), ``write_trace`` / ``load_trace`` (``trace.npz``),
``arm_summary``, ``support_inputs`` (plan D13) and ``retire_candidate`` (plan D12)."""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from world2.jepa.planner import CemConfig

# the stage defaults ``jepa_plan_eval`` falls back to (stages.plan_protocol / planning_success)
DEFAULTS: dict[str, Any] = {"yaw_noise": 0.8, "coverage_mask": True, "coverage_min_frac": 0.1}
MIN_DIST, MAX_DIST = 1.0, 3.0  # planning_success defaults; the stage does not set them

# S2 plan D6: each arm sets the head's planner weight and what corrects a blocked dead-reckoning step
ARMS: dict[str, dict[str, Any]] = {
    "head": {"blocked_weight": 2.0, "blocked_correction": "head"},
    "nohead": {"blocked_weight": 0.0, "blocked_correction": "none"},
    "posterior": {"blocked_weight": 0.0, "blocked_correction": "posterior"},
    "costonly": {"blocked_weight": 2.0, "blocked_correction": "none"},
}
ARM_PRIORITY: dict[str, int] = {"head": 1, "nohead": 2, "posterior": 3, "costonly": 4}  # 4 is dropped first
# the keys an arm's protocol may hold: the headline protocol (stages.headline_protocol), the head's planner
# weight (into ``CemConfig``) and the S2 keys
ARM_KEYS = frozenset(
    {
        "localization",
        "yaw_source",
        "reloc_every",
        "backoff_after",
        "image",
        "blocked_weight",
        "blocked_correction",
        "posterior_margin",
        "backoff_speed",
    }
)
PAIRING_KEYS = ("goal", "start_full", "goal_full", "yaw0_full")


def build_arm(protocol: dict[str, Any], cem: dict[str, Any], arm: str) -> tuple[dict[str, Any], CemConfig]:
    """``protocol`` with arm ``arm``'s overrides, and the ``CemConfig`` of the ``cem`` block (its keys that are
    ``CemConfig`` fields, as ``stage_jepa_plan_eval`` reads it) with the arm's ``blocked_weight``. Raises
    ``KeyError`` for an unknown arm or a key outside ``ARM_KEYS`` in ``protocol`` or the arm, and ``ValueError``
    for a ``blocked_correction`` outside ``BLOCKED_CORRECTIONS``. The result always holds ``blocked_correction``
    (``head`` when neither sets it). The inputs are not changed."""
    from world2.eval.planning_eval import BLOCKED_CORRECTIONS
    from world2.jepa.planner import CemConfig

    if arm not in ARMS:
        raise KeyError(f"unknown arm {arm!r}; arms: {sorted(ARMS)}")
    over = ARMS[arm]
    for where, keys in (("protocol", protocol), (f"arm {arm!r}", over)):
        bad = sorted(set(keys) - ARM_KEYS)
        if bad:
            raise KeyError(f"{where}: unknown keys {bad}; allowed: {sorted(ARM_KEYS)}")
        corr = keys.get("blocked_correction", "head")
        if corr not in BLOCKED_CORRECTIONS:
            raise ValueError(f"{where}: blocked_correction must be one of {BLOCKED_CORRECTIONS}, got {corr!r}")
    out = {"blocked_correction": "head", **protocol, **{k: v for k, v in over.items() if k != "blocked_weight"}}
    out.pop("blocked_weight", None)
    fields = {f.name for f in dataclasses.fields(CemConfig)}
    cem_kw = {k: v for k, v in cem.items() if k in fields}
    weight = over.get("blocked_weight", protocol.get("blocked_weight"))
    if weight is not None:
        cem_kw["blocked_weight"] = float(weight)
    return out, CemConfig(**cem_kw)


def check_pairing(arms: dict[str, list[dict[str, Any]]]) -> None:
    """Raise ``ValueError`` unless every arm's per-goal rows hold the same goals with equal ``PAIRING_KEYS``
    (exact: the episodes come from one sampler, ``planning_eval.sample_episodes``)."""
    if not arms:
        raise ValueError("no arms to pair")
    keyed: dict[str, dict[int, tuple[Any, ...]]] = {}
    for name, rows in arms.items():
        keyed[name] = {}
        for r in rows:
            missing = [k for k in PAIRING_KEYS if k not in r]
            if missing:
                raise ValueError(f"arm {name!r}: a per-goal row lacks {missing}")
            g = int(r["goal"])
            if g in keyed[name]:
                raise ValueError(f"arm {name!r}: goal {g} appears twice")
            keyed[name][g] = tuple(json.dumps(r[k]) for k in PAIRING_KEYS)
    ref_name, ref = next(iter(keyed.items()))
    for name, got in keyed.items():
        if set(got) != set(ref):
            raise ValueError(f"arms {ref_name!r} and {name!r} ran other goals: {sorted(ref)} vs {sorted(got)}")
        for g in sorted(ref):
            if got[g] != ref[g]:
                raise ValueError(f"arms {ref_name!r} and {name!r} differ on goal {g}: {ref[g]} vs {got[g]}")


def _policy(protocol: dict[str, Any], cem: CemConfig) -> tuple[Any, ...]:
    corr = protocol["blocked_correction"]
    margin = float(protocol["posterior_margin"]) if corr == "posterior" else None
    return float(cem.blocked_weight), corr, margin, float(protocol["backoff_speed"])


def default_policy_arm(stage_cfg: dict[str, Any], profile: Mapping[str, Any]) -> str:
    """The arm whose settings resolved through ``build_arm`` — ``cem.blocked_weight``, ``blocked_correction``,
    ``posterior_margin`` (only under ``posterior``) and ``backoff_speed`` — equal what ``jepa_plan_eval`` resolves
    from ``stage_cfg``. The arms run the stage's protocol with the ``backoff_speed`` / ``posterior_margin`` of
    ``profile`` where it sets them (the experiment's values; the stage's own otherwise). Raises ``ValueError``
    when no arm matches (S2 plan D6, finding 2)."""
    from world2.jepa.planner import CemConfig
    from world2.stages import headline_protocol

    fields = {f.name for f in dataclasses.fields(CemConfig)}
    cem_cfg = dict(stage_cfg.get("cem", {}) or {})
    stage_proto = {
        **headline_protocol(stage_cfg),
        "blocked_correction": str(stage_cfg.get("blocked_correction", "head")),
        "backoff_speed": float(stage_cfg.get("backoff_speed", -0.5)),
    }
    if stage_cfg.get("posterior_margin") is not None:
        stage_proto["posterior_margin"] = float(stage_cfg["posterior_margin"])
    if stage_proto["blocked_correction"] == "posterior" and "posterior_margin" not in stage_proto:
        raise ValueError("blocked_correction is 'posterior' but the stage config sets no posterior_margin")
    want = _policy(stage_proto, CemConfig(**{k: v for k, v in cem_cfg.items() if k in fields}))
    base = {k: v for k, v in stage_proto.items() if k != "blocked_correction"}
    for k in ("backoff_speed", "posterior_margin"):
        if profile.get(k) is not None:
            base[k] = float(profile[k])
    tried: dict[str, tuple[Any, ...]] = {}
    for arm in sorted(ARMS, key=ARM_PRIORITY.__getitem__):
        proto, cem = build_arm(base, cem_cfg, arm)
        if proto["blocked_correction"] == "posterior" and "posterior_margin" not in proto:
            tried[arm] = ("no posterior_margin",)
            continue
        tried[arm] = _policy(proto, cem)
        if tried[arm] == want:
            return arm
    raise ValueError(
        f"no arm matches the stage's policy {want} (blocked_weight, correction, margin, backoff_speed); "
        f"arms resolve to {tried}"
    )


def choose_margin(d_cmd: Sequence[float], d_rot: Sequence[float], labels: Sequence[bool]) -> dict[str, Any]:
    """Fix B's margin (S2 §6.4 B, plan D8): the ``margin`` for which ``stayed = d_cmd - d_rot > margin`` has the
    highest F1 against ``labels`` (True = the step was blocked). The candidates are the distinct values of the
    difference (a margin equal to one leaves that step "moved") and the double just below the smallest (every step
    "stayed"); F1 is compared exactly (as a fraction), and a tie goes to the smallest margin. Returns ``margin``,
    ``precision``, ``recall``, ``f1`` at it and ``n_pos``; with no positive label ``margin`` and the scores are
    ``None`` and ``n_pos`` is 0. Pure numpy."""
    from fractions import Fraction

    import numpy as np

    dc, dr = np.asarray(d_cmd, np.float64).reshape(-1), np.asarray(d_rot, np.float64).reshape(-1)
    y = np.asarray(labels, bool).reshape(-1)
    if not dc.shape == dr.shape == y.shape:
        raise ValueError(f"d_cmd, d_rot and labels must have one length, got {dc.shape}, {dr.shape}, {y.shape}")
    n_pos = int(y.sum())
    if n_pos == 0:
        return {"margin": None, "precision": None, "recall": None, "f1": None, "n_pos": 0}
    diff = dc - dr
    values = np.unique(diff)  # sorted ascending: the first best F1 found is the smallest margin
    best: tuple[Fraction, float, int, int] | None = None
    for m in [float(np.nextafter(values[0], -np.inf)), *(float(v) for v in values)]:
        pred = diff > m
        tp, fp = int((pred & y).sum()), int((pred & ~y).sum())
        f1 = Fraction(2 * tp, 2 * tp + fp + (n_pos - tp))
        if best is None or f1 > best[0]:
            best = (f1, m, tp, fp)
    assert best is not None
    f1, m, tp, fp = best
    return {
        "margin": m,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / n_pos,
        "f1": float(f1),
        "n_pos": n_pos,
    }


def _pick_steps(labels: Sequence[bool], subsample: int | None, seed: int) -> list[int]:
    """Indices into ``labels``: all of them for ``subsample`` None, else every positive plus ``subsample`` others
    drawn without replacement with ``seed`` (all of them when fewer exist), in their original order."""
    import numpy as np

    if subsample is None:
        return list(range(len(labels)))
    pos = [i for i, b in enumerate(labels) if b]
    neg = [i for i, b in enumerate(labels) if not b]
    k = min(max(0, int(subsample)), len(neg))
    drawn: list[int] = np.random.default_rng(seed).choice(len(neg), size=k, replace=False).tolist() if k else []
    return sorted(pos + [neg[j] for j in drawn])


def calibrate_posterior(
    model: Any,
    encoder: Any,
    rollouts_dir: Path | str,
    val_names: Sequence[str],
    norm: dict[str, Any] | None,
    context: int,
    tb: int,
    subsample: int | None,
    seed: int,
    *,
    clip_len: int = 16,
) -> dict[str, Any]:
    """Fix B's causal calibration data (S2 §6.4 B, plan D8): ``posterior_check``'s distances for the steps of the
    validation rollouts ``val_names`` under ``rollouts_dir``, computed as the planner does in closed loop. Step
    ``s`` of a rollout (frames from ``rgb.mp4`` via ``read_mp4``, the ``rgb/`` PNG folder otherwise; ``action``
    and ``blocked`` from ``rollout.npz``, ``action[t]`` / ``blocked[t]`` the move from frame t to t+1) has the
    pre-context ``encode_context(frames[: s·tb + 1], action[: s·tb])``, the post-context
    ``encode_context(frames[: (s+1)·tb + 1], action[: (s+1)·tb])`` (the planner's rolling window: ``context``,
    ``tb``, ``clip_len``, ``norm``), the tubelet-mean action ``action[s·tb : (s+1)·tb].mean(0)`` and the label
    ``mean(blocked[s·tb : (s+1)·tb]) > 0.5``. One context cache per rollout, so a post-context is reused as the
    next step's pre-context. ``subsample`` None scores every step; an integer ``k`` every blocked step plus ``k``
    others drawn with ``seed`` (over all rollouts' steps). Costs encoder passes (about one per scored step plus
    one per gap in the subsample). Returns ``d_cmd``, ``d_rot``, ``labels`` (lists, one per scored step, in
    rollout then step order), ``steps`` ([name, s] per scored step), ``n_steps``, ``n_pos`` and ``seconds``."""
    import time

    import numpy as np

    from world2.common.io import load_npz
    from world2.eval.planning_eval import ContextOut, encode_context
    from world2.jepa.planner import posterior_check

    t0 = time.time()
    root = Path(rollouts_dir)
    meta: list[tuple[str, np.ndarray, int]] = []  # name, action, n_steps
    cand: list[tuple[int, int]] = []  # (rollout index, step)
    labels_all: list[bool] = []
    for name in val_names:
        d = root / name
        r = load_npz(d / "rollout.npz")
        if "blocked" not in r:
            raise ValueError(f"{d}: rollout.npz has no blocked labels; fix B cannot be calibrated on it")
        action = np.asarray(r["action"], np.float32)
        blocked = np.asarray(r["blocked"], np.float32).reshape(-1)
        n_frames = int(_rollout_frames(d).shape[0])  # decoded again below; encoder passes dominate
        n_steps = max(0, min((n_frames - 1) // tb, action.shape[0] // tb, blocked.shape[0] // tb))
        ri = len(meta)
        meta.append((name, action, n_steps))
        for s in range(n_steps):
            cand.append((ri, s))
            labels_all.append(bool(blocked[s * tb : (s + 1) * tb].mean() > 0.5))
    keep = _pick_steps(labels_all, subsample, seed)
    d_cmd: list[float] = []
    d_rot: list[float] = []
    labels: list[bool] = []
    steps: list[list[Any]] = []
    by_rollout: dict[int, list[int]] = {}
    for i in keep:
        by_rollout.setdefault(cand[i][0], []).append(i)
    for ri in sorted(by_rollout):
        name, action, _n = meta[ri]
        d = root / name
        frames = _rollout_frames(d)
        cache: dict[int, ContextOut] = {}
        for i in by_rollout[ri]:
            s = cand[i][1]
            pre = encode_context(
                encoder, frames[: s * tb + 1], list(action[: s * tb]), context, tb, clip_len, norm, cache=cache
            )
            post = encode_context(
                encoder,
                frames[: (s + 1) * tb + 1],
                list(action[: (s + 1) * tb]),
                context,
                tb,
                clip_len,
                norm,
                cache=cache,
            )
            a = action[s * tb : (s + 1) * tb].mean(0)
            _stayed, dc, dr = posterior_check(model, pre.z_ctx, post.z_ctx[-1], a, pre.past, 0.0)
            d_cmd.append(dc)
            d_rot.append(dr)
            labels.append(labels_all[i])
            steps.append([name, s])
    return {
        "d_cmd": d_cmd,
        "d_rot": d_rot,
        "labels": labels,
        "steps": steps,
        "n_steps": len(labels),
        "n_pos": int(sum(labels)),
        "seconds": time.time() - t0,
    }


def _rollout_frames(rollout_dir: Path) -> Any:
    """A rollout's frames, uint8 (T, H, W, 3): ``rgb.mp4``, else the ``rgb/`` PNG folder ``write_mp4`` falls back to."""
    from world2.common.io import read_mp4

    mp4 = rollout_dir / "rgb.mp4"
    return read_mp4(mp4 if mp4.exists() else rollout_dir / "rgb")


def calibrate_posterior_cached(
    model: Any,
    latents_dir: Path | str,
    val_names: Sequence[str],
    norm: dict[str, Any] | None,
    context: int,
    subsample: int | None,
    seed: int,
    *,
    rollouts_dir: Path | str | None = None,
) -> dict[str, Any]:
    """For CPU tests and diagnostics only; no stage calls it. ``calibrate_posterior`` on the cached
    ``jepa_features`` latents ``<latents_dir>/<name>.npz`` (``z`` (T, N, D), ``action`` (T, A), ``blocked`` or,
    without it, the labels from ``<rollouts_dir>/<name>/rollout.npz``) instead of the planner's rolling window:
    latent step ``k`` (``context - 1 ≤ k ≤ T - 2``) is scored from ``z[k-C+1 : k+1]``, the past actions
    ``action[k-C+1 : k]``, the action ``action[k]`` and the next latent ``z[k+1]`` (normalised with ``norm``);
    label ``blocked[k] > 0.5``. These latents come from whole clips, not the planner's causal window (plan B11),
    so a margin from here is a diagnostic, not fix B's margin. Same return keys and ``subsample`` rule."""
    import time

    import numpy as np
    import torch

    from world2.common.io import load_npz
    from world2.eval.planning_eval import _normalizer
    from world2.jepa.data import rollout_blocked
    from world2.jepa.planner import posterior_check

    t0 = time.time()
    _norm = _normalizer(norm)
    clips: list[tuple[str, torch.Tensor, np.ndarray]] = []
    cand: list[tuple[int, int]] = []
    labels_all: list[bool] = []
    for name in val_names:
        f = load_npz(Path(latents_dir) / f"{name}.npz")
        z = _norm(torch.as_tensor(np.asarray(f["z"], np.float32)))
        action = np.asarray(f["action"], np.float32)
        blocked = f.get("blocked")
        if blocked is None and rollouts_dir is not None:
            blocked = rollout_blocked(Path(rollouts_dir) / name, z.shape[0])
        if blocked is None:
            raise ValueError(f"{name}: no blocked labels in the latents or the rollout")
        b = np.asarray(blocked, np.float32).reshape(-1)
        ci = len(clips)
        clips.append((name, z, action))
        for k in range(context - 1, z.shape[0] - 1):
            cand.append((ci, k))
            labels_all.append(bool(b[k] > 0.5))
    keep = _pick_steps(labels_all, subsample, seed)
    d_cmd: list[float] = []
    d_rot: list[float] = []
    steps: list[list[Any]] = []
    for i in keep:
        ci, k = cand[i]
        name, z, action = clips[ci]
        past = action[k - context + 1 : k] if context > 1 else None
        _stayed, dc, dr = posterior_check(model, z[k - context + 1 : k + 1], z[k + 1], action[k], past, 0.0)
        d_cmd.append(dc)
        d_rot.append(dr)
        steps.append([name, k])
    labels = [labels_all[i] for i in keep]
    return {
        "d_cmd": d_cmd,
        "d_rot": d_rot,
        "labels": labels,
        "steps": steps,
        "n_steps": len(labels),
        "n_pos": int(sum(labels)),
        "seconds": time.time() - t0,
    }


def backoff_coverage(
    rollouts_dir: Path | str,
    names: Sequence[str],
    backoff_speed: float = -0.5,
    near: float = 0.05,
    min_frac: float = 0.01,
    replacement: str = "p90",
) -> dict[str, Any]:
    """Fix D (S2 §6.4 D, plan D7): is the back-off speed inside the training range of reverse actions?

    Over the action frames of ``<rollouts_dir>/<name>/rollout.npz`` for ``names``: ``v`` is column 0 of its
    ``action`` array, the normalised (v, ω) the executor was commanded each frame, the space the planner's
    ``backoff_speed`` is in (the predictor's per-step actions are tubelet means of these frames). A reverse frame
    has ``v < 0``; it is *near* the back-off speed when ``|v - backoff_speed| <= near``. Returns ``n_frames``,
    ``n_reverse``, ``reverse_frac``, ``n_near``, ``near_frac`` (of the reverse frames), ``n_reverse_blocked`` (reverse
    frames with the ``blocked`` flag; a rollout without it counts 0), ``p90_abs_v`` (90th percentile of ``|v|`` over
    reverse frames), ``fires`` (``near_frac < min_frac``) and ``replacement_speed``: ``-round(p90_abs_v, 2)`` when
    it fires, else ``None``. Without a reverse frame ``near_frac`` and ``p90_abs_v`` are ``None`` and it does not
    fire. Raises ``ValueError`` for no names, no action frames, a missing rollout, ``replacement`` other than
    ``"p90"``, ``near < 0`` or ``min_frac`` outside [0, 1]."""
    import numpy as np

    from world2.common.io import load_npz

    if replacement != "p90":
        raise ValueError(f"replacement must be 'p90', got {replacement!r}")
    if near < 0:
        raise ValueError(f"near must be >= 0, got {near}")
    if not 0.0 <= min_frac <= 1.0:
        raise ValueError(f"min_frac must be in [0, 1], got {min_frac}")
    if not names:
        raise ValueError("backoff_coverage needs at least one rollout name (names is empty)")
    vs: list[Any] = []
    flags: list[Any] = []
    for name in names:
        f = Path(rollouts_dir) / name / "rollout.npz"
        if not f.exists():
            raise ValueError(f"{name}: no rollout.npz under {rollouts_dir}")
        d = load_npz(f)
        v = np.asarray(d["action"], np.float64).reshape(-1, np.asarray(d["action"]).shape[-1])[:, 0]
        b = np.asarray(d["blocked"], bool).reshape(-1)[: v.shape[0]] if "blocked" in d else np.zeros(0, bool)
        vs.append(v)
        flags.append(np.concatenate([b, np.zeros(v.shape[0] - b.shape[0], bool)]))
    v_all, blocked = np.concatenate(vs), np.concatenate(flags)
    n_frames = int(v_all.shape[0])
    if n_frames == 0:
        raise ValueError("no action frames in the named rollouts")
    rev = v_all < 0
    n_reverse = int(rev.sum())
    n_near = int((rev & (np.abs(v_all - backoff_speed) <= near)).sum())
    out: dict[str, Any] = {
        "n_frames": n_frames,
        "n_reverse": n_reverse,
        "reverse_frac": float(n_reverse / n_frames),
        "n_near": n_near,
        "near_frac": None,
        "n_reverse_blocked": int((rev & blocked).sum()),
        "p90_abs_v": None,
        "fires": False,
        "replacement_speed": None,
    }
    if n_reverse:
        out["near_frac"] = float(n_near / n_reverse)
        out["p90_abs_v"] = float(np.percentile(np.abs(v_all[rev]), 90))
        out["fires"] = bool(out["near_frac"] < min_frac)
        if out["fires"]:
            out["replacement_speed"] = -round(out["p90_abs_v"], 2)
    return out


# --- stage ``blocked_motion`` (S2 §6.3, plan Task 7): canonical JSON, the trace file and the arm summaries ---

EVAL_RESULT_SCHEMA = "world2.blocked-eval-result/1"
# fixed class-code table of ``trace.npz`` (planning_eval.PROBE_CLASSES order): forward 0, turn 1, reverse 2
CLASS_CODES: dict[str, int] = {"forward": 0, "turn": 1, "reverse": 2}
ARM_ORDER: tuple[str, ...] = tuple(sorted(ARMS, key=ARM_PRIORITY.__getitem__))  # arm codes of ``trace.npz``


def _plain(obj: Any, nan_to_none: bool = False) -> Any:
    """``obj`` as JSON types: mappings (string keys), lists, finite floats, ints, bools, strings and None. Numpy
    arrays and scalars (and anything with ``tolist``, such as a tensor) become lists / numbers; a NaN or an infinity
    raises ``ValueError``, or becomes ``None`` with ``nan_to_none``."""
    import math

    import numpy as np

    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, np.generic):
        return _plain(obj.item(), nan_to_none)
    if isinstance(obj, int):
        return int(obj)
    if isinstance(obj, float):
        if not math.isfinite(obj):
            if nan_to_none:
                return None
            raise ValueError(f"non-finite number {obj!r} in canonical JSON")
        return float(obj)
    if isinstance(obj, Mapping):
        return {str(k): _plain(v, nan_to_none) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_plain(v, nan_to_none) for v in obj]
    if hasattr(obj, "tolist"):
        return _plain(obj.tolist(), nan_to_none)
    raise TypeError(f"not canonical-JSON serialisable: {type(obj)!r}")


def json_safe(obj: Any) -> Any:
    """``obj`` as plain JSON types with every NaN / infinity as ``None`` (what ``eval_result.json`` holds)."""
    return _plain(obj, nan_to_none=True)


def canonical_json(obj: Any) -> bytes:
    """The canonical JSON bytes of ``obj`` (``_plain`` types): sorted keys, no spaces, ``repr``-exact floats, no NaN.
    Equal inputs give equal bytes; ``config_sha256`` and the identity hashes are SHA-256 of these bytes
    (``world2.common.io.sha256_bytes``)."""
    return json.dumps(_plain(obj), sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def episodes_json(episodes: Sequence[Any]) -> bytes:
    """``tuning_episodes.json``: the canonical JSON of the list ``planning_eval.sample_episodes`` returns, each
    episode as ``goal``, ``start``, ``goal_xy``, ``path`` (a list), ``heading``, ``yaw0``; a ``None`` entry (a goal
    index without an episode) is ``null``. Byte-stable; a NaN raises ``ValueError`` (Task 8 hashes the evaluation
    list the same way and compares)."""
    rows: list[Any] = []
    for e in episodes:
        if e is None:
            rows.append(None)
            continue
        rows.append(
            {
                "goal": int(e.goal),
                "start": e.start,
                "goal_xy": e.goal_xy,
                "path": list(e.path) if e.path is not None else None,
                "heading": float(e.heading),
                "yaw0": float(e.yaw0),
            }
        )
    return canonical_json(rows)


def atomic_write_bytes(path: Path, data: bytes) -> None:
    """Write ``data`` to ``path`` through a temporary file in the same folder and ``os.replace``."""
    from world2.common.io import _atomic_write

    _atomic_write(Path(path), lambda p: p.write_bytes(data))


def save_npz_stable(path: Path, arrays: Mapping[str, Any]) -> None:
    """``np.savez_compressed`` without its clock: the zip entries (sorted by name) carry a fixed date, so equal arrays
    give equal bytes and the file holds no timestamp. Atomic; loads with ``np.load(..., allow_pickle=False)``."""
    import zipfile

    import numpy as np

    from world2.common.io import _atomic_write

    def _w(p: Path) -> None:
        with zipfile.ZipFile(p, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for name in sorted(arrays):
                info = zipfile.ZipInfo(f"{name}.npy", date_time=(1980, 1, 1, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                with zf.open(info, "w", force_zip64=True) as fh:
                    np.lib.format.write_array(fh, np.ascontiguousarray(arrays[name]), allow_pickle=False)

    _atomic_write(Path(path), _w)


def arm_summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """An arm's numbers from its per-goal rows (``planning_success`` keys, or ``load_trace``'s rows): goals done,
    ``success`` count and rate, ``mean_drift_m`` (``None`` without a row), ``astar_success`` count (the executed
    A* baseline) and the ``n_est_blocked`` total."""
    n = len(rows)
    succ = sum(1 for r in rows if bool(r["success"]))
    drift = [float(r["drift_m"]) for r in rows]
    return {
        "n_goals_done": n,
        "success": succ,
        "success_rate": succ / n if n else None,
        "mean_drift_m": sum(drift) / n if n else None,
        "astar_success": sum(1 for r in rows if bool(r["astar_execution"]["success"])),
        "n_est_blocked": sum(int(r["n_est_blocked"]) for r in rows),
    }


def support_inputs(rows: Sequence[Mapping[str, Any]], n_goals: int) -> dict[str, float | None]:
    """Plan D13's support inputs over the pooled per-goal rows of the complete arms: ``ppg`` = majority positives
    (``probe_blocked_frac > 0.5``) over every (step, panel action) pair of every arm, divided by the ``n_goals``
    tuning goals (summed over arms, per goal); ``rpg`` the same for the reverse class; ``gpos`` / ``grev`` the
    fraction of the ``n_goals`` tuning goals with at least one majority positive in any arm, pooled / reverse.
    ``None`` each when ``n_goals`` is 0 or no complete arm has a row (not measured, never a measured zero)."""
    pos = rev = 0
    goals_pos: set[int] = set()
    goals_rev: set[int] = set()
    for r in rows:
        cls = list(r.get("probe_classes") or [])
        for step in r.get("probe_trace") or []:
            for c, f in zip(cls, step["probe_blocked_frac"], strict=True):
                if float(f) > 0.5:
                    pos += 1
                    goals_pos.add(int(r["goal"]))
                    if c == "reverse":
                        rev += 1
                        goals_rev.add(int(r["goal"]))
    if n_goals <= 0 or not rows:
        return {"ppg": None, "rpg": None, "gpos": None, "grev": None}
    return {
        "ppg": pos / n_goals,
        "rpg": rev / n_goals,
        "gpos": len(goals_pos) / n_goals,
        "grev": len(goals_rev) / n_goals,
    }


def retire_candidate(summaries: Mapping[str, Mapping[str, Any]]) -> str | None:
    """Plan D12's tuning rule over the arms' ``complete`` flags and summaries: ``posterior`` when it is complete and
    has more successes than ``nohead``, or as many with a lower mean drift; else ``nohead``; ``None`` when ``nohead``
    is not complete."""
    nh = summaries.get("nohead")
    if nh is None or not nh.get("complete"):
        return None
    po = summaries.get("posterior")
    if po is not None and po.get("complete"):
        if po["success"] > nh["success"]:
            return "posterior"
        tie = po["success"] == nh["success"] and None not in (po["mean_drift_m"], nh["mean_drift_m"])
        if tie and po["mean_drift_m"] < nh["mean_drift_m"]:
            return "posterior"
    return "nohead"


def write_trace(path: Path, arms: Mapping[str, Mapping[str, Any]]) -> None:
    """``trace.npz`` (numbers only; loads with ``allow_pickle=False``): per arm (``arm_code`` into ``ARM_ORDER``,
    ``arm_complete``) its per-goal rows from ``arm_goal_offsets``, per row ``goal``, ``success``, ``drift_m``,
    ``astar_success``, ``n_est_blocked``, ``seconds`` and ``probe_classes`` (codes from ``CLASS_CODES``, padded with
    -1 to the widest panel), and per row its probe steps from ``step_offsets`` with ``probe_p`` and
    ``probe_blocked_frac`` (steps × K, padded with NaN). ``arms`` maps arm name → ``{complete, per_goal}``."""
    import numpy as np

    rows: list[Mapping[str, Any]] = []
    arm_code: list[int] = []
    arm_complete: list[int] = []
    arm_off = [0]
    for name, a in arms.items():
        arm_code.append(ARM_ORDER.index(name))
        arm_complete.append(int(bool(a["complete"])))
        rows.extend(a["per_goal"])
        arm_off.append(len(rows))
    k = max([len(r.get("probe_classes") or []) for r in rows] + [0])
    cls = np.full((len(rows), k), -1, np.int8)
    step_off = [0]
    p_steps: list[list[float]] = []
    f_steps: list[list[float]] = []
    for i, r in enumerate(rows):
        c = list(r.get("probe_classes") or [])
        cls[i, : len(c)] = [CLASS_CODES[x] for x in c]
        for s in r.get("probe_trace") or []:
            p_steps.append([float(x) for x in s["probe_p"]] + [float("nan")] * (k - len(s["probe_p"])))
            f = [float(x) for x in s["probe_blocked_frac"]]
            f_steps.append(f + [float("nan")] * (k - len(f)))
        step_off.append(len(p_steps))
    arrays = {
        "arm_code": np.asarray(arm_code, np.int64),
        "arm_complete": np.asarray(arm_complete, np.int8),
        "arm_goal_offsets": np.asarray(arm_off, np.int64),
        "goal": np.asarray([int(r["goal"]) for r in rows], np.int64),
        "success": np.asarray([int(bool(r["success"])) for r in rows], np.int8),
        "drift_m": np.asarray([float(r["drift_m"]) for r in rows], np.float64),
        "astar_success": np.asarray([int(bool(r["astar_execution"]["success"])) for r in rows], np.int8),
        "n_est_blocked": np.asarray([int(r["n_est_blocked"]) for r in rows], np.int64),
        "seconds": np.asarray([float(r.get("seconds", 0.0)) for r in rows], np.float64),
        "probe_classes": cls,
        "step_offsets": np.asarray(step_off, np.int64),
        "probe_p": np.asarray(p_steps, np.float64).reshape(len(p_steps), k),  # (0, 0) when no arm has a row
        "probe_blocked_frac": np.asarray(f_steps, np.float64).reshape(len(f_steps), k),
    }
    save_npz_stable(path, arrays)


def load_trace(path: Path | str) -> dict[str, Any]:
    """``write_trace``'s file back as ``{"arms": {name: {"complete", "per_goal"}}}``; each row holds ``goal``,
    ``success``, ``drift_m``, ``astar_execution: {"success"}``, ``n_est_blocked``, ``seconds`` and, with a probe,
    ``probe_classes`` (names) and ``probe_trace`` (``probe_p``, ``probe_blocked_frac`` per step): enough for
    ``arm_summary`` and ``reliability.probe_metrics``."""
    from world2.common.io import load_npz

    z = load_npz(Path(path))
    names = {v: k for k, v in CLASS_CODES.items()}
    off, soff = z["arm_goal_offsets"].tolist(), z["step_offsets"].tolist()
    out: dict[str, Any] = {}
    for a, code in enumerate(z["arm_code"].tolist()):
        rows: list[dict[str, Any]] = []
        for i in range(off[a], off[a + 1]):
            cls = [names[int(c)] for c in z["probe_classes"][i].tolist() if int(c) >= 0]
            k = len(cls)
            row: dict[str, Any] = {
                "goal": int(z["goal"][i]),
                "success": bool(z["success"][i]),
                "drift_m": float(z["drift_m"][i]),
                "astar_execution": {"success": bool(z["astar_success"][i])},
                "n_est_blocked": int(z["n_est_blocked"][i]),
                "seconds": float(z["seconds"][i]),
            }
            if k:
                row["probe_classes"] = cls
                row["probe_trace"] = [
                    {
                        "probe_p": [float(x) for x in z["probe_p"][s, :k]],
                        "probe_blocked_frac": [float(x) for x in z["probe_blocked_frac"][s, :k]],
                    }
                    for s in range(soff[i], soff[i + 1])
                ]
            rows.append(row)
        out[ARM_ORDER[int(code)]] = {"complete": bool(z["arm_complete"][a]), "per_goal": rows}
    return {"arms": out}


def _run_config(trace: Path) -> dict[str, Any]:
    man = trace.parent / "manifest.json"
    cfg = json.loads(man.read_text()).get("config", {}) if man.exists() else {}
    return {k: (cfg.get(k) if cfg.get(k) is not None else v) for k, v in DEFAULTS.items()}


def replay_episodes(proxy: Path, seed: int, n_goals: int, cfg: dict[str, Any]) -> list[Any]:
    """The episodes ``jepa_plan_eval`` draws on the proxy at ``proxy`` (the stage's grid: coverage
    mask from the splats when ``coverage_mask``)."""
    from world2.eval.planning_eval import planning_grid, sample_episodes
    from world2.proxy.program import SceneProgram

    program = SceneProgram.load(proxy / "scene_program.json")
    blocked = None
    if cfg["coverage_mask"]:
        from world2.recon.gaussians import GaussianSet
        from world2.sim.occupancy import coverage_grid

        splats = GaussianSet.load_pt(proxy / "splats.pt")
        blocked = coverage_grid(program, splats.means.cpu().numpy(), min_frac=float(cfg["coverage_min_frac"]))
    grid = planning_grid(program, blocked)
    return sample_episodes(grid, n_goals, seed, float(cfg["yaw_noise"]), MIN_DIST, MAX_DIST)


def _r3(v: Sequence[float]) -> list[float]:
    return [round(float(x), 3) for x in v]


def compare(metrics: dict[str, Any], episodes: list[Any]) -> list[str]:
    """Mismatches between every ``planning*`` block's per-goal episodes and the replayed ones."""
    want = {e.goal: e for e in episodes if e is not None}
    problems: list[str] = []
    blocks = [k for k in metrics if k == "planning" or (k.startswith("planning_") and isinstance(metrics[k], dict))]
    if not blocks:
        return ["no planning block in the trace"]
    for b in blocks:
        rec = {int(g["goal"]): g for g in metrics[b].get("per_goal", [])}
        for gi in sorted(set(rec) | set(want)):
            if gi not in want:
                problems.append(f"{b} goal {gi}: recorded, but the replay draws no episode")
                continue
            if gi not in rec:
                problems.append(f"{b} goal {gi}: replayed, but not in the trace")
                continue
            e, g = want[gi], rec[gi]
            got = {"start": _r3(e.start), "goal_xy": _r3(e.goal_xy), "yaw_off": round(e.yaw0 - e.heading, 3)}
            for k, v in got.items():
                if v != g.get(k):
                    problems.append(f"{b} goal {gi}: {k} replay {v} != trace {g.get(k)}")
    return problems


def replay_check(trace: Path, sha256: str, seed: int, n_goals: int, proxy: Path) -> int:
    digest = hashlib.sha256(trace.read_bytes()).hexdigest()
    if digest != sha256.lower():
        print(f"sha256 mismatch: {trace} is {digest}, expected {sha256}")
        return 2
    metrics = json.loads(trace.read_text())
    cfg = _run_config(trace)
    episodes = replay_episodes(proxy, seed, n_goals, cfg)
    problems = compare(metrics, episodes)
    n_rec = len(metrics.get("planning", {}).get("per_goal", []))
    n_ok = n_rec - len({p.split(":")[0] for p in problems if p.startswith("planning goal ")})
    for p in problems:
        print(p)
    print(f"replay-check: {max(n_ok, 0)} / {n_rec} goals match (seed {seed}, n_goals {n_goals}, {cfg})")
    for e in episodes[:1]:
        if e is not None:
            print(
                f"goal {e.goal}: start {_r3(e.start)}, goal_xy {_r3(e.goal_xy)}, yaw_off {round(e.yaw0 - e.heading, 3)}"
            )
    return 1 if problems else 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m world2.eval.blocked_motion", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    rc = sub.add_parser("replay-check", help="re-draw a recorded plan-eval run's episodes and compare")
    rc.add_argument("--trace", type=Path, required=True, help="the run's jepa_plan_eval metrics.json")
    rc.add_argument("--sha256", required=True, help="expected sha256 of the trace file")
    rc.add_argument("--seed", type=int, default=0)
    rc.add_argument("--n-goals", type=int, default=20)
    rc.add_argument(
        "--proxy",
        type=Path,
        required=True,
        help="the proxy artifact dir the run planned on",
    )
    a = ap.parse_args(argv)
    return replay_check(a.trace, a.sha256, a.seed, a.n_goals, a.proxy)


if __name__ == "__main__":
    raise SystemExit(main())
