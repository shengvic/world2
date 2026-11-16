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
same on cached latents, for CPU tests and diagnostics only."""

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
