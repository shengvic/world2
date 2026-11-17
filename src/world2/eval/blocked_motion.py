"""Blocked-motion diagnostics for the closed-loop planning eval (S2).

``replay-check`` re-draws the episodes of a recorded ``jepa_plan_eval`` run with the shared sampler
(``planning_eval.sample_episodes``) and checks them against the run's per-goal ``start`` /
``goal_xy`` / ``yaw_off`` at the 3 decimals they were written with, so later S2 experiments can rely
on replaying exactly the audited episodes::

    python -m world2.eval.blocked_motion replay-check --trace <metrics.json> --sha256 <hex> \\
        --n-goals 20 --proxy <proxy artifact dir>

The planning grid needs the scene program and the splats the run planned on (``--proxy``: the proxy
artifact directory with ``scene_program.json`` and ``splats.pt``); ``seed`` (unless ``--seed`` is given),
``yaw_noise``, ``coverage_mask`` and ``coverage_min_frac`` come from the run's ``manifest.json`` next to the trace
(the stage defaults otherwise). Exit status: 0 all goals match, 1 a goal differs, 2 the trace's sha256 differs.

The experiment arms (S2 plan D6) are overrides of the headline protocol and its ``cem`` block: ``ARMS``,
``build_arm`` (strict about keys), ``check_pairing`` (the arms ran the same episodes) and
``default_policy_arm`` (which arm the committed ``jepa_plan_eval`` config runs).

Fix B (S2 §6.4 B, plan D8): ``calibrate_posterior`` scores ``planner.posterior_check`` causally on the
validation rollouts, ``choose_margin`` picks the margin with the best F1; ``calibrate_posterior_cached`` does the
same on cached latents, for CPU tests and diagnostics only.

The stage ``blocked_motion`` (``world2.stages``, S2 §6.3) writes its files with the helpers below:
``episodes_json`` / ``canonical_json`` (byte-stable JSON), ``write_trace`` / ``load_trace`` (``trace.npz``),
``arm_summary``, ``support_inputs`` (plan D13) and ``retire_candidate`` (plan D12).

The frozen evaluation profile (S2 §6.1/§6.2, plan Task 8): ``configs/validation/blocked-motion-eval.yaml``, schema
``world2.blocked_profile/1`` (``load_blocked_profile``, strict keys, sha256 of the raw bytes). Eval mode checks it
with ``check_profile_overrides`` (only ``LAUNCH_KEYS`` may be launched), ``verify_identity`` and
``check_disjoint``; ``plan_n_goals`` is the n_goals rule (D13). Two more subcommands::

    python -m world2.eval.blocked_motion freeze --pull <tuning pull> --remaining-s <s> --push-timeout-s <s> \
        --rollouts-suffix … --rollouts-version … --features-suffix … --features-version … \
        --train-suffix … --train-version … --kernel-suffix …
    python -m world2.eval.blocked_motion print-push-args --src-version <n>

``freeze`` fills the unfrozen profile from the hash-checked tuning pull (numbers come from the pull, never by
hand) and refuses a frozen profile, an eval pull, an incomplete arm, a short or unlimited budget, a negative
bootstrap and ``n_goals`` 0, and checks the pulled ``tuning_episodes.json`` by hash and the episodes redrawn from
``grid.npz`` against it by value (``check_redraw``, ``REDRAW_ATOL`` on the angles); ``print-push-args`` prints the
``world2 kaggle push`` arguments of the eval launch. The evaluation episodes are the evaluation seed's draw with
``sample_episodes(exclude=episode_keys(tuning))``: a candidate pair that repeats a tuning ``(start, goal)`` is rejected
inside the sampler (start and goal are grid-cell centres, so seeds can repeat a pair); ``freeze`` and the stage draw
it the same way, the stage draws once and every arm runs that list, and ``check_disjoint`` stays as the raising guard.
Exit status 2 on a refusal.

The decision (S2 §6.6, S2-R7, plan D12, Task 9) and the S2 ledger, three more subcommands::

    python -m world2.eval.blocked_motion decide --pull <eval pull> --dest out/s2/<slug>-v<N>-decision
    python -m world2.eval.blocked_motion print-retire-patch
    python -m world2.eval.blocked_motion ledger push --kernel <slug> --timeout <s> --estimate-h <h> | \
        settle --kernel <slug> --version <n> --pull <pull> | show

``decide`` hash-checks the pull, recomputes the arm table and the probe from ``trace.npz`` and writes
``blocked-decision.json`` (``decide``: pure and total, ``exit`` keep / retire / open with ``closed`` true / false /
null); it exits 0 whenever it writes, 2 when ``--dest`` exists. ``print-retire-patch`` prints the ``jepa_plan_eval``
keys that install the frozen retire candidate. ``ledger`` charges every launch against the 4.0 h session-wall
ceiling and refuses a push that would exceed it."""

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
# the stage's coverage-mask defaults (``yaw_noise`` and the other policy defaults: ``stages.STAGE_POLICY_DEFAULTS``)
DEFAULTS: dict[str, Any] = {"coverage_mask": True, "coverage_min_frac": 0.1}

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
    from world2.stages import STAGE_POLICY_DEFAULTS

    head = STAGE_POLICY_DEFAULTS["blocked_correction"]
    if arm not in ARMS:
        raise KeyError(f"unknown arm {arm!r}; arms: {sorted(ARMS)}")
    over = ARMS[arm]
    for where, keys in (("protocol", protocol), (f"arm {arm!r}", over)):
        bad = sorted(set(keys) - ARM_KEYS)
        if bad:
            raise KeyError(f"{where}: unknown keys {bad}; allowed: {sorted(ARM_KEYS)}")
        corr = keys.get("blocked_correction", head)
        if corr not in BLOCKED_CORRECTIONS:
            raise ValueError(f"{where}: blocked_correction must be one of {BLOCKED_CORRECTIONS}, got {corr!r}")
    out = {"blocked_correction": head, **protocol, **{k: v for k, v in over.items() if k != "blocked_weight"}}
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
    from world2 import stages
    from world2.jepa.planner import CemConfig

    fields = {f.name for f in dataclasses.fields(CemConfig)}
    cem_cfg = dict(stage_cfg.get("cem", {}) or {})
    policy = stages.stage_policy(stage_cfg)  # the stage's own defaults, one copy (S2 final review [111])
    stage_proto = {
        **stages.headline_protocol(stage_cfg),
        "blocked_correction": policy["blocked_correction"],
        "backoff_speed": policy["backoff_speed"],
    }
    if policy["posterior_margin"] is not None:
        stage_proto["posterior_margin"] = policy["posterior_margin"]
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
    ``None`` and ``n_pos`` is 0. A non-finite distance raises ``ValueError`` (refused, not dropped: it is a broken
    measurement, a NaN would count as "moved", and dropping it would shrink the calibration set unseen). Pure
    numpy."""
    from fractions import Fraction

    import numpy as np

    dc, dr = np.asarray(d_cmd, np.float64).reshape(-1), np.asarray(d_rot, np.float64).reshape(-1)
    y = np.asarray(labels, bool).reshape(-1)
    if not dc.shape == dr.shape == y.shape:
        raise ValueError(f"d_cmd, d_rot and labels must have one length, got {dc.shape}, {dr.shape}, {y.shape}")
    if not (np.isfinite(dc).all() and np.isfinite(dr).all()):
        raise ValueError("d_cmd and d_rot must be finite")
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
    drawn without replacement with ``seed`` (all of them when fewer exist), in their original order. A negative
    ``subsample`` raises ``ValueError``."""
    import numpy as np

    if subsample is None:
        return list(range(len(labels)))
    if int(subsample) < 0:  # refused, not clamped to 0 (final review [136])
        raise ValueError(f"subsample must be None or >= 0, got {subsample}")
    pos = [i for i, b in enumerate(labels) if b]
    neg = [i for i, b in enumerate(labels) if not b]
    k = min(int(subsample), len(neg))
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
    fire. Raises ``ValueError`` for no names, no action frames, a missing rollout, a ``blocked`` array whose
    length differs from the action frames', ``replacement`` other than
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
        b = np.asarray(d["blocked"], bool).reshape(-1) if "blocked" in d else np.zeros(v.shape[0], bool)
        if b.shape[0] != v.shape[0]:
            raise ValueError(f"{name}: blocked has {b.shape[0]} frames, action {v.shape[0]}")
        vs.append(v)
        flags.append(b)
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
    index without an episode) is ``null``. Byte-stable; a NaN raises ``ValueError`` (eval mode hashes the
    regenerated tuning list the same way and compares)."""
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


# --- the frozen evaluation profile (S2 §6.1/§6.2, plan Task 8, D10–D13) ---

PROFILE_PATH = "configs/validation/blocked-motion-eval.yaml"
PROFILE_SCHEMA = "world2.blocked_profile/1"
PROFILE_NAME = "blocked-motion-eval"
SEEDS: dict[str, int] = {"tuning": 0, "evaluation": 20261116}  # D10
SUPPORT_MINIMA: dict[str, int] = {  # D11: the support the evaluation needs, over the complete evaluation arms
    "probe_positives": 200,
    "reverse_positives": 30,
    "probe_goals": 10,
    "reverse_goals": 5,
}
POOLING = "complete_evaluation_arms"
# the keys an eval launch may set on top of the committed stage config: ``world2.kaggle.stage`` injects none
# (``--timeout-s`` / ``--margin-s`` reach only the ``TimeBudget``), so these are the two the stage itself reads
LAUNCH_KEYS = frozenset({"mode", "budget_s"})
PROFILE_KEYS = (
    "schema",
    "name",
    "scene",
    "frozen",
    "config",
    "arms",
    "retire_candidate",
    "posterior_margin",
    "backoff_speed",
    "pooling_population",
    "support_minima",
    "seeds",
    "n_goals",
    "tuning",
    "tuning_episodes_sha256",
    "identity",
    "launch",
    "plan",
)
TUNING_KEYS = ("seed", "n_goals")
IDENTITY_KEYS = ("checkpoint_sha256", "program_sha256", "split_provenance_sha256", "norm_sha256")
LAUNCH_UPSTREAM = ("rollouts", "jepa_features", "jepa_train")
LAUNCH_KEYS_PROFILE = (*LAUNCH_UPSTREAM, "kernel_suffix")
SUFFIX_KEYS = ("suffix", "version")
PLAN_KEYS = (
    "remaining_s",
    "push_timeout_s",
    "budget_timeout_s",
    "bootstrap_s",
    "margin_s",
    "setup_s",
    "s_goal_arm",
    "s_goal_arm_all",
    "n_arms",
    "ppg",
    "rpg",
    "gpos",
    "grev",
    "need",
    "cap",
    "capped",
    "n_goals",
)
PROFILE_HEADER = """\
# Frozen blocked-motion evaluation profile (S2 §6.1/§6.2, S2-R5; plan D10–D13).
#
# Written by code only: `python -m world2.eval.blocked_motion freeze --pull <tuning pull> ...` fills it from a
# tuning run of the stage `blocked_motion` (mode tune) and sets `frozen: true`; never edit a value by hand.
# Until the freeze the committed file is the blank layout (`frozen: false`, every value only freeze can know is
# null); the freeze commit replaces it with the frozen values, and a frozen file is never written again.
# The stage `blocked_motion` in mode eval reads this file and nothing else for its settings: it refuses an
# unfrozen profile, another scene, or a launch that overrides any key but `mode` and `budget_s`, and records
# this file's SHA-256 as `config_sha256`. `n_goals` follows the D13 rule (the `plan` block holds its inputs).
"""


@dataclasses.dataclass(frozen=True)
class BlockedProfile:
    """The profile file: its repository-relative ``path``, the ``sha256`` of its raw bytes and its ``values``."""

    path: str
    sha256: str
    values: dict[str, Any]


def _strict(entry: Any, keys: Sequence[str], where: str) -> dict[str, Any]:
    if not isinstance(entry, dict):
        raise ValueError(f"{where}: expected a mapping, got {type(entry).__name__}")
    unknown, missing = sorted(set(entry) - set(keys), key=str), sorted(set(keys) - set(entry))
    if unknown or missing:
        raise ValueError(f"{where}: unknown keys {unknown}, missing keys {missing}")
    return entry


def blank_profile(scene: str) -> dict[str, Any]:
    """The unfrozen layout for ``scene``: the constants of D10/D11 set, every value only ``freeze`` knows null."""
    return {
        "schema": PROFILE_SCHEMA,
        "name": PROFILE_NAME,
        "scene": scene,
        "frozen": False,
        "config": None,
        "arms": None,
        "retire_candidate": None,
        "posterior_margin": None,
        "backoff_speed": None,
        "pooling_population": POOLING,
        "support_minima": dict(SUPPORT_MINIMA),
        "seeds": dict(SEEDS),
        "n_goals": None,
        "tuning": dict.fromkeys(TUNING_KEYS),
        "tuning_episodes_sha256": None,
        "identity": dict.fromkeys(IDENTITY_KEYS),
        "launch": {**{k: dict.fromkeys(SUFFIX_KEYS) for k in LAUNCH_UPSTREAM}, "kernel_suffix": None},
        "plan": dict.fromkeys(PLAN_KEYS),
    }


def render_profile(values: Mapping[str, Any]) -> bytes:
    """The profile file's bytes: the header comment and ``values`` as YAML in key order."""
    import yaml

    return (PROFILE_HEADER + yaml.safe_dump(_plain(dict(values)), sort_keys=False, width=120)).encode("utf-8")


def _nulls(obj: Any, where: str) -> list[str]:
    if obj is None:
        return [where]
    if isinstance(obj, dict):
        return [n for k, v in obj.items() for n in _nulls(v, f"{where}.{k}" if where else str(k))]
    return []


def _check_frozen(v: dict[str, Any], rel: str) -> None:
    allowed = {"plan.need"}  # infinite when a support input is 0 (D13); written as null
    if v["arms"] is not None and "posterior" not in v["arms"]:
        allowed.add("posterior_margin")  # fix C and the nohead candidate carry no margin
    top = {k: x for k, x in v.items() if k != "config"}
    nulls = [n for n in _nulls(top, "") if n not in allowed]
    if v["config"] is None:
        nulls.insert(0, "config")
    if nulls:
        raise ValueError(f"{rel}: frozen: true but {nulls} are null")
    arms = list(v["arms"])
    if not {"head", "nohead"} <= set(arms) or not set(arms) <= {"head", "nohead", "posterior"}:
        raise ValueError(f"{rel}: arms must hold head and nohead, and at most posterior beside them: {arms}")
    if arms != sorted(set(arms), key=ARM_PRIORITY.__getitem__):
        raise ValueError(f"{rel}: arms must be unique and in priority order: {arms}")
    cand = v["retire_candidate"]
    if cand not in ("posterior", "nohead") or ("posterior" in arms) != (cand == "posterior"):
        raise ValueError(f"{rel}: retire_candidate {cand!r} does not fit arms {arms}")
    n = v["n_goals"]
    if not isinstance(n, int) or n < 20 or n % 20 or n != v["plan"]["n_goals"]:
        raise ValueError(f"{rel}: n_goals {n!r} must be a multiple of 20, at least 20, and equal plan.n_goals")
    cfg = v["config"]
    want = {
        "mode": "eval",
        "arms": arms,
        "seed": SEEDS["evaluation"],
        "n_goals": n,
        "backoff_speed": v["backoff_speed"],
    }
    bad = sorted(k for k, x in want.items() if not isinstance(cfg, dict) or cfg.get(k) != x)
    if bad:
        raise ValueError(f"{rel}: config disagrees with the profile on {bad}")


def _parse_profile(raw: bytes, rel: str) -> dict[str, Any]:
    import yaml

    v = _strict(yaml.safe_load(raw.decode("utf-8")), PROFILE_KEYS, rel)
    if v["schema"] != PROFILE_SCHEMA or v["name"] != PROFILE_NAME:
        raise ValueError(f"{rel}: schema must be {PROFILE_SCHEMA} and name {PROFILE_NAME}")
    if not isinstance(v["frozen"], bool) or not isinstance(v["scene"], str):
        raise ValueError(f"{rel}: frozen must be a boolean and scene a string")
    _strict(v["tuning"], TUNING_KEYS, f"{rel}: tuning")
    _strict(v["identity"], IDENTITY_KEYS, f"{rel}: identity")
    _strict(v["launch"], LAUNCH_KEYS_PROFILE, f"{rel}: launch")
    for k in LAUNCH_UPSTREAM:
        _strict(v["launch"][k], SUFFIX_KEYS, f"{rel}: launch.{k}")
    _strict(v["plan"], PLAN_KEYS, f"{rel}: plan")
    _strict(v["seeds"], tuple(SEEDS), f"{rel}: seeds")
    _strict(v["support_minima"], tuple(SUPPORT_MINIMA), f"{rel}: support_minima")
    if v["seeds"] != SEEDS or v["support_minima"] != SUPPORT_MINIMA or v["pooling_population"] != POOLING:
        raise ValueError(f"{rel}: seeds, support_minima and pooling_population are fixed by D10/D11")
    if v["config"] is not None and not isinstance(v["config"], dict):
        raise ValueError(f"{rel}: config must be a mapping")
    if v["frozen"]:
        _check_frozen(v, rel)
    return v


def load_blocked_profile(repo_root: Path, rel: str = PROFILE_PATH) -> BlockedProfile:
    """The profile at ``repo_root/rel``, checked key by key (an unknown or missing key raises, naming it), with the
    SHA-256 of its raw bytes. A ``frozen: true`` profile with a required value null, or inconsistent, raises."""
    if Path(rel).is_absolute() or ".." in Path(rel).parts:
        raise ValueError(f"profile path must be repository-relative: {rel}")
    raw = (Path(repo_root) / rel).read_bytes()
    return BlockedProfile(rel, hashlib.sha256(raw).hexdigest(), _parse_profile(raw, rel))


def check_profile_overrides(committed: Mapping[str, Any], launched: Mapping[str, Any]) -> list[str]:
    """The dotted keys the eval launch changed against the committed stage config; raises ``ValueError`` naming
    them when any is not a launch key (``LAUNCH_KEYS``): in eval mode every setting comes from the profile."""
    from world2.stages import _changed_keys

    changed = _changed_keys(dict(committed), dict(launched))
    bad = [k for k in changed if k.split(".")[0] not in LAUNCH_KEYS]
    if bad:
        raise ValueError(f"blocked_motion mode eval: the launch overrides {bad}; only {sorted(LAUNCH_KEYS)} may be set")
    return changed


def verify_identity(
    profile: BlockedProfile,
    ckpt_path: Path,
    program_path: Path,
    ds: Any,
    provenance: Mapping[str, Any],
    norm: Mapping[str, Any] | None,
) -> None:
    """S2 §6.2: the inputs are the ones the profile was tuned on. Raises ``ValueError`` naming the failing field:
    ``checkpoint_sha256``, ``program_sha256``, ``split_provenance_sha256``, ``norm_sha256`` (bytes / canonical JSON
    against the profile), ``data_sha256`` (the feature fingerprint ``data_signature(ds.clips, ds.names)`` against
    the provenance), ``train_rollouts`` (held-out membership) and ``normalization`` (training frames only)."""
    from world2.common.io import sha256_bytes, sha256_file
    from world2.jepa.splits import data_signature

    want = profile.values["identity"]
    got = {
        "checkpoint_sha256": sha256_file(Path(ckpt_path)),
        "program_sha256": sha256_file(Path(program_path)),
        "split_provenance_sha256": sha256_bytes(canonical_json(dict(provenance))),
        "norm_sha256": None if norm is None else sha256_bytes(canonical_json(dict(norm))),
    }
    for k in IDENTITY_KEYS:
        if got[k] != want[k]:
            raise ValueError(f"identity: {k} is {got[k]}, the profile has {want[k]}")
    sig = data_signature(ds.clips, ds.names)
    if sig != provenance.get("data_sha256"):
        raise ValueError(
            f"identity: data_sha256 of the features is {sig}, the provenance has {provenance.get('data_sha256')}"
        )
    train, val = list(provenance.get("train_rollouts") or []), list(provenance.get("val_rollouts") or [])
    if not train or not set(train) <= set(ds.names) or set(train) & set(val):
        raise ValueError(
            "identity: train_rollouts must be non-empty, among the features and disjoint from "
            f"val_rollouts (overlap {sorted(set(train) & set(val))})"
        )
    if provenance.get("normalization") != "training_frames" or (norm or {}).get("scope") != "training_frames":
        raise ValueError(
            f"identity: normalization must be training_frames (provenance "
            f"{provenance.get('normalization')!r}, norm scope {(norm or {}).get('scope')!r})"
        )


def plan_n_goals(
    ppg: float,
    rpg: float,
    gpos: float,
    grev: float,
    remaining_s: float,
    s_goal_arm: float,
    n_arms: int,
    bootstrap_s: float,
    margin_s: float,
    setup_s: float,
) -> dict[str, Any]:
    """D13: ``need = max(200/ppg, 30/rpg, 10/gpos, 5/grev)`` (infinite when a denominator is 0),
    ``n_goals = 20*ceil(1.25*need/20)``, capped at ``cap = 20*floor((remaining_s - bootstrap_s - margin_s -
    setup_s) / (s_goal_arm*n_arms) / 20)``; 0 when the cap is under 20. ``need`` is ``None`` when infinite."""
    import math

    m = SUPPORT_MINIMA
    pairs = (
        (m["probe_positives"], ppg),
        (m["reverse_positives"], rpg),
        (m["probe_goals"], gpos),
        (m["reverse_goals"], grev),
    )
    need = max(math.inf if d <= 0 else k / d for k, d in pairs)
    per_goal = float(s_goal_arm) * int(n_arms)
    if per_goal <= 0:
        raise ValueError(f"plan_n_goals: s_goal_arm * n_arms must be positive, got {per_goal}")
    cap = 20 * math.floor((remaining_s - bootstrap_s - margin_s - setup_s) / per_goal / 20)
    cap = max(cap, 0)
    want = math.inf if math.isinf(need) else 20 * math.ceil(1.25 * need / 20)
    n_goals = 0 if cap < 20 else int(min(want, cap))
    return {
        "n_goals": n_goals,
        "need": None if math.isinf(need) else float(need),
        "cap": int(cap),
        "capped": bool(want > cap),
    }


def check_disjoint(tuning: Sequence[Any], evaluation: Sequence[Any]) -> None:
    """Raises ``ValueError`` when an evaluation episode's ``(start, goal_xy)`` equals a tuning one (positions,
    never the goal index). The key is ``planning_eval.episode_key``, the one ``sample_episodes(exclude=...)`` rejects
    on: an evaluation list drawn with ``exclude=episode_keys(tuning)`` passes; this stays the guard that raises."""

    from world2.eval.planning_eval import episode_key, episode_keys

    seen = episode_keys(tuning)
    hit = [int(e.goal) for e in evaluation if e is not None and episode_key(e.start, e.goal_xy) in seen]
    if hit:
        raise ValueError(f"evaluation episodes {hit} repeat a tuning (start, goal): the sets must be disjoint")


# libm last-bit differences (np.arctan2) between platforms move heading / yaw0 by an ulp or two; this is a
# numerical-equality tolerance in radians for comparing a redraw with a pulled file, not a gate threshold
REDRAW_ATOL = 1e-12


def check_redraw(pulled: Sequence[Any], redrawn: Sequence[Any]) -> None:
    """Raises ``ValueError`` unless the episodes redrawn on this machine equal the ``pulled`` rows (the parsed
    ``tuning_episodes.json``): same length, ``None`` only against ``None``, ``goal``, ``start``, ``goal_xy`` and
    ``path`` exactly (as ``episodes_json`` writes them), ``heading`` and ``yaw0`` within ``REDRAW_ATOL``. The
    message names the first episode index and field that differ, with both values."""
    if len(pulled) != len(redrawn):
        raise ValueError(f"the pulled tuning episodes number {len(pulled)}, the redraw {len(redrawn)}")
    for i, (a, e) in enumerate(zip(pulled, redrawn, strict=True)):
        if a is None or e is None:
            if not (a is None and e is None):
                what = "None" if e is None else "an episode"
                raise ValueError(f"episode {i}: pulled {a!r} differs from the redraw ({what})")
            continue
        b = json.loads(episodes_json([e]))[0]
        for k in ("goal", "start", "goal_xy", "path"):
            if a.get(k) != b[k]:
                raise ValueError(f"episode {i}: {k} pulled {a.get(k)!r} differs from redrawn {b[k]!r}")
        for k in ("heading", "yaw0"):
            x = a.get(k)
            if not isinstance(x, (int, float)) or not abs(float(x) - b[k]) <= REDRAW_ATOL:
                raise ValueError(f"episode {i}: {k} pulled {x!r}, redrawn {b[k]!r}, differ by more than {REDRAW_ATOL}")


def _resolve_pull(pull: Path) -> Path:
    if (pull / "eval_result.json").is_file():
        return pull
    found = sorted(pull.rglob("eval_result.json"))
    if len(found) != 1:
        raise ValueError(f"{pull}: expected one eval_result.json, found {len(found)}")
    return found[0].parent


def _verify_hashes(d: Path) -> None:
    from world2.common.io import sha256_file

    hashes = json.loads((d / "artifact_hashes.json").read_text())
    for name, h in sorted(hashes.items()):
        got = sha256_file(d / name) if (d / name).is_file() else None
        if got != h:
            raise ValueError(f"{d / name}: sha256 {got} does not match artifact_hashes.json ({h})")


def _launch(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "rollouts": {"suffix": args.rollouts_suffix, "version": args.rollouts_version},
        "jepa_features": {"suffix": args.features_suffix, "version": args.features_version},
        "jepa_train": {"suffix": args.train_suffix, "version": args.train_version},
        "kernel_suffix": args.kernel_suffix,
    }


# the files of a tuning pull ``freeze`` reads; each must exist (``artifact_hashes.json`` first: it hashes the rest)
FREEZE_INPUTS = ("artifact_hashes.json", "eval_result.json", "trace.npz", "grid.npz", "tuning_episodes.json")


def freeze(
    pull: Path, remaining_s: int, push_timeout_s: float, rel: str, launch: dict[str, Any], repo_root: Path
) -> BlockedProfile:
    """Fill the unfrozen profile at ``repo_root/rel`` from the tuning pull ``pull`` (plan Task 8 ruling 6) and write
    it with ``frozen: true``. Raises ``ValueError`` on every refusal; the file is written only when all pass.
    The pulled ``tuning_episodes.json`` must hash to ``tuning_episodes_sha256``; the episodes redrawn from
    ``grid.npz`` must equal it by value (``check_redraw``: ``heading`` / ``yaw0`` within ``REDRAW_ATOL``, the rest
    exactly), because the byte hash is bound to the platform that drew them; then the evaluation episodes, drawn as
    the stage draws them (the evaluation seed with ``exclude=`` the keys of the redrawn tuning episodes), must be
    disjoint from them (``check_disjoint``)."""
    import numpy as np

    from world2.common.io import sha256_bytes
    from world2.eval.planning_eval import MAX_DIST, MIN_DIST, episode_keys, sample_episodes
    from world2.kaggle.cli import stage_kaggle_config
    from world2.sim.occupancy import OccupancyGrid
    from world2.stages import stage_policy

    prof = load_blocked_profile(repo_root, rel)
    if prof.values["frozen"]:
        raise ValueError(f"{rel} is already frozen; a frozen profile is never overwritten")
    d = _resolve_pull(Path(pull))
    for name in FREEZE_INPUTS:  # a missing file is a refusal with a reason, not a traceback (final review [197])
        if not (d / name).is_file():
            raise ValueError(f"{d}: {name} is missing")
    _verify_hashes(d)
    ev = json.loads((d / "eval_result.json").read_text())
    if ev.get("mode") != "tune":
        raise ValueError(f"{d}: mode is {ev.get('mode')!r}; freeze takes a tuning pull only")
    if ev.get("scene") != prof.values["scene"]:
        raise ValueError(f"{d}: scene {ev.get('scene')!r} is not the profile's {prof.values['scene']!r}")
    cfg = ev.get("config")
    if not isinstance(cfg, dict) or sha256_bytes(canonical_json(cfg)) != ev.get("config_sha256"):
        raise ValueError(f"{d}: config does not hash to config_sha256")
    if int(ev["seed"]) != SEEDS["tuning"]:
        raise ValueError(f"{d}: tuning seed {ev['seed']} is not {SEEDS['tuning']}")
    cand = ev.get("retire_candidate")
    if cand is None:
        raise ValueError(f"{d}: no retire candidate (nohead incomplete on tuning)")
    arms = ["head", "nohead"] + (["posterior"] if cand == "posterior" else [])
    trace = load_trace(d / "trace.npz")["arms"]
    ev_complete = {a["arm"]: bool(a["complete"]) for a in ev["arms"]}
    bad = [a for a in arms if not (ev_complete.get(a) and trace.get(a, {}).get("complete"))]
    if bad:
        raise ValueError(f"{d}: evaluation arms {bad} are incomplete on tuning")
    empty = [a for a in arms if not trace[a]["per_goal"]]
    if empty:  # no mean time per goal to plan with (final review [198])
        raise ValueError(f"{d}: evaluation arms {empty} are complete but hold no goals")
    rows = [r for a in arms for r in trace[a]["per_goal"]]
    tune_n = int(ev["n_goals"])
    sup = support_inputs(rows, tune_n)
    measured = {k: sup.get(k) for k in ("ppg", "rpg", "gpos", "grev")}
    if any(x is None for x in measured.values()):
        raise ValueError(f"{d}: support inputs {sup} not measured")
    ppg, rpg, gpos, grev = (float(measured[k] or 0.0) for k in ("ppg", "rpg", "gpos", "grev"))
    means = [sum(float(r["seconds"]) for r in trace[a]["per_goal"]) / len(trace[a]["per_goal"]) for a in arms]
    timing = ev.get("timing") or {}
    budget_timeout = timing.get("budget_timeout_s")
    if budget_timeout is None or float(budget_timeout) <= 600:
        raise ValueError(f"{d}: timing.budget_timeout_s {budget_timeout!r} must be set and above 600 s")
    bootstrap = float(push_timeout_s) - float(budget_timeout)
    if bootstrap < 0:
        raise ValueError(f"bootstrap_s = push_timeout_s - budget_timeout_s = {bootstrap} is negative")
    margin_s = float(stage_kaggle_config("blocked_motion")["margin_s"])
    setup_s = float(timing["setup_s"])
    plan_in = {
        "ppg": ppg,
        "rpg": rpg,
        "gpos": gpos,
        "grev": grev,
        "remaining_s": float(int(remaining_s)),
        "s_goal_arm": max(means),
        "n_arms": len(arms),
        "bootstrap_s": bootstrap,
        "margin_s": margin_s,
        "setup_s": setup_s,
    }
    out = plan_n_goals(
        ppg,
        rpg,
        gpos,
        grev,
        remaining_s=float(int(remaining_s)),
        s_goal_arm=max(means),
        n_arms=len(arms),
        bootstrap_s=bootstrap,
        margin_s=margin_s,
        setup_s=setup_s,
    )
    if out["n_goals"] == 0:
        raise ValueError(f"n_goals is 0 (cap {out['cap']}): the remaining time does not fit 20 goals")
    n_goals = int(out["n_goals"])

    g = np.load(d / "grid.npz")
    res = float(np.asarray(g["resolution"], np.float64).reshape(-1)[0])  # a 0-d array is saved with shape (1,)
    grid = OccupancyGrid(np.asarray(g["origin"], np.float64), res, np.asarray(g["occupied"], bool))
    yaw_noise = stage_policy(cfg)["yaw_noise"]
    tuning_eps = sample_episodes(grid, tune_n, SEEDS["tuning"], yaw_noise, MIN_DIST, MAX_DIST)
    eps_file = d / "tuning_episodes.json"
    eps_bytes = eps_file.read_bytes() if eps_file.is_file() else None
    if eps_bytes is None or sha256_bytes(eps_bytes) != ev["tuning_episodes_sha256"]:
        got = None if eps_bytes is None else sha256_bytes(eps_bytes)
        raise ValueError(f"{eps_file}: sha256 {got} is not tuning_episodes_sha256 ({ev['tuning_episodes_sha256']})")
    try:
        check_redraw(json.loads(eps_bytes), tuning_eps)
    except ValueError as exc:
        raise ValueError(f"{eps_file}: the pulled tuning episodes differ from the redraw from grid.npz: {exc}") from exc
    eval_eps = sample_episodes(
        grid, n_goals, SEEDS["evaluation"], yaw_noise, MIN_DIST, MAX_DIST, exclude=episode_keys(tuning_eps)
    )
    check_disjoint(tuning_eps, eval_eps)

    speed = float(ev["fix_d"]["backoff_speed_used"])
    margin = ev["fix_b"].get("margin") if cand == "posterior" else None
    if cand == "posterior" and margin is None:
        raise ValueError(f"{d}: candidate posterior without a fix-B margin")
    eval_cfg = {
        **cfg,
        "mode": "eval",
        "budget_s": None,
        "arms": arms,
        "seed": SEEDS["evaluation"],
        "n_goals": n_goals,
        "backoff_speed": speed,
    }
    v = blank_profile(prof.values["scene"])
    v.update(
        frozen=True,
        config=eval_cfg,
        arms=arms,
        retire_candidate=cand,
        posterior_margin=None if margin is None else float(margin),
        backoff_speed=speed,
        n_goals=n_goals,
        tuning={"seed": int(ev["seed"]), "n_goals": tune_n},
        tuning_episodes_sha256=ev["tuning_episodes_sha256"],
        identity={k: ev["identity"][k] for k in IDENTITY_KEYS},
        launch=launch,
        plan={
            **plan_in,
            "push_timeout_s": float(push_timeout_s),
            "budget_timeout_s": float(budget_timeout),
            "s_goal_arm_all": ev.get("s_goal_arm"),
            **out,
        },
    )
    v["plan"] = {k: v["plan"][k] for k in PLAN_KEYS}
    data = render_profile(v)
    text = data.decode("utf-8")
    if str(Path(repo_root).resolve()) in text or str(d.resolve()) in text:
        raise ValueError("the profile would hold a local absolute path")
    _parse_profile(data, rel)  # the frozen checks pass before anything is written
    atomic_write_bytes(Path(repo_root) / rel, data)
    return load_blocked_profile(repo_root, rel)


def print_push_args(src_version: int, rel: str, repo_root: Path) -> str:
    """The ``world2 kaggle push`` arguments of the R2 launch, from the frozen profile; raises when it is not
    frozen."""
    v = load_blocked_profile(repo_root, rel).values
    if not v["frozen"]:
        raise ValueError(f"{rel} is not frozen; run freeze first")
    up = ",".join(f"{k}={v['launch'][k]['suffix']}" for k in LAUNCH_UPSTREAM)
    return (
        f"--stage blocked_motion --scene {v['scene']} --suffix {v['launch']['kernel_suffix']} --upstream-suffix {up}"
        f" --pin world2-src={int(src_version)} --timeout {int(v['plan']['remaining_s'])} -o mode=eval"
    )


# --- the §6.6 decision (S2-R7, plan D11/D12, Task 9) ---

DECISION_SCHEMA = "world2.blocked-decision/1"
DECISION_ADR = "ADR-035"
# D12's six limits, used exactly as written (S2 §6.6); the paired success difference must not be negative
DECISION_LIMITS: dict[str, float] = {
    "probe_recall_min": 0.80,
    "probe_precision_min": 0.80,
    "reverse_recall_min": 0.60,
    "drift_slack_m": 0.02,
    "retire_rate_min": 0.90,
    "retire_drift_max_m": 0.15,
}
PAIRED_SUCCESS_DIFF_MIN = 0
PAIRED_N_BOOT, PAIRED_SEED, PAIRED_MAX_INVALID = 2000, 0, 0.05  # D11: goal clusters, 2000 replicates, seed 0, 5 %
RECOMPUTE_ATOL = 1e-9  # ruling 4: floats recomputed from trace.npz must agree to 1e-9; integers and statuses exactly
DECISION_FILE = "blocked-decision.json"
_MISSING: Any = object()


def _at(obj: Any, *keys: str) -> Any:
    """``obj[k1][k2]…``, or ``_MISSING`` when a level is not a mapping, a key is absent or the value is null."""
    for k in keys:
        if not isinstance(obj, Mapping) or obj.get(k) is None:
            return _MISSING
        obj = obj[k]
    return obj


def _count(v: Any) -> int | None:
    return v if isinstance(v, int) and not isinstance(v, bool) and v >= 0 else None


def _real(v: Any) -> float | None:
    import math

    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        return None
    return float(v)


def _flag(v: Any) -> bool | None:
    return v if isinstance(v, bool) else None


def _ci(v: Any) -> tuple[float, float] | None:
    if not isinstance(v, list) or len(v) != 2:
        return None
    lo, hi = _real(v[0]), _real(v[1])
    return None if lo is None or hi is None else (lo, hi)


def _paired_rows(arms: Any, arm: str) -> dict[int, tuple[int, float]] | None:
    per = _at(arms, arm, "per_goal")
    if not isinstance(per, list):
        return None
    out: dict[int, tuple[int, float]] = {}
    for r in per:
        if not isinstance(r, Mapping):
            return None
        g, s, d = _count(r.get("goal")), r.get("success"), _real(r.get("drift_m"))
        if g is None or g in out or d is None or not isinstance(s, int) or s not in (0, 1):
            return None
        out[g] = (int(s), d)
    return out


def _boot_block(value: float, reps: Any, n_boot: int) -> dict[str, Any]:
    import numpy as np

    valid = np.isfinite(reps)
    n_invalid = int((~valid).sum())
    ci = None
    if n_boot and n_invalid <= PAIRED_MAX_INVALID * n_boot and valid.any():
        ci = [float(np.percentile(reps[valid], 2.5)), float(np.percentile(reps[valid], 97.5))]
    return {"value": value, "ci95": ci, "n_invalid": n_invalid}


def paired_differences(trace: Any, cand: str | None) -> dict[str, Any]:
    """Ruling 7: ``cand`` − ``head`` over the goals both arms ran (matched by ``goal``): the success-count difference
    and the mean drift difference, with 95 % percentile intervals from a goal-cluster bootstrap (``PAIRED_N_BOOT``
    replicates, ``PAIRED_SEED``; one index draw per replicate applied to both arms). A replicate with a non-finite
    value is invalid and counted; an interval is null when more than 5 % are invalid. Both are null without rows."""
    import numpy as np

    out: dict[str, Any] = {
        "arms": [cand, "head"],
        "n_boot": PAIRED_N_BOOT,
        "seed": PAIRED_SEED,
        "n_goals": 0,
        "n_unmatched": None,
        "success_diff": None,
        "drift_diff_m": None,
    }
    arms = trace.get("arms") if isinstance(trace, Mapping) else None
    c = _paired_rows(arms, cand) if cand is not None else None
    h = _paired_rows(arms, "head")
    if c is None or h is None:
        return out
    goals = sorted(set(c) & set(h))
    out["n_unmatched"] = len(set(c) ^ set(h))
    if not goals:
        return out
    ds = np.asarray([c[g][0] - h[g][0] for g in goals], np.float64)
    dd = np.asarray([c[g][1] - h[g][1] for g in goals], np.float64)
    idx = np.random.default_rng(PAIRED_SEED).integers(0, len(goals), (PAIRED_N_BOOT, len(goals)))
    out["n_goals"] = len(goals)
    out["success_diff"] = _boot_block(int(ds.sum()), ds[idx].sum(axis=1), PAIRED_N_BOOT)
    out["drift_diff_m"] = _boot_block(float(dd.mean()), dd[idx].mean(axis=1), PAIRED_N_BOOT)
    return out


def _flags(res: Mapping[str, Any], probe_ok: bool, paired: Mapping[str, Any]) -> list[str]:
    """The limits whose interval lies on the wrong side (lower bound under a "≥" limit, upper bound over a "≤"
    limit). Informative only: flags never change ``exit``. The paired drift interval over the slack is flagged
    ``paired_drift_slack_m`` (its limit is ``DECISION_LIMITS["drift_slack_m"]``, which the keep test reads too)."""
    lim = DECISION_LIMITS
    flags: list[str] = []
    if probe_ok:
        for name, path in (
            ("probe_recall_min", ("probe", "ci95", "recall")),
            ("probe_precision_min", ("probe", "ci95", "precision")),
            ("reverse_recall_min", ("probe", "by_class", "reverse", "ci95", "recall")),
        ):
            ci = _ci(_at(res, *path))
            if ci is not None and ci[0] < lim[name]:
                flags.append(name)
    sd, dd = _ci(_at(paired, "success_diff", "ci95")), _ci(_at(paired, "drift_diff_m", "ci95"))
    if sd is not None and sd[0] < PAIRED_SUCCESS_DIFF_MIN:
        flags.append("paired_success_diff_min")
    if dd is not None and dd[1] > lim["drift_slack_m"]:
        flags.append("paired_drift_slack_m")
    return flags


def decide(
    result: Any,
    trace: Any,
    profile: BlockedProfile,
    astar_success: int | None,
    *,
    problems: Sequence[str] = (),
) -> dict[str, Any]:
    """S2 §6.6 / plan D12 over an ``eval_result.json`` (``result``), its ``load_trace`` rows (``trace``, for the
    paired differences), the frozen ``profile`` and the executed A* success count (``astar_success``, derived from
    the trace by the CLI; ``None`` when the arms disagree). Pure and total: a malformed, absent or null input is named
    in ``missing`` (with ``problems`` appended) and the exit is ``open`` with ``closed: null``; it never raises.

    ``exit`` is ``keep`` / ``retire`` (``closed: true``) or ``open``: ``closed: false`` when every input is there and
    the probe is measured, ``null`` otherwise (the probe pending, or an input missing / incomplete)."""
    lim = DECISION_LIMITS
    res: Mapping[str, Any] = result if isinstance(result, Mapping) else {}
    pv: Mapping[str, Any] = profile.values if isinstance(profile.values, Mapping) else {}
    missing: list[str] = []
    blockers: list[str] = []

    cand = pv.get("retire_candidate")
    if cand not in ("nohead", "posterior"):
        missing.append("profile.retire_candidate")
        cand = None
    named = _at(res, "retire_candidate")
    if named is _MISSING:
        missing.append("retire_candidate")
    elif cand is not None and (not isinstance(named, str) or named != cand):
        missing.append("mismatch:retire_candidate")
    required = ["head", "nohead"] + (["posterior"] if cand == "posterior" else [])

    by_arm: dict[str, Mapping[str, Any]] = {}
    raw = res.get("arms")
    if raw is not None and not isinstance(raw, list):
        missing.append("arms")
    for i, row in enumerate(raw if isinstance(raw, list) else []):
        name = row.get("arm") if isinstance(row, Mapping) else None
        if not isinstance(name, str) or name not in ARMS:
            missing.append(f"arms[{i}]")
        elif name in by_arm:
            missing.append(f"mismatch:arms.{name}")
        else:
            by_arm[name] = row
    n_goals = _count(res.get("n_goals"))
    if not n_goals:
        missing.append("n_goals")
        n_goals = None

    got: dict[str, dict[str, Any]] = {}
    for a in required:
        row = by_arm.get(a)
        if row is None:
            missing.append(f"arms.{a}")
            continue
        v = {
            "complete": _flag(row.get("complete")),
            "success": _count(row.get("success")),
            "mean_drift_m": _real(row.get("mean_drift_m")),
        }
        missing.extend(f"arms.{a}.{k}" for k, x in v.items() if x is None)
        if v["complete"] is False:
            blockers.append(f"arms.{a}.complete:false")
        got[a] = v
    astar = _count(astar_success)
    if astar is None:
        missing.append("astar")
    identity_ok = _flag(res.get("identity_ok"))
    if identity_ok is None:
        missing.append("identity_ok")
    elif not identity_ok:
        blockers.append("identity_ok:false")
    config_sha = res.get("config_sha256")
    if not isinstance(config_sha, str):
        missing.append("config_sha256")
    elif config_sha != profile.sha256:
        blockers.append("config_sha256:differs")
    status, rev_status = _at(res, "probe", "status"), _at(res, "probe", "by_class", "reverse", "status")
    if not isinstance(status, str):
        missing.append("probe.status")
    if not isinstance(rev_status, str):
        missing.append("probe.by_class.reverse.status")
    probe_ok = isinstance(status, str) and isinstance(rev_status, str) and status == rev_status == "measured"
    recall = precision = rev_recall = None
    if probe_ok:  # the metrics are read only under a measured probe
        recall = _real(_at(res, "probe", "recall"))
        precision = _real(_at(res, "probe", "precision"))
        rev_recall = _real(_at(res, "probe", "by_class", "reverse", "recall"))
        for k, x in (
            ("probe.recall", recall),
            ("probe.precision", precision),
            ("probe.by_class.reverse.recall", rev_recall),
        ):
            if x is None:
                missing.append(k)
    missing.extend(str(p) for p in problems)

    complete_all = not missing and not blockers
    rule: dict[str, Any] = {"complete_all": complete_all, "keep": None, "retire_ok": None, "paired_ok": None}
    rule["retire"] = None
    exit_, closed = "open", None
    if complete_all and cand is not None and n_goals is not None and astar is not None:
        s = {a: got[a]["success"] for a in required}
        d = {a: got[a]["mean_drift_m"] for a in required}
        keep = bool(
            probe_ok
            and recall is not None
            and precision is not None
            and rev_recall is not None
            and recall >= lim["probe_recall_min"]
            and precision >= lim["probe_precision_min"]
            and rev_recall >= lim["reverse_recall_min"]
            and s["head"] >= s["nohead"]
            and d["head"] <= d["nohead"] + lim["drift_slack_m"]
        )
        retire_ok = bool(
            s[cand] / n_goals >= lim["retire_rate_min"] and s[cand] >= astar and d[cand] <= lim["retire_drift_max_m"]
        )
        paired_ok = bool(s[cand] - s["head"] >= PAIRED_SUCCESS_DIFF_MIN and d[cand] <= d["head"] + lim["drift_slack_m"])
        retire = not keep and retire_ok and paired_ok
        rule.update(keep=keep, retire_ok=retire_ok, paired_ok=paired_ok, retire=retire)
        if keep:
            exit_, closed = "keep", True
        elif retire:
            exit_, closed = "retire", True
        else:
            closed = False if probe_ok else None
    rule["blockers"] = blockers

    arms_out: dict[str, Any] = {}
    for a in required + (["posterior"] if "posterior" in by_arm and "posterior" not in required else []):
        row = by_arm.get(a, {})
        arms_out[a] = {
            "complete": _flag(row.get("complete")),
            "success": _count(row.get("success")),
            "n_goals": _count(row.get("n_goals_done")),
            "success_rate": _real(row.get("success_rate")),
            "mean_drift_m": _real(row.get("mean_drift_m")),
            "astar_success": _count(row.get("astar_success")),
        }
    paired = paired_differences(trace, cand)
    minima = pv.get("support_minima")
    probe = res.get("probe")
    scene = res.get("scene")
    out: dict[str, Any] = {
        "schema": DECISION_SCHEMA,
        "adr": DECISION_ADR,
        "scene": scene if isinstance(scene, str) else None,
        "profile": {"path": profile.path, "sha256": profile.sha256},
        "config_sha256": profile.sha256,
        "retire_candidate": cand,
        "exit": exit_,
        "closed": closed,
        "missing": missing,
        "probe_ok": probe_ok,
        "rule": rule,
        "arms": arms_out,
        "astar": astar,
        "probe": dict(probe) if isinstance(probe, Mapping) else None,
        "paired": paired,
        "flags": _flags(res, probe_ok, paired),
        "limits": {
            **DECISION_LIMITS,
            "paired_success_diff_min": PAIRED_SUCCESS_DIFF_MIN,
            "support_minima": dict(minima) if isinstance(minima, Mapping) else dict(SUPPORT_MINIMA),
        },
        "inputs_sha256": {},
    }
    try:
        return json_safe(out)  # type: ignore[no-any-return]
    except (TypeError, ValueError):  # an input value JSON cannot hold: drop the copied probe block, open the exit
        out["probe"] = None
        # the rule block in its null form: no computed value may contradict the open exit
        out["rule"] = {"complete_all": False, **dict.fromkeys(("keep", "retire_ok", "paired_ok", "retire"))}
        out["rule"]["blockers"] = blockers
        out["limits"] = {**DECISION_LIMITS, "paired_success_diff_min": PAIRED_SUCCESS_DIFF_MIN}
        out["limits"].update(support_minima=dict(SUPPORT_MINIMA))
        missing.append("probe")
        out.update(exit="open", closed=None)
        return json_safe(out)  # type: ignore[no-any-return]


def _diff(remote: Any, local: Any, path: str) -> list[str]:
    """The dotted paths where ``remote`` (eval_result.json) and ``local`` (recomputed) differ: integers, strings,
    booleans and nulls exactly, floats within ``RECOMPUTE_ATOL``."""
    if isinstance(remote, Mapping) and isinstance(local, Mapping):
        return [
            p
            for k in sorted(set(remote) | set(local), key=str)
            for p in _diff(remote.get(k), local.get(k), f"{path}.{k}")
        ]
    if isinstance(remote, list) and isinstance(local, list):
        if len(remote) != len(local):
            return [path]
        return [p for i, (x, y) in enumerate(zip(remote, local, strict=True)) for p in _diff(x, y, f"{path}[{i}]")]
    num = (int, float)
    if (
        isinstance(remote, num)
        and isinstance(local, num)
        and not isinstance(remote, bool)
        and not isinstance(local, bool)
    ):
        if isinstance(remote, int) and isinstance(local, int):
            return [] if remote == local else [path]
        return [] if abs(float(remote) - float(local)) <= RECOMPUTE_ATOL else [path]
    return [] if type(remote) is type(local) and remote == local else [path]


def _recompute(
    ev: Mapping[str, Any], trace: Mapping[str, Any], profile: BlockedProfile
) -> tuple[list[str], dict[str, Any] | None, int | None]:
    """Ruling 4: the arm summaries and the probe recomputed from ``trace.npz`` and compared with ``eval_result.json``
    (``mismatch:<field>`` per difference), the recomputed probe block, and the A* success count (ruling 2)."""
    from world2.eval.reliability import probe_metrics

    problems: list[str] = []
    t_arms = trace.get("arms", {})
    remote = {r.get("arm"): r for r in ev.get("arms") or [] if isinstance(r, Mapping)}
    for a in sorted(set(remote) | set(t_arms), key=str):
        if a not in remote or a not in t_arms:
            problems.append(f"mismatch:arms.{a}")
            continue
        local = {"complete": bool(t_arms[a]["complete"]), **arm_summary(t_arms[a]["per_goal"])}
        problems.extend(f"mismatch:{p[1:]}" for p in _diff({k: remote[a].get(k) for k in local}, local, f".arms.{a}"))
    pv = profile.values
    minima = pv.get("support_minima") or SUPPORT_MINIMA
    # pooled as the stage pools them (``stages.py``: every complete arm of the run, in ``ARM_PRIORITY`` order)
    pooled_arms = sorted((a for a in t_arms if a in ARMS and t_arms[a]["complete"]), key=ARM_PRIORITY.__getitem__)
    rows = [r for a in pooled_arms for r in t_arms[a]["per_goal"]]
    probe: dict[str, Any] | None = None
    try:
        probe = json_safe(
            probe_metrics(
                rows,
                min_pos=int(minima["probe_positives"]),
                min_goals=int(minima["probe_goals"]),
                min_rev_pos=int(minima["reverse_positives"]),
                min_rev_goals=int(minima["reverse_goals"]),
            )
        )
    except (KeyError, TypeError, ValueError):
        problems.append("mismatch:probe")
    if probe is not None:
        problems.extend(f"mismatch:{p[1:]}" for p in _diff(ev.get("probe"), probe, ".probe"))
    cand = pv.get("retire_candidate")
    need = ["head", "nohead"] + ([cand] if cand == "posterior" else [])
    counts = {arm_summary(t_arms[a]["per_goal"])["astar_success"] for a in need if a in t_arms}
    astar = counts.pop() if len(counts) == 1 and all(a in t_arms for a in need) else None
    return problems, probe, astar


def decide_pull(pull: Path, rel: str, dest: Path, repo_root: Path) -> dict[str, Any]:
    """The ``decide`` CLI: hash-check the pulled ``blocked_motion`` eval output ``pull``, recompute it from
    ``trace.npz``, run ``decide`` and write ``dest/blocked-decision.json`` (canonical JSON, atomic). Refuses
    (``ValueError``) an existing ``dest`` or an unreadable profile; every problem with the pull is written into the
    decision instead (``file:<name>``, ``hash:<name>``, ``mismatch:<field>``)."""
    from world2.common.io import sha256_file

    dest = Path(dest)
    if dest.exists():
        raise ValueError(f"{dest} exists; decisions are never overwritten")
    try:
        profile = load_blocked_profile(repo_root, rel)
    except OSError as e:
        raise ValueError(f"cannot read the profile {rel}: {e}") from e
    pull = Path(pull)
    problems: list[str] = []
    try:
        d = _resolve_pull(pull)
    except ValueError:
        d = pull
    read: dict[str, str] = {}

    def _read(name: str) -> bytes | None:
        p = d / name
        if not p.is_file():
            return None
        read[name] = sha256_file(p)
        return p.read_bytes()

    hashes: Any = None
    raw_h = _read("artifact_hashes.json")
    try:
        hashes = json.loads(raw_h) if raw_h is not None else None
    except ValueError:
        hashes = None
    if not isinstance(hashes, dict):
        problems.append("file:artifact_hashes.json")
        hashes = None
    ev: Any = None
    raw_ev = _read("eval_result.json")
    try:
        ev = json.loads(raw_ev) if raw_ev is not None else None
    except ValueError:
        ev = None
    if not isinstance(ev, dict):
        problems.append("file:eval_result.json")
        ev = {}
    trace: dict[str, Any] = {}
    if _read("trace.npz") is None:
        problems.append("file:trace.npz")
    else:
        try:
            trace = load_trace(d / "trace.npz")
        except Exception:  # any unreadable trace is named in the decision, never a traceback
            problems.append("file:trace.npz")
    if hashes is not None:
        for name in ("eval_result.json", "trace.npz"):
            if name not in hashes and name in read:
                problems.append(f"hash:{name}")
        for name, h in sorted(hashes.items(), key=lambda kv: str(kv[0])):
            ok_name = isinstance(name, str) and name == Path(name).name and name not in ("", ".", "..")
            if not ok_name:
                problems.append("hash:artifact_hashes.json")
                continue
            got = read.get(name) or (sha256_file(d / name) if (d / name).is_file() else None)
            if got != h:
                problems.append(f"hash:{name}")
    probe: dict[str, Any] | None = None
    astar: int | None = None
    if ev and trace:
        found, probe, astar = _recompute(ev, trace, profile)
        problems.extend(found)
    if probe is not None:
        ev = {**ev, "probe": probe}
    decision = decide(ev, trace, profile, astar, problems=list(dict.fromkeys(problems)))
    decision["inputs_sha256"] = dict(sorted(read.items()))
    data = canonical_json(decision)
    text = data.decode("utf-8")
    for local in {str(Path(repo_root).resolve()), str(pull.resolve()), str(dest.resolve()), str(Path.home())}:
        if local in text:
            raise ValueError("the decision would hold a local absolute path")
    dest.mkdir(parents=True)
    atomic_write_bytes(dest / DECISION_FILE, data)
    return decision


def retire_patch(profile: BlockedProfile, stage_cfg: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """The dotted ``jepa_plan_eval`` keys that install the frozen retire candidate as the default policy (finding 2):
    ``cem.blocked_weight`` and ``blocked_correction`` from ``ARMS``, ``posterior_margin`` under the posterior arm and
    ``backoff_speed`` when the profile's differs; only keys whose value changes. Checked with ``default_policy_arm``;
    raises ``ValueError`` on an unfrozen profile or when the patched config would not resolve to the candidate."""
    from world2.stages import load_stage_config

    v = profile.values
    if not v.get("frozen"):
        raise ValueError(f"{profile.path} is not frozen; run freeze first")
    cand = str(v["retire_candidate"])
    cfg = dict(stage_cfg) if stage_cfg is not None else load_stage_config("jepa_plan_eval", str(v["scene"]))
    want: dict[str, Any] = {
        "cem.blocked_weight": float(ARMS[cand]["blocked_weight"]),
        "blocked_correction": ARMS[cand]["blocked_correction"],
        "backoff_speed": float(v["backoff_speed"]),
    }
    if cand == "posterior":
        want["posterior_margin"] = float(v["posterior_margin"])
    patch: dict[str, Any] = {}
    patched = json.loads(json.dumps(_plain(cfg)))
    for key, value in want.items():
        node = patched
        *parents, last = key.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        if node.get(last) != value:
            patch[key] = value
            node[last] = value
    got = default_policy_arm(patched, v)
    if got != cand:
        raise ValueError(f"the patched config resolves to {got}, not the candidate {cand}")
    return patch


# --- the S2 ledger (plan §Budget): every launch charged against the 4.0 h session-wall ceiling ---

S2_CEILING_WALL_H = 4.0
LEDGER_STARTUP_H = 0.05  # charged on top of every launch: session start-up before the stage clock
LEDGER_MIN_REMAINING_H = 0.2  # the run template gives a stage at least 600 s
LEDGER_GPUS = 2  # a T4 x2 session: allocated hours = wall hours x 2
LEDGER_DIR = "out/s2/ledger"
_LOG_LINE = r"\[run\] stage exit code (-?\d+) after (\d+)s"
_KERNEL_RE = r"^[A-Za-z0-9][A-Za-z0-9._-]*$"
_TABLE_HEADER = (
    "| kernel | version | charged | session s | GPUs | wall h | allocated h | running total wall h | remaining wall h |"
)


def _utcnow() -> Any:
    from datetime import UTC, datetime

    return datetime.now(UTC)


def _hs(h: float) -> int:
    return round(h * 3600)


def _slug(kernel: str) -> str:
    import re

    slug = str(kernel).rstrip("/").split("/")[-1]
    if not re.match(_KERNEL_RE, slug):
        raise ValueError(f"kernel {kernel!r}: expected a Kaggle kernel slug")
    return slug


def _ledger_events(ledger: Path) -> list[tuple[str, dict[str, Any]]]:
    if not Path(ledger).is_dir():
        return []
    out = []
    for p in sorted(Path(ledger).glob("*.json")):
        ev = json.loads(p.read_text())
        if not isinstance(ev, dict) or ev.get("event") not in ("push", "settle"):
            raise ValueError(f"{p.name}: not a ledger event")
        out.append((p.name, ev))
    return out


def ledger_table(ledger: Path) -> list[dict[str, Any]]:
    """One row per push in file order: what it is charged (``session`` = the parsed stage seconds + the start-up,
    ``reserve`` = its timeout + the start-up while unsettled or without the log line) in whole seconds
    (``charged_s``), wall and allocated hours, and the running total and the remaining wall hours against
    ``S2_CEILING_WALL_H``. Failed launches and retries count like any other. The version is the settle's (a push
    may not know it), else the push's."""
    events = _ledger_events(ledger)
    settles = {ev["push"]: ev for _, ev in events if ev["event"] == "settle"}
    rows: list[dict[str, Any]] = []
    total_s = 0
    for name, ev in events:
        if ev["event"] != "push":
            continue
        st = settles.get(name)
        session_s = st["session_s"] if st is not None and st["charged"] == "session" else None
        charged_s = int(session_s) if session_s is not None else int(ev["reserve_s"])
        total_s += charged_s
        rows.append(
            {
                "push": name,
                "kernel": ev["kernel"],
                "version": st["version"] if st is not None else ev.get("version"),
                "charged": "session" if session_s is not None else "reserve",
                "charged_s": charged_s,
                "session_s": session_s,
                "gpus": LEDGER_GPUS,
                "wall_h": charged_s / 3600,
                "allocated_h": charged_s * LEDGER_GPUS / 3600,
                "running_total_wall_h": total_s / 3600,
                "remaining_wall_h": (_hs(S2_CEILING_WALL_H) - total_s) / 3600,
            }
        )
    return rows


def _write_event(ledger: Path, kind: str, slug: str, event: dict[str, Any], now: Any) -> Path:
    """Create ``<UTC stamp>-<kind>-<slug>.json`` exclusively (``FileExistsError`` when it exists); never rewritten."""
    import os
    import tempfile
    from datetime import UTC

    t = (now or _utcnow)().astimezone(UTC)
    event = {**event, "at": t.strftime("%Y-%m-%dT%H:%M:%SZ")}
    ledger = Path(ledger)
    ledger.mkdir(parents=True, exist_ok=True)
    path = ledger / f"{t.strftime('%Y%m%dT%H%M%SZ')}-{kind}-{slug}.json"
    fd, tmp = tempfile.mkstemp(dir=ledger, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(json.dumps(event, sort_keys=True, indent=1).encode("utf-8") + b"\n")
        os.link(tmp, path)  # atomic and exclusive: raises FileExistsError, never replaces
    finally:
        os.unlink(tmp)
    return path


def ledger_push(
    ledger: Path, kernel: str, timeout_s: int, estimate_h: float, *, version: int | None = None, now: Any = None
) -> dict[str, Any]:
    """Record a launch before it is pushed and charge its reserve (``timeout_s`` + the start-up). Refuses
    (``ValueError``, nothing written) when less than ``LEDGER_MIN_REMAINING_H`` remains, when ``timeout_s`` exceeds
    floor((ceiling − used − start-up) · 3600), or when ``estimate_h`` does not fit the remaining hours."""
    import math

    slug = _slug(kernel)
    if isinstance(timeout_s, bool) or not isinstance(timeout_s, int) or timeout_s <= 0:
        raise ValueError(f"timeout {timeout_s!r} must be a positive whole number of seconds")
    if not math.isfinite(estimate_h) or estimate_h <= 0:
        raise ValueError(f"estimate {estimate_h!r} h must be positive")
    used_s = sum(int(r["charged_s"]) for r in ledger_table(ledger))
    remaining_s = _hs(S2_CEILING_WALL_H) - used_s
    if remaining_s < _hs(LEDGER_MIN_REMAINING_H):
        raise ValueError(
            f"{remaining_s / 3600:.4f} h remain of {S2_CEILING_WALL_H} h, under {LEDGER_MIN_REMAINING_H} h"
        )
    cap_s = remaining_s - _hs(LEDGER_STARTUP_H)
    if timeout_s > cap_s:
        raise ValueError(f"timeout {timeout_s} s exceeds the {cap_s} s left after the start-up reserve")
    if estimate_h * 3600 > remaining_s:
        raise ValueError(f"estimate {estimate_h} h does not fit the {remaining_s / 3600:.4f} h that remain")
    event = {
        "event": "push",
        "kernel": slug,
        "version": version,
        "timeout_s": timeout_s,
        "estimate_h": float(estimate_h),
        "reserve_s": timeout_s + _hs(LEDGER_STARTUP_H),
    }
    _write_event(ledger, "push", slug, event, now)
    return event


def _parse_log(path: Path) -> tuple[int, int] | None:
    import re

    if not path.is_file():
        return None
    text = path.read_text(errors="replace")
    try:
        rows = json.loads(text)
        if isinstance(rows, list):
            text = "".join(str(r.get("data", "")) for r in rows if isinstance(r, dict))
    except ValueError:
        pass
    found = re.findall(_LOG_LINE, text)
    return (int(found[-1][0]), int(found[-1][1])) if found else None


def ledger_settle(ledger: Path, kernel: str, version: int, pull: Path, *, now: Any = None) -> dict[str, Any]:
    """Settle the latest unsettled push of ``kernel`` from its pulled log ``pull/<kernel>.log``: the stage seconds of
    ``[run] stage exit code <rc> after <N>s`` + the start-up (``charged: session``), or the full reserve
    (``charged: reserve``) when the log or the line is absent. Refuses when the kernel has no unsettled push, or
    when that push named another version than ``version``; a push without a version gets it here (the settle
    records both, ``version`` and the push's ``push_version``)."""
    from world2.common.io import sha256_file

    slug = _slug(kernel)
    events = _ledger_events(ledger)
    settled = {ev["push"] for _, ev in events if ev["event"] == "settle"}
    open_pushes = [n for n, ev in events if ev["event"] == "push" and ev["kernel"] == slug and n not in settled]
    if not open_pushes:
        raise ValueError(f"{slug} has no unsettled push in the ledger")
    push = dict(events)[open_pushes[-1]]
    push_version = push.get("version")
    if push_version is not None and int(push_version) != int(version):
        raise ValueError(f"{slug}: settle names version {int(version)}, its push version {int(push_version)}")
    log = Path(pull) / f"{slug}.log"
    parsed = _parse_log(log)
    event = {
        "event": "settle",
        "kernel": slug,
        "version": int(version),
        "push_version": push_version,
        "push": open_pushes[-1],
        "session_s": parsed[1] + _hs(LEDGER_STARTUP_H) if parsed else None,
        "exit_code": parsed[0] if parsed else None,
        "charged": "session" if parsed else "reserve",
        "log_sha256": sha256_file(log) if log.is_file() else None,
    }
    _write_event(ledger, "settle", slug, event, now)
    return event


def ledger_markdown(rows: Sequence[Mapping[str, Any]]) -> str:
    """The ledger table (plan §Budget columns)."""
    lines = [_TABLE_HEADER, "|" + "---|" * 9]
    for r in rows:
        v = "-" if r["version"] is None else str(r["version"])
        s = "-" if r["session_s"] is None else str(r["session_s"])
        lines.append(
            f"| {r['kernel']} | {v} | {r['charged']} | {s} | {r['gpus']} | {r['wall_h']:.4f} | {r['allocated_h']:.4f}"
            f" | {r['running_total_wall_h']:.4f} | {r['remaining_wall_h']:.4f} |"
        )
    return "\n".join(lines)


def _run_config(trace: Path) -> dict[str, Any]:
    from world2.stages import STAGE_POLICY_DEFAULTS

    man = trace.parent / "manifest.json"
    cfg = json.loads(man.read_text()).get("config", {}) if man.exists() else {}
    defaults = {"yaw_noise": STAGE_POLICY_DEFAULTS["yaw_noise"], **DEFAULTS}
    return {k: (cfg.get(k) if cfg.get(k) is not None else v) for k, v in defaults.items()}


def replay_episodes(proxy: Path, seed: int, n_goals: int, cfg: dict[str, Any]) -> list[Any]:
    """The episodes ``jepa_plan_eval`` draws on the proxy at ``proxy`` (the stage's grid: coverage
    mask from the splats when ``coverage_mask``)."""
    from world2.eval.planning_eval import MAX_DIST, MIN_DIST, planning_grid, sample_episodes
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


def _run_seed(trace: Path) -> int:
    """The run's own seed: ``config.seed`` of the ``manifest.json`` next to the trace, else the stage's 0."""
    man = trace.parent / "manifest.json"
    seed = json.loads(man.read_text()).get("config", {}).get("seed") if man.exists() else None
    return 0 if seed is None else int(seed)


def replay_check(trace: Path, sha256: str, seed: int | None, n_goals: int, proxy: Path) -> int:
    """Exit status 0 / 1 / 2 (module docstring). ``seed`` ``None`` replays with the run's own seed (``_run_seed``).
    The "N / M" line counts the goals any block recorded or the replay draws; a goal matches when no block
    disagrees on it (S2 final review [65], [66])."""
    import re

    digest = hashlib.sha256(trace.read_bytes()).hexdigest()
    if digest != sha256.lower():
        print(f"sha256 mismatch: {trace} is {digest}, expected {sha256}")
        return 2
    metrics = json.loads(trace.read_text())
    cfg = _run_config(trace)
    if seed is None:
        seed = _run_seed(trace)
    episodes = replay_episodes(proxy, seed, n_goals, cfg)
    problems = compare(metrics, episodes)
    goals = {e.goal for e in episodes if e is not None}
    for k, block in metrics.items():
        if (k == "planning" or k.startswith("planning_")) and isinstance(block, dict):
            goals |= {int(g["goal"]) for g in block.get("per_goal", [])}
    bad = {int(m.group(1)) for p in problems if (m := re.match(r"^\S+ goal (-?\d+):", p))}
    for p in problems:
        print(p)
    print(f"replay-check: {len(goals - bad)} / {len(goals)} goals match (seed {seed}, n_goals {n_goals}, {cfg})")
    for e in episodes[:1]:
        if e is not None:
            print(
                f"goal {e.goal}: start {_r3(e.start)}, goal_xy {_r3(e.goal_xy)}, yaw_off {round(e.yaw0 - e.heading, 3)}"
            )
    return 1 if problems else 0


def main(argv: Sequence[str] | None = None) -> int:
    from world2.common import paths

    ap = argparse.ArgumentParser(prog="python -m world2.eval.blocked_motion", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    rc = sub.add_parser("replay-check", help="re-draw a recorded plan-eval run's episodes and compare")
    rc.add_argument("--trace", type=Path, required=True, help="the run's jepa_plan_eval metrics.json")
    rc.add_argument("--sha256", required=True, help="expected sha256 of the trace file")
    rc.add_argument("--seed", type=int, default=None, help="default: the run's manifest config.seed, else 0")
    rc.add_argument("--n-goals", type=int, default=20)
    rc.add_argument(
        "--proxy",
        type=Path,
        required=True,
        help="the proxy artifact dir the run planned on",
    )
    fz = sub.add_parser("freeze", help="fill the unfrozen evaluation profile from a tuning pull (D10-D13)")
    fz.add_argument("--pull", type=Path, required=True, help="the pulled blocked_motion tuning output")
    fz.add_argument("--remaining-s", type=int, required=True, help="the push timeout the R2 launch will use")
    fz.add_argument("--push-timeout-s", type=float, required=True, help="the push timeout the tuning run had")
    fz.add_argument("--profile", default=PROFILE_PATH, help="repository-relative profile path")
    for up, flag in (("rollouts", "rollouts"), ("jepa_features", "features"), ("jepa_train", "train")):
        fz.add_argument(f"--{flag}-suffix", required=True, help=f"kernel suffix of the mounted {up} output")
        fz.add_argument(f"--{flag}-version", type=int, required=True, help=f"version of the mounted {up} output")
    fz.add_argument("--kernel-suffix", required=True, help="suffix of the R2 eval kernel")
    pp = sub.add_parser("print-push-args", help="the world2 kaggle push arguments of the R2 launch")
    pp.add_argument("--src-version", type=int, required=True, help="the world2-src dataset version to pin")
    pp.add_argument("--profile", default=PROFILE_PATH, help="repository-relative profile path")
    dc = sub.add_parser("decide", help="the S2 §6.6 decision from a pulled blocked_motion eval output")
    dc.add_argument("--pull", type=Path, required=True, help="the pulled blocked_motion eval output")
    dc.add_argument("--profile", default=PROFILE_PATH, help="repository-relative profile path")
    dc.add_argument("--dest", type=Path, required=True, help="new directory for blocked-decision.json")
    rp = sub.add_parser("print-retire-patch", help="the jepa_plan_eval keys that install the retire candidate")
    rp.add_argument("--profile", default=PROFILE_PATH, help="repository-relative profile path")
    lg = sub.add_parser("ledger", help="the S2 GPU ledger against the 4.0 h session-wall ceiling")
    lg.add_argument("--dir", type=Path, default=None, help=f"ledger directory (default <repo>/{LEDGER_DIR})")
    lsub = lg.add_subparsers(dest="ledger_cmd", required=True)
    lp = lsub.add_parser("push", help="record a launch before pushing it (refused over budget)")
    lp.add_argument("--kernel", required=True)
    lp.add_argument("--timeout", type=int, required=True, help="the push timeout in seconds")
    lp.add_argument("--estimate-h", type=float, required=True, help="the estimated session wall hours")
    lp.add_argument("--version", type=int, default=None)
    ls = lsub.add_parser("settle", help="settle the latest unsettled push of a kernel from its pulled log")
    ls.add_argument("--kernel", required=True)
    ls.add_argument("--version", type=int, required=True)
    ls.add_argument("--pull", type=Path, required=True, help="the pulled output holding <kernel>.log")
    lsub.add_parser("show", help="print the ledger table")
    a = ap.parse_args(argv)
    if a.cmd == "replay-check":
        return replay_check(a.trace, a.sha256, a.seed, a.n_goals, a.proxy)
    try:
        if a.cmd == "freeze":
            prof = freeze(a.pull, a.remaining_s, a.push_timeout_s, a.profile, _launch(a), paths.repo_root())
            v = prof.values
            print(f"froze {prof.path}: n_goals {v['n_goals']}, arms {v['arms']}, candidate {v['retire_candidate']}")
            print(f"sha256 {prof.sha256}")
            return 0
        if a.cmd == "decide":
            d = decide_pull(a.pull, a.profile, a.dest, paths.repo_root())
            print(f"exit {d['exit']}")
            print(f"closed {json.dumps(d['closed'])}")
            return 0
        if a.cmd == "print-retire-patch":
            print(json.dumps(retire_patch(load_blocked_profile(paths.repo_root(), a.profile)), sort_keys=True))
            return 0
        if a.cmd == "ledger":
            led = a.dir if a.dir is not None else paths.repo_root() / LEDGER_DIR
            if a.ledger_cmd == "push":
                ev = ledger_push(led, a.kernel, a.timeout, a.estimate_h, version=a.version)
                print(f"recorded push {ev['kernel']}: reserve {ev['reserve_s']} s")
            elif a.ledger_cmd == "settle":
                ev = ledger_settle(led, a.kernel, a.version, a.pull)
                print(f"settled {ev['kernel']} v{ev['version']}: {ev['charged']} {ev['session_s']}")
            else:
                print(ledger_markdown(ledger_table(led)))
            return 0
        print(print_push_args(a.src_version, a.profile, paths.repo_root()))
        return 0
    except FileExistsError as e:
        print(f"{a.cmd}: refused: {e}")
        return 2
    except ValueError as e:
        print(f"{a.cmd}: refused: {e}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
