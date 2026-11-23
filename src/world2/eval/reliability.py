"""Post-run diagnostics; these reports never change planner decisions or thresholds."""

from __future__ import annotations

import json
from typing import Any

import numpy as np

from world2.jepa.train import binary_scores


def _scores(prob: np.ndarray, truth: np.ndarray, threshold: float) -> dict[str, Any]:
    y = np.asarray(truth, bool)
    pred = prob > threshold
    result = binary_scores(prob, y, threshold)
    out: dict[str, Any] = {k: v if np.isfinite(v) else None for k, v in result.items()}
    out.update(
        tp=int((pred & y).sum()), fp=int((pred & ~y).sum()), fn=int((~pred & y).sum()), tn=int((~pred & ~y).sum())
    )
    if not y.any():
        out["recall"] = None
    if not pred.any():
        out["precision"] = None
    return out


def blocked_diagnostics(planning: dict[str, Any], threshold: float = 0.5) -> dict[str, Any]:
    """Score saved executed-action traces, keeping partial blocks separate from majority labels.

    Legacy traces may be rounded to three decimals. Their diagnostics cannot recover the
    lost precision, and the caller must record whether the source contains raw probabilities.
    """
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("threshold must be in [0, 1]")
    rows = planning["per_goal"]
    if planning.get("blocked_head_available") is False:
        if any(row["blocked_pred_trace"] or row["blocked_true_trace"] for row in rows):
            raise ValueError("Unavailable head has unexpected blocked traces")
        return {
            "available": False,
            "reason": "checkpoint has no blocked head",
            "majority": None,
            "executed_actions": sum(len(row["action_trace"]) for row in rows),
        }
    probabilities, labels = [], []
    for row in rows:
        p = np.asarray(row["blocked_pred_trace"], dtype=np.float64)
        t = np.asarray(row["blocked_true_trace"], dtype=np.float64)
        instrumented = planning.get("blocked_head_available") is True or "action_trace" in row or "context_trace" in row
        if instrumented and (
            "action_trace" not in row
            or "context_trace" not in row
            or len(p) != len(row["action_trace"])
            or len(p) != len(row["context_trace"])
        ):
            raise ValueError("blocked trace coverage differs from executed action/context coverage")
        if p.ndim != 1 or t.shape != p.shape:
            raise ValueError("blocked trace lengths or dimensions differ")
        if not np.isfinite(p).all() or not np.isfinite(t).all() or ((p < 0) | (p > 1) | (t < 0) | (t > 1)).any():
            raise ValueError("blocked traces must be finite fractions in [0, 1]")
        probabilities.extend(p.tolist())
        labels.extend(t.tolist())
    prob, truth = np.asarray(probabilities), np.asarray(labels)
    positive = prob[truth > 0.5]
    return {
        "available": bool(len(prob)),
        "coverage_verified": bool(rows) and all("action_trace" in row and "context_trace" in row for row in rows),
        "n": len(prob),
        "threshold": threshold,
        "majority_label": "fraction > 0.5",
        "majority": _scores(prob, truth > 0.5, threshold),
        "any_blocked": _scores(prob, truth > 0, threshold),
        "partial_steps": int(((truth > 0) & (truth < 1)).sum()),
        "positive_probability": (
            {"min": float(positive.min()), "median": float(np.median(positive)), "max": float(positive.max())}
            if len(positive)
            else None
        ),
        "threshold_sweep_diagnostic_only": {str(t): _scores(prob, truth > 0.5, t) for t in (0.05, 0.1, 0.2, 0.3, 0.5)},
    }


def paired_navigation(baseline: dict[str, Any], candidate: dict[str, Any]) -> dict[str, Any]:
    """Compare only identical episode sets; positive deltas mean candidate minus baseline."""
    a, b = baseline["per_goal"], candidate["per_goal"]
    keys = ("goal", "start", "goal_xy", "yaw_off")
    if not a or len(a) != len(b) or len({r["goal"] for r in a}) != len(a):
        raise ValueError("episode sets must be nonempty, equally sized and unique")
    if any(any(x[k] != y[k] for k in keys) for x, y in zip(a, b, strict=True)):
        raise ValueError("episode starts/goals/headings differ")
    return {
        "n_paired": len(a),
        "improved_goal_ids": [x["goal"] for x, y in zip(a, b, strict=True) if not x["success"] and y["success"]],
        "regressed_goal_ids": [x["goal"] for x, y in zip(a, b, strict=True) if x["success"] and not y["success"]],
        "baseline_successes": sum(bool(x["success"]) for x in a),
        "candidate_successes": sum(bool(x["success"]) for x in b),
        **{
            f"mean_{key}_delta{suffix}": float(np.mean([y[field] - x[field] for x, y in zip(a, b, strict=True)]))
            for key, field, suffix in [
                ("drift", "drift_m", "_m"),
                ("blocked_moves", "n_blocked_moves", ""),
                ("runtime", "seconds", "_s"),
            ]
        },
    }


# ---------------------------------------------------------------- counterfactual probe (S2 §6.1, plan ruling D11)

PROBE_METRICS = ("auroc", "ap", "recall", "precision")


def _avg_ranks(x: np.ndarray) -> np.ndarray:
    """1-based ranks of ``x``, ties sharing their average rank."""
    _, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    top = np.cumsum(cnt)
    return (top - (cnt - 1) / 2.0)[inv]


def _probe_point(p: np.ndarray, y: np.ndarray, threshold: float) -> dict[str, float | None]:
    """AUROC (rank form, ties count half), average precision (step-wise over the distinct scores, as
    scikit-learn), and recall / precision of ``p > threshold``; ``None`` where undefined: AUROC and AP
    without both classes, recall without a positive, precision without a predicted positive."""
    n_pos = int(y.sum())
    n_neg = int(y.size - n_pos)
    pred = p > threshold
    tp = int((pred & y).sum())
    auroc = ap = None
    if n_pos and n_neg:
        auroc = float((_avg_ranks(p)[y].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))
        order = np.argsort(-p, kind="mergesort")
        ps, ys = p[order], y[order]
        last = np.r_[np.nonzero(np.diff(ps))[0], ps.size - 1]  # the last pair at each distinct score
        ctp, cfp = np.cumsum(ys)[last], np.cumsum(~ys)[last]
        rec = ctp / n_pos
        ap = float(np.sum(np.diff(np.r_[0.0, rec]) * ctp / (ctp + cfp)))
    return {
        "auroc": auroc,
        "ap": ap,
        "recall": tp / n_pos if n_pos else None,
        "precision": tp / int(pred.sum()) if pred.any() else None,
    }


EPISODE_KEYS = ("start_full", "goal_full", "yaw0_full")  # a row's episode, where the row carries it


def _probe_pairs(traces: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Every (step, panel action) pair of every episode: goal id, probability, blocked fraction, class. Raises
    ``ValueError`` when two rows share a goal id but not their episode (``EPISODE_KEYS``, compared exactly where
    a row carries them): the bootstrap clusters by goal id, so a pool must join runs over one episode list."""
    goals: list[int] = []
    probs: list[float] = []
    fracs: list[float] = []
    classes: list[str] = []
    episode: dict[int, str] = {}
    for ep in traces:
        g = int(ep["goal"])
        ident = json.dumps([ep.get(k) for k in EPISODE_KEYS])
        if episode.setdefault(g, ident) != ident:
            raise ValueError(f"pooled rows hold different episodes under goal {g}; pool runs over one episode list")
        cls = list(ep["probe_classes"])
        for step in ep["probe_trace"]:
            p, f = step["probe_p"], step["probe_blocked_frac"]
            if len(p) != len(cls) or len(f) != len(cls):
                raise ValueError("probe trace length differs from the panel's")
            goals.extend([g] * len(cls))
            probs.extend(float(x) for x in p)
            fracs.extend(float(x) for x in f)
            classes.extend(cls)
    prob, frac = np.asarray(probs, np.float64), np.asarray(fracs, np.float64)
    if not np.isfinite(prob).all() or not np.isfinite(frac).all() or ((prob < 0) | (prob > 1)).any():
        raise ValueError("probe probabilities must be finite and in [0, 1]")
    if ((frac < 0) | (frac > 1)).any():
        raise ValueError("probe blocked fractions must be in [0, 1]")
    return np.asarray(goals, np.int64), prob, frac, np.asarray(classes, dtype=object)


def _probe_block(
    goal: np.ndarray,
    prob: np.ndarray,
    y: np.ndarray,
    threshold: float,
    replicates: np.ndarray,
    goal_ids: np.ndarray,
    min_pos: int,
    min_goals: int,
) -> dict[str, Any]:
    point = _probe_point(prob, y, threshold)
    n_pos = int(y.sum())
    n_goals_pos = len(np.unique(goal[y]))
    # goal-cluster bootstrap: each replicate takes the pairs of its resampled goals (with repeats)
    members = [np.nonzero(goal == g)[0] for g in goal_ids]
    vals: dict[str, list[float]] = {k: [] for k in PROBE_METRICS}
    n_invalid = dict.fromkeys(PROBE_METRICS, 0)
    for rep in replicates:
        idx = np.concatenate([members[i] for i in rep]) if len(rep) else np.zeros(0, np.int64)
        m = _probe_point(prob[idx], y[idx], threshold)
        for k in PROBE_METRICS:
            v = m[k]
            if v is None:
                n_invalid[k] += 1
            else:
                vals[k].append(v)
    n_boot = len(replicates)
    ci95: dict[str, list[float] | None] = {}
    for k in PROBE_METRICS:
        ok = n_boot > 0 and vals[k] and n_invalid[k] <= 0.05 * n_boot
        ci95[k] = [float(q) for q in np.percentile(vals[k], [2.5, 97.5])] if ok else None
    shortfall: dict[str, Any] = {}
    if n_pos < min_pos:
        shortfall["n_pos"] = {"have": n_pos, "need": min_pos}
    if n_goals_pos < min_goals:
        shortfall["n_goals_pos"] = {"have": n_goals_pos, "need": min_goals}
    undefined = [k for k in PROBE_METRICS if point[k] is None]
    if undefined:
        shortfall["undefined"] = undefined
    return {
        **point,
        "n_pairs": int(y.size),
        "n_pos": n_pos,
        "n_goals_pos": n_goals_pos,
        "ci95": ci95,
        "n_invalid": n_invalid,
        "status": "pending" if shortfall else "measured",
        "shortfall": shortfall or None,
    }


def probe_metrics(
    traces: list[dict[str, Any]],
    threshold: float = 0.5,
    n_boot: int = 2000,
    seed: int = 0,
    min_pos: int = 200,
    min_goals: int = 10,
    min_rev_pos: int = 30,
    min_rev_goals: int = 5,
) -> dict[str, Any]:
    """Score the counterfactual probe of ``planning_success(..., probe=...)`` over ``traces`` (its
    ``per_goal`` rows: ``goal``, ``probe_classes``, ``probe_trace``) on majority labels (blocked fraction
    > 0.5): AUROC, AP, and recall / precision of ``probe_p > threshold``, each ``None`` when undefined,
    pooled and per action class (``by_class``), with 95 % percentile intervals from ``n_boot`` goal-cluster
    bootstrap replicates (``seed``; the replicates depend only on the sorted goal ids, so arms over the
    same goals are resampled jointly; rows that share a goal id must share their episode, see ``_probe_pairs``). A
    replicate with an undefined metric is dropped and counted in
    ``n_invalid``; an interval with more than 5 % invalid replicates is ``None``. ``status`` is
    ``pending`` (with ``shortfall``) below ``min_pos`` positives or ``min_goals`` goals with a positive,
    or with an undefined metric, else ``measured``; each class uses ``min_rev_pos`` / ``min_rev_goals``
    (the decision reads only ``reverse``). ``any_blocked`` holds the point metrics on fraction > 0."""
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("threshold must be in [0, 1]")
    if n_boot < 0:
        raise ValueError("n_boot must be >= 0")
    goal, prob, frac, cls = _probe_pairs(traces)
    goal_ids = np.unique(goal)
    rng = np.random.default_rng(seed)
    replicates = (
        rng.integers(0, len(goal_ids), (n_boot, len(goal_ids))) if len(goal_ids) else np.zeros((n_boot, 0), np.int64)
    )
    y = frac > 0.5
    out = _probe_block(goal, prob, y, threshold, replicates, goal_ids, min_pos, min_goals)
    by_class: dict[str, Any] = {}
    for c in dict.fromkeys(str(x) for ep in traces for x in ep["probe_classes"]):
        sel = cls == c
        by_class[c] = _probe_block(
            goal[sel], prob[sel], y[sel], threshold, replicates, goal_ids, min_rev_pos, min_rev_goals
        )
    any_y = frac > 0
    return {
        **out,
        "by_class": by_class,
        "any_blocked": {**_probe_point(prob, any_y, threshold), "n_pos": int(any_y.sum())},
        "label": "probe_blocked_frac > 0.5",
        "threshold": threshold,
        "n_goals": len(goal_ids),
        "n_boot": n_boot,
        "seed": seed,
        "minima": {"pos": min_pos, "goals": min_goals, "rev_pos": min_rev_pos, "rev_goals": min_rev_goals},
    }
