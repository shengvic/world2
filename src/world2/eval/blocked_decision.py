"""The S2 §6.6 decision (S2-R7, plan D11/D12, Task 9), moved out of ``blocked_motion`` (S2 final review M7).

``decide`` applies the rule to an arm table and the probe (pure and total: ``exit`` keep / retire / open with
``closed`` true / false / null), ``paired_differences`` gives the paired success difference with its goal-cluster
bootstrap, and ``decide_pull`` hash-checks a pulled eval output, recomputes the arm table and the probe from
``trace.npz`` (``_recompute``) and writes ``blocked-decision.json``. ``blocked_motion`` re-exports these names and
keeps the ``decide`` subcommand."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from world2.eval.blocked_motion import (
    ARM_PRIORITY,
    ARMS,
    SUPPORT_MINIMA,
    BlockedProfile,
    arm_summary,
    atomic_write_bytes,
    canonical_json,
    json_safe,
    load_blocked_profile,
    load_trace,
    resolve_pull,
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


def _episode_problems(d: Path, ev: Mapping[str, Any], trace: Mapping[str, Any]) -> list[str]:
    """The arms against the episode list the run drew (S2 [336]): ``trace.npz`` rows name a goal and nothing that
    pairs it, so the list is read from the pull. All arms of a run share one list, ``tuning_episodes.json`` in tune
    mode, ``evaluation_episodes.json`` otherwise; ``file:<name>`` when it is missing or not such a list,
    ``mismatch:<mode>_episodes_sha256`` when ``eval_result.json`` hashed other bytes, and ``mismatch:episodes.<arm>``
    when an arm's goals are not the list's (goals without an episode skipped; an incomplete arm: a prefix). Goal ids
    do not bind starts, goal poses or initial yaw (``trace.npz`` holds none), so with two or more complete arms the
    stage's own verdict must read ``pairing: ok`` (``check_pairing`` ran and passed), else ``mismatch:pairing``, last;
    the stage writes the field on every run (``not_checked`` below two complete arms, where nothing is paired).
    Nothing without ``eval_result.json``: no list is named. The file is not hashed into ``inputs_sha256``."""
    import hashlib

    if not ev:
        return []
    arms = trace.get("arms")
    arm_items = sorted(arms.items() if isinstance(arms, Mapping) else (), key=lambda kv: str(kv[0]))
    n_complete = sum(1 for _, arm in arm_items if isinstance(arm, Mapping) and bool(arm.get("complete")))
    pairing = ["mismatch:pairing"] if n_complete >= 2 and ev.get("pairing") != "ok" else []
    stem = "tuning_episodes" if ev.get("mode") == "tune" else "evaluation_episodes"
    name = f"{stem}.json"
    p = d / name
    raw: bytes | None = None
    eps: Any = None
    try:
        raw = p.read_bytes() if p.is_file() else None
        eps = json.loads(raw) if raw is not None else None
    except (OSError, ValueError):
        raw = None
    ok = isinstance(eps, list) and all(
        e is None or (isinstance(e, Mapping) and isinstance(e.get("goal"), int) and not isinstance(e["goal"], bool))
        for e in eps
    )
    if raw is None or not ok:
        return [f"file:{name}", *pairing]
    problems: list[str] = []
    if ev.get(f"{stem}_sha256") != hashlib.sha256(raw).hexdigest():
        problems.append(f"mismatch:{stem}_sha256")
    want = [e["goal"] for e in eps if e is not None]
    for a, arm in arm_items:
        rows = arm.get("per_goal") if isinstance(arm, Mapping) else None
        goals = [r.get("goal") if isinstance(r, Mapping) else _MISSING for r in rows or []]
        full = isinstance(arm, Mapping) and bool(arm.get("complete"))
        if not isinstance(rows, list) or goals != (want if full else want[: len(goals)]):
            problems.append(f"mismatch:episodes.{a}")
    return [*problems, *pairing]


def decide_pull(pull: Path, rel: str, dest: Path, repo_root: Path) -> dict[str, Any]:
    """The ``decide`` CLI: hash-check the pulled ``blocked_motion`` eval output ``pull``, recompute it from
    ``trace.npz``, run ``decide`` and write ``dest/blocked-decision.json`` (canonical JSON, atomic). Refuses
    (``ValueError``) an existing ``dest`` or an unreadable profile; every problem with the pull is written into the
    decision instead (``file:<name>``, ``hash:<name>``, ``mismatch:<field>``), among them arms that did not run the
    pull's episode list and complete arms the stage did not pair (``_episode_problems``)."""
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
        d = resolve_pull(pull)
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
    problems.extend(_episode_problems(d, ev, trace))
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
