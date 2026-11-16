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
``default_policy_arm`` (which arm the committed ``jepa_plan_eval`` config runs)."""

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
