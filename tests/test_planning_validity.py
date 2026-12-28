"""Planning-evaluation validity (owner decision 2026-12-07): a run with no completed episode measures nothing, a
run cut by the time budget is incomplete, and the gate M4.planning is judged only on 20 completed episodes."""

from __future__ import annotations

import json
import math
import shutil
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import s2_golden as golden
import yaml

from world2.eval import acceptance_report as ar
from world2.eval import docs_sync
from world2.eval import report as rp
from world2.eval.gates import (
    Condition,
    EvidenceRef,
    Gate,
    GateException,
    GateRegisterError,
    Measurement,
    evaluate_gate,
    load_exceptions,
    load_register,
    overall_status,
)
from world2.eval.planning_eval import (
    EVALUATION_STATUSES,
    evaluation_status,
    goal_counts,
    not_measurable_reason,
)

ROOT = Path(__file__).resolve().parents[1]
CLEAN = {"commit": "abc123", "when": "2026-12-07T00:00:00+00:00", "dirty": False}
RATES = ("success_rate", "astar_success_rate", "astar_reachable_rate")
MEANS = ("mean_final_dist", "mean_closest", "mean_start_dist", "mean_drift_m", "mean_drift_deg")
COUNTS = ("n_sampled_goals", "n_completed_goals", "n_sampling_skipped_goals", "n_budget_unexecuted_goals")


# --- the counts -------------------------------------------------------------------------------------------------


def test_goal_counts_split_requested_into_sampled_completed_and_skipped() -> None:
    counts = goal_counts([None, "a", "b", None, "c"], 1)
    assert counts == {
        "n_sampled_goals": 3,
        "n_completed_goals": 1,
        "n_sampling_skipped_goals": 2,
        "n_budget_unexecuted_goals": 2,
    }
    assert evaluation_status(counts) == "incomplete"
    assert evaluation_status(goal_counts(["a", None], 1)) == "complete"
    assert evaluation_status(goal_counts([None, None], 0)) == "not_measurable"
    assert evaluation_status(goal_counts(["a"], 0)) == "not_measurable"
    assert set(EVALUATION_STATUSES) == {"not_measurable", "incomplete", "complete"}
    with pytest.raises(ValueError, match="completed"):
        goal_counts(["a"], 2)


def test_not_measurable_reason_names_every_count() -> None:
    reason = not_measurable_reason(goal_counts([None] * 18 + ["a", "b"], 0))
    assert reason.startswith("no episode completed: 20 requested, 2 sampled (18 had no start and goal")
    assert reason.endswith("2 left unexecuted by the time budget")


# --- planning_success -------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def tiny() -> dict[str, Any]:
    from world2.eval.planning_eval import planning_grid, sample_episodes

    room, assets, enc, model = golden._tiny_world()
    eps = sample_episodes(planning_grid(room.program), 3, 0, 0.8, 1.0, 3.0)
    assert all(e is not None for e in eps)
    return {"room": room, "assets": assets, "enc": enc, "model": model, "eps": eps}


def _plan(tiny: dict[str, Any], **kw: Any) -> dict[str, Any]:
    from world2.eval.planning_eval import planning_success
    from world2.eval.relocalize import RelocConfig
    from world2.jepa.planner import CemConfig
    from world2.render.backend import CpuSplatRenderer

    return planning_success(
        tiny["room"].program,
        tiny["assets"],
        CpuSplatRenderer(),
        tiny["enc"],
        tiny["model"],
        {"mean": [0.0] * 64, "std": [1.0] * 64},
        max_steps=4,
        image=(64, 48),
        cem=CemConfig(**golden.TINY_CEM),
        context=2,
        clip_len=8,
        localization="deadreckon",
        yaw_source="command",
        backoff_after=3,
        reloc=RelocConfig(every=5),
        **kw,
    )


def _check_invariants(out: dict[str, Any]) -> None:
    n_requested, n = out["n_requested_goals"], out["n_goals"]
    assert out["n_completed_goals"] == n == len(out["per_goal"])
    assert out["n_sampled_goals"] + out["n_sampling_skipped_goals"] == n_requested
    assert out["n_completed_goals"] + out["n_budget_unexecuted_goals"] == out["n_sampled_goals"]
    assert out["n_skipped_goals"] == out["n_sampling_skipped_goals"] + out["n_budget_unexecuted_goals"]
    assert out["measurable"] is (n > 0)
    assert out["evaluation_status"] == evaluation_status({k: out[k] for k in COUNTS})
    assert ("not_measurable_reason" in out) is (n == 0)


def _assert_not_measurable(out: dict[str, Any]) -> None:
    for k in (*RATES, *MEANS):
        assert out[k] is None, k
    assert out["measurable"] is False
    assert out["evaluation_status"] == "not_measurable"
    assert out["not_measurable_reason"].startswith("no episode completed")
    json.dumps(out, allow_nan=False, default=str)  # no NaN anywhere when nothing was measured
    _check_invariants(out)


@pytest.mark.slow
def test_route_guidance_preserves_the_panel_baseline_and_infeasible_budget(tiny: dict[str, Any]) -> None:
    eps = [tiny["eps"][0], None]
    plain = _plan(tiny, episodes=eps)
    guided = _plan(tiny, episodes=eps, route_guidance=True)
    assert guided["n_requested_goals"] == 2 and guided["n_completed_goals"] == 1
    row = guided["per_goal"][0]
    assert "route_guidance" not in plain["per_goal"][0]
    assert row["astar_execution"] == plain["per_goal"][0]["astar_execution"]
    assert row["route_guidance"]["reference_steps"] > 4
    assert row["route_guidance"]["decisions"] == len(row["action_trace"]) == 4
    assert not row["success"] and guided["success_rate"] == 0
    with pytest.raises(ValueError, match="waypoints"):
        _plan(tiny, episodes=eps, route_guidance=True, waypoints=False)


@pytest.mark.slow
def test_refused_command_retires_the_nominal_route_without_ending_the_drive(
    tiny: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    from world2.eval import planning_eval

    grid = planning_eval.planning_grid(tiny["room"].program)
    monkeypatch.setattr(planning_eval, "planning_grid", lambda program, blocked: grid)
    original = grid.is_free
    cem = planning_eval.cem_plan
    constrained = []

    def refuse_once(_xy: Any) -> bool:
        monkeypatch.setattr(grid, "is_free", original)
        return False

    def plan(*args: Any, **kwargs: Any) -> Any:
        constrained.append(kwargs["project_first"] is not None)
        result = cem(*args, **kwargs)
        if len(constrained) == 1:
            # The executor refuses the first frame after a successful planning call.
            monkeypatch.setattr(grid, "is_free", refuse_once)
        return result

    monkeypatch.setattr(planning_eval, "cem_plan", plan)
    out = _plan(tiny, episodes=[tiny["eps"][0]], route_guidance=True)
    row = out["per_goal"][0]
    assert out["n_completed_goals"] == 1 and len(row["action_trace"]) == 4
    assert row["n_blocked_moves"] >= 1
    assert row["route_guidance"]["retired"] and row["route_guidance"]["decisions"] == 1
    assert constrained[0] and len(constrained) > 1 and not any(constrained[1:])


def test_all_none_episodes_are_not_measurable(tiny: dict[str, Any]) -> None:
    out = _plan(tiny, episodes=[None] * 20)
    _assert_not_measurable(out)
    assert {k: out[k] for k in COUNTS} == {
        "n_sampled_goals": 0,
        "n_completed_goals": 0,
        "n_sampling_skipped_goals": 20,
        "n_budget_unexecuted_goals": 0,
    }
    assert (out["n_goals"], out["n_requested_goals"], out["n_skipped_goals"]) == (0, 20, 20)
    assert "20 requested, 0 sampled (20 had no start" in out["not_measurable_reason"]
    assert "stopped_early" not in out


@pytest.mark.slow
def test_a_budget_stop_before_the_first_episode_is_not_measurable(tiny: dict[str, Any]) -> None:
    out = _plan(tiny, episodes=[None, *tiny["eps"]], should_stop=lambda: True)
    _assert_not_measurable(out)
    assert out["stopped_early"] is True
    assert (out["n_sampled_goals"], out["n_sampling_skipped_goals"], out["n_budget_unexecuted_goals"]) == (3, 1, 3)
    assert "3 left unexecuted by the time budget" in out["not_measurable_reason"]


@pytest.mark.slow
def test_a_budget_stop_after_k_of_n_is_incomplete(tiny: dict[str, Any]) -> None:
    calls = iter([False, True, True])
    out = _plan(tiny, episodes=tiny["eps"], should_stop=lambda: next(calls))
    assert out["stopped_early"] is True
    assert (out["n_goals"], out["n_sampled_goals"], out["n_budget_unexecuted_goals"]) == (1, 3, 2)
    assert out["evaluation_status"] == "incomplete" and out["measurable"] is True
    for k in (*RATES, *MEANS):
        assert isinstance(out[k], float) and math.isfinite(out[k]), k
    _check_invariants(out)


@pytest.mark.slow
def test_a_mixed_list_keeps_the_invariants(tiny: dict[str, Any]) -> None:
    first = tiny["eps"][0]
    out = _plan(tiny, episodes=[None, first, None])
    assert (out["n_goals"], out["n_requested_goals"], out["n_sampling_skipped_goals"]) == (1, 3, 2)
    assert out["evaluation_status"] == "complete" and out["n_budget_unexecuted_goals"] == 0
    assert out["success_rate"] in (0.0, 1.0)
    _check_invariants(out)


# --- the stage --------------------------------------------------------------------------------------------------

SCENE = "simroom"
PLAN_OVERRIDES = [
    "n_goals=2",
    "max_steps=4",
    "image=[64,48]",
    "cem.horizon=3",
    "cem.n_samples=16",
    "cem.n_elite=4",
    "cem.n_iter=1",
    "clip_len=8",
]


@pytest.fixture(scope="module")
def upstream(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """SimRoom's proxy, rollouts, features and predictor at tiny settings (as `s2_golden.simroom_stage_metrics`)."""
    from world2 import stages
    from world2.common.budget import TimeBudget
    from world2.common.paths import Workspace

    root = tmp_path_factory.mktemp("plan_validity")
    ws = Workspace(root)
    golden._write_proxy(ws, SCENE)
    overrides = {
        "rollouts": ["n_rollouts=4", "duration_s=1.5", "image_w=64", "image_h=48"],
        "jepa_features": [],
        "jepa_train": ["train.steps=20", "train.checkpoint_every=20", "train.log_every=10"],
    }
    for st, ov in overrides.items():
        stages.run(st, SCENE, stages.load_stage_config(st, SCENE, ov), ws, TimeBudget.unlimited())
    return root


def _run_plan_eval(
    root: Path, monkeypatch: pytest.MonkeyPatch, budget: Any = None, ablations: dict[str, Any] | None = None, **kw: Any
) -> tuple[dict[str, Any], dict[str, Any]]:
    """`jepa_plan_eval` on a copy of `upstream`, every `plan_protocol` call given `kw`; (metrics, manifest).

    With no `kw` nothing is patched: the stage runs as built, `budget` is its own `ctx.budget`."""
    from world2 import stages
    from world2.common.budget import TimeBudget
    from world2.common.paths import Workspace
    from world2.kaggle.artifacts import read_manifest

    if kw:
        orig = stages.plan_protocol
        monkeypatch.setattr(stages, "plan_protocol", lambda *a, **k: orig(*a, **{**k, **kw}))
    cfg = stages.load_stage_config("jepa_plan_eval", SCENE, PLAN_OVERRIDES)
    cfg["protocol_ablations"] = ablations or {}
    ws = Workspace(root)
    stages.run("jepa_plan_eval", SCENE, cfg, ws, budget or TimeBudget.unlimited())
    out = ws.stage_dir("jepa_plan_eval", SCENE, create=False)
    manifest = read_manifest(out)
    assert manifest is not None
    return json.loads((out / "metrics.json").read_text()), manifest


@pytest.mark.slow
def test_guided_stage_executes_the_cem_winners_in_each_arm(
    upstream: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from world2.eval import planning_eval

    root = Path(shutil.copytree(upstream, tmp_path / "ws"))
    overrides = [*PLAN_OVERRIDES, "fill_missing_goals=true", "route_guidance=true"]
    monkeypatch.setattr(f"{__name__}.PLAN_OVERRIDES", overrides)
    winners = []
    cem = planning_eval.cem_plan

    def record(*args: Any, **kwargs: Any) -> Any:
        assert callable(kwargs["project_first"])
        result = cem(*args, **kwargs)
        winners.append(result.actions[0].tolist())
        return result

    monkeypatch.setattr(planning_eval, "cem_plan", record)
    variants = {"noreloc": {"reloc_every": 0}, "head": {"yaw_source": "head"}, "gt": {"localization": "gt"}}
    metrics, manifest = _run_plan_eval(root, monkeypatch, ablations=variants)
    assert manifest["status"] == "done"
    assert metrics["planner_settings"] == {
        "route_guidance": True,
        "fill_missing_goals": True,
        "coverage_mask": True,
        "coverage_min_frac": 0.1,
    }
    commands = []
    for arm in ("planning", "planning_noreloc", "planning_head", "planning_gt"):
        assert metrics[arm]["n_completed_goals"] == 2
        for row in metrics[arm]["per_goal"]:
            assert row["route_guidance"]["decisions"] == len(row["action_trace"]) > 0
            assert row["n_blocked_moves"] == row["n_backoffs"] == 0
            commands.extend(row["action_trace"])
    assert commands == winners


@pytest.mark.slow
def test_stage_draws_one_completed_panel_for_all_arms(
    upstream: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from world2 import stages
    from world2.eval import planning_eval

    root = Path(shutil.copytree(upstream, tmp_path / "ws"))
    monkeypatch.setattr(f"{__name__}.PLAN_OVERRIDES", [*PLAN_OVERRIDES, "fill_missing_goals=true"])
    # Exhaust both original requests on zero distance. Completion still has to find real
    # paths on the actual SimRoom grid, and the two controllers have to execute them.
    monkeypatch.setattr(planning_eval, "random_free_point", lambda grid, rng: grid.cell_to_world(grid.free_cells()[0]))
    panels = []
    run = stages.plan_protocol

    def record(*args: Any, **kwargs: Any) -> dict[str, Any]:
        panels.append(kwargs.get("episodes"))
        return run(*args, **kwargs)

    monkeypatch.setattr(stages, "plan_protocol", record)
    metrics, manifest = _run_plan_eval(root, monkeypatch, ablations={"gt": {"localization": "gt"}})
    assert len(panels) == 2 and panels[0] is not None and panels[0] is panels[1]
    assert manifest["status"] == "done" and metrics["goal_sampling"]["n_sampled"] == 2
    assert metrics["goal_sampling"]["initial_skips"] == metrics["goal_sampling"]["filled"] == [0, 1]
    for arm in ("planning", "planning_gt"):
        assert metrics[arm]["n_requested_goals"] == metrics[arm]["n_completed_goals"] == 2
        for ep, row in zip(panels[0], metrics[arm]["per_goal"], strict=True):
            assert (ep.goal, ep.start.tolist(), ep.goal_xy.tolist(), ep.yaw0) == (
                row["goal"],
                row["start_full"],
                row["goal_full"],
                row["yaw0_full"],
            )
        _check_invariants(metrics[arm])


@pytest.mark.slow
def test_stage_with_no_completed_episode_is_done_and_not_measurable(
    upstream: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = Path(shutil.copytree(upstream, tmp_path / "ws"))
    metrics, manifest = _run_plan_eval(root, monkeypatch, episodes=[None, None])
    assert metrics["success_rate"] is None
    assert metrics["planning_status"] == "not_measurable"
    assert metrics["planning_not_measurable_reason"] == metrics["planning"]["not_measurable_reason"]
    assert metrics["planning"]["n_sampling_skipped_goals"] == 2
    assert metrics["complete"] is True and manifest["status"] == "done"  # skipped at sampling only: not cut


@pytest.mark.slow
def test_stage_cut_by_the_budget_is_partial(upstream: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = Path(shutil.copytree(upstream, tmp_path / "ws"))
    metrics, manifest = _run_plan_eval(root, monkeypatch, should_stop=lambda: True)
    assert metrics["planning"]["n_budget_unexecuted_goals"] == metrics["planning"]["n_sampled_goals"] > 0
    assert metrics["success_rate"] is None and metrics["planning_status"] == "not_measurable"
    assert metrics["complete"] is False and manifest["status"] == "partial"


@pytest.mark.slow
def test_stage_with_a_skipped_ablation_is_partial(
    upstream: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from world2.common.budget import TimeBudget

    root = Path(shutil.copytree(upstream, tmp_path / "ws"))
    # should_stop() from the start: the headline runs no episode (its goals are sampled and left unexecuted), and
    # the ablation is skipped
    spent = TimeBudget(deadline=0.0)
    metrics, manifest = _run_plan_eval(root, monkeypatch, budget=spent, ablations={"gt": {"localization": "gt"}})
    assert metrics["skipped_gt"] is True and "planning_gt" not in metrics
    assert metrics["planning_status"] == "not_measurable"
    assert metrics["planning"]["n_budget_unexecuted_goals"] == metrics["planning"]["n_sampled_goals"] > 0
    assert metrics["complete"] is False and manifest["status"] == "partial"


def _expire_during_episode(monkeypatch: pytest.MonkeyPatch, budget: Any, k: int) -> None:
    """Let `budget`'s deadline pass while the `k`-th executed episode of the stage runs (counted over the headline
    and then each ablation): its executed A* baseline is the first thing an episode does, so the episode is under
    way when the deadline passes. Nothing is injected into the stage; it reads `budget` as its own `ctx.budget`."""
    import time

    from world2.eval import planning_eval

    real = planning_eval.execute_astar
    started = [0]

    def deadline_passes_in_episode_k(*a: Any, **kw: Any) -> Any:
        started[0] += 1
        if started[0] == k:
            budget.deadline = time.time()
        return real(*a, **kw)

    monkeypatch.setattr(planning_eval, "execute_astar", deadline_passes_in_episode_k)


@pytest.fixture(scope="module")
def unlimited(upstream: Path, tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """The stage's metrics under an unlimited budget, the headline and the `gt` ablation: what an episode that ran
    to its end records."""
    root = Path(shutil.copytree(upstream, tmp_path_factory.mktemp("plan_unlimited") / "ws"))
    with pytest.MonkeyPatch.context() as mp:
        metrics, manifest = _run_plan_eval(root, mp, ablations={"gt": {"localization": "gt"}})
    assert manifest["status"] == "done"
    return metrics


def _assert_ran_whole(rec: dict[str, Any], ref: dict[str, Any]) -> None:
    """`rec` is the episode `ref` recorded under an unlimited budget, its executed A* baseline included; only the
    wall time may differ."""
    assert rec["astar_execution"] == ref["astar_execution"]
    assert {k: v for k, v in rec.items() if k != "seconds"} == {k: v for k, v in ref.items() if k != "seconds"}


@pytest.mark.slow
def test_stage_with_a_complete_headline_and_a_budget_skipped_ablation_is_partial(
    upstream: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The headline completes every goal and is not cut; the deadline passes during its last episode, so the
    ablation is skipped, and that skip alone makes the stage partial."""
    import time

    from world2.common.budget import TimeBudget

    root = Path(shutil.copytree(upstream, tmp_path / "ws"))
    budget = TimeBudget(deadline=time.time() + 3600.0)
    _expire_during_episode(monkeypatch, budget, 2)  # the headline's second and last episode
    metrics, manifest = _run_plan_eval(root, monkeypatch, budget=budget, ablations={"gt": {"localization": "gt"}})
    head = metrics["planning"]
    assert (head["n_sampled_goals"], head["n_completed_goals"], head["n_budget_unexecuted_goals"]) == (2, 2, 0)
    assert "stopped_early" not in head and metrics["planning_status"] == "complete"
    assert metrics["skipped_gt"] is True and "planning_gt" not in metrics
    assert metrics["complete"] is False and manifest["status"] == "partial"


@pytest.mark.slow
def test_stage_with_a_spent_budget_runs_no_episode_and_is_partial(
    upstream: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review finding of 2026-12-13 (§5): with the stage's own budget spent before planning, both goals still ran,
    none was counted unexecuted and the manifest said done."""
    from world2.common.budget import TimeBudget

    root = Path(shutil.copytree(upstream, tmp_path / "ws"))
    metrics, manifest = _run_plan_eval(root, monkeypatch, budget=TimeBudget(deadline=0.0))
    p = metrics["planning"]
    assert (p["n_requested_goals"], p["n_sampled_goals"]) == (2, 2), "SimRoom samples both goals"
    assert p["per_goal"] == [] and p["stopped_early"] is True
    assert (p["n_completed_goals"], p["n_sampling_skipped_goals"], p["n_budget_unexecuted_goals"]) == (0, 0, 2)
    _assert_not_measurable(p)
    assert metrics["success_rate"] is None and metrics["planning_status"] == "not_measurable"
    # the budget, not sampling, is named as the cause, and the reason differs from a sampling-only one
    reason = metrics["planning_not_measurable_reason"]
    assert reason == p["not_measurable_reason"]
    assert "2 sampled (0 had no start" in reason and reason.endswith("2 left unexecuted by the time budget")
    assert metrics["complete"] is False and manifest["status"] == "partial"


@pytest.mark.slow
def test_stage_budget_spent_during_an_episode_stops_before_the_next(
    upstream: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, unlimited: dict[str, Any]
) -> None:
    """The episode under way when the deadline passes runs to its end and counts; the next goal is not started."""
    import time

    from world2.common.budget import TimeBudget

    root = Path(shutil.copytree(upstream, tmp_path / "ws"))
    budget = TimeBudget(deadline=time.time() + 3600.0)
    _expire_during_episode(monkeypatch, budget, 1)
    metrics, manifest = _run_plan_eval(root, monkeypatch, budget=budget)
    p = metrics["planning"]
    assert p["n_sampled_goals"] == 2, "SimRoom samples both goals"
    assert (p["n_completed_goals"], p["n_budget_unexecuted_goals"]) == (1, 1) and len(p["per_goal"]) == 1
    assert p["stopped_early"] is True and p["evaluation_status"] == "incomplete" and p["measurable"] is True
    assert metrics["planning_status"] == "incomplete" and metrics["success_rate"] in (0.0, 1.0)
    _check_invariants(p)
    _assert_ran_whole(p["per_goal"][0], unlimited["planning"]["per_goal"][0])
    assert metrics["complete"] is False and manifest["status"] == "partial"


@pytest.mark.slow
def test_stage_budget_spent_during_an_ablation_cuts_the_ablation(
    upstream: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, unlimited: dict[str, Any]
) -> None:
    """An ablation that has started obeys the budget between its goals too, not only at its start."""
    import time

    from world2.common.budget import TimeBudget

    root = Path(shutil.copytree(upstream, tmp_path / "ws"))
    budget = TimeBudget(deadline=time.time() + 3600.0)
    _expire_during_episode(monkeypatch, budget, 3)  # the headline's two episodes, then the ablation's first
    metrics, manifest = _run_plan_eval(root, monkeypatch, budget=budget, ablations={"gt": {"localization": "gt"}})
    head, gt = metrics["planning"], metrics["planning_gt"]
    assert (head["n_sampled_goals"], head["n_completed_goals"]) == (2, 2) and "stopped_early" not in head
    assert metrics["planning_status"] == "complete" and "skipped_gt" not in metrics
    assert (gt["n_completed_goals"], gt["n_budget_unexecuted_goals"]) == (1, 1) and gt["stopped_early"] is True
    assert gt["evaluation_status"] == "incomplete"
    _check_invariants(gt)
    _assert_ran_whole(gt["per_goal"][0], unlimited["planning_gt"]["per_goal"][0])
    assert metrics["complete"] is False and manifest["status"] == "partial"


@pytest.mark.slow
def test_stage_budget_cuts_a_filled_goal_panel(upstream: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """With `fill_missing_goals` the stage draws its panel before planning. The budget is asked before each goal of
    that panel too, and the filled goal it leaves counts as unexecuted, not as skipped at sampling."""
    import time

    from world2.common.budget import TimeBudget
    from world2.eval import planning_eval

    root = Path(shutil.copytree(upstream, tmp_path / "ws"))
    monkeypatch.setattr(f"{__name__}.PLAN_OVERRIDES", [*PLAN_OVERRIDES, "fill_missing_goals=true"])
    monkeypatch.setattr(planning_eval, "random_free_point", lambda grid, rng: grid.cell_to_world(grid.free_cells()[0]))
    budget = TimeBudget(deadline=time.time() + 3600.0)
    _expire_during_episode(monkeypatch, budget, 1)
    metrics, manifest = _run_plan_eval(root, monkeypatch, budget=budget, ablations={"gt": {"localization": "gt"}})
    assert metrics["goal_sampling"]["filled"] == [0, 1], "both goals come from the filled panel"
    p = metrics["planning"]
    assert (p["n_requested_goals"], p["n_sampled_goals"], p["n_sampling_skipped_goals"]) == (2, 2, 0)
    assert (p["n_completed_goals"], p["n_budget_unexecuted_goals"]) == (1, 1) and p["stopped_early"] is True
    assert metrics["planning_status"] == "incomplete" and metrics["skipped_gt"] is True
    _check_invariants(p)
    assert metrics["complete"] is False and manifest["status"] == "partial"


@pytest.mark.slow
def test_replay_inputs_are_what_planning_success_was_handed(
    upstream: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The stage's `replay_inputs` (what the drive breakdown replays with) equal the fps and tubelet every
    `planning_success` call ran with, the headline and an ablation alike, and the sha256 of the proxy files it read."""
    import functools
    import inspect

    from world2.common.io import sha256_file
    from world2.common.paths import Workspace
    from world2.eval import planning_eval

    seen: list[tuple[int, int]] = []
    real = planning_eval.planning_success

    @functools.wraps(real)
    def spy(*a: Any, **k: Any) -> Any:
        bound = inspect.signature(real).bind(*a, **k)
        bound.apply_defaults()
        seen.append((int(bound.arguments["fps"]), int(bound.arguments["encoder"].tubelet)))
        return real(*a, **k)

    monkeypatch.setattr(planning_eval, "planning_success", spy)
    root = Path(shutil.copytree(upstream, tmp_path / "ws"))
    metrics, _ = _run_plan_eval(root, monkeypatch, episodes=[None], ablations={"gt": {"localization": "gt"}})
    rec = metrics["replay_inputs"]
    assert len(seen) == 2 and set(seen) == {(rec["fps"], rec["tubelet"])}
    prox = Workspace(root).stage_dir("proxy", SCENE, create=False)
    assert rec == {
        "schema": "world2.replay-inputs/1",
        "fps": rec["fps"],
        "tubelet": rec["tubelet"],
        "proxy": {
            "scene_program_sha256": sha256_file(prox / "scene_program.json"),
            "splats_sha256": sha256_file(prox / "splats.pt"),
        },
    }


# --- the gate ---------------------------------------------------------------------------------------------------

ENTRY: dict[str, Any] = {
    "id": "M4.planning",
    "milestone": "M4",
    "text": "planning success >= 50 % on 20 navigation goals",
    "scope": "scene",
    "comparator": ">=",
    "threshold": 0.5,
    "binding": True,
    "evidence": {"source": "jepa_plan_eval", "key": "success_rate"},
    "count_key": "planning.n_goals",
    "min_count": 20,
}


def _register(tmp_path: Path, entry: dict[str, Any]) -> list[Gate]:
    path = tmp_path / "gates.yaml"
    path.write_text(yaml.safe_dump([entry], sort_keys=False))
    return load_register(path)


def test_the_count_pair_parses(tmp_path: Path) -> None:
    (gate,) = _register(tmp_path, ENTRY)
    assert (gate.count_key, gate.min_count) == ("planning.n_goals", 20)
    plain = {k: v for k, v in ENTRY.items() if k not in ("count_key", "min_count")}
    (gate,) = _register(tmp_path, plain)
    assert (gate.count_key, gate.min_count) == (None, None)


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"min_count": None}, "both count_key and min_count"),
        ({"count_key": None}, "both count_key and min_count"),
        ({"min_count": 0}, "positive integer"),
        ({"min_count": -3}, "positive integer"),
        ({"min_count": 2.5}, "positive integer"),
        ({"min_count": "20"}, "positive integer"),
        ({"min_count": True}, "positive integer"),
        ({"count_key": ""}, "count_key"),
        ({"count_key": 7}, "count_key"),
        ({"count_key": "planning.*"}, "count_key"),
        ({"comparator": "==", "threshold": True}, "numeric comparator"),
    ],
)
def test_a_malformed_count_pair_raises(tmp_path: Path, change: dict[str, Any], match: str) -> None:
    entry = {k: v for k, v in {**ENTRY, **change}.items() if v is not None}
    with pytest.raises(GateRegisterError, match=match):
        _register(tmp_path, entry)


def test_the_committed_register_judges_planning_on_20_goals() -> None:
    gate = next(g for g in load_register(ROOT / "configs" / "gates.yaml") if g.id == "M4.planning")
    assert (gate.count_key, gate.min_count, gate.comparator, gate.threshold) == ("planning.n_goals", 20, ">=", 0.5)


def _gate() -> Gate:
    return Gate(
        id="M4.planning",
        milestone="M4",
        text="planning",
        scope="scene",
        comparator=">=",
        threshold=0.5,
        binding=True,
        evidence=EvidenceRef("jepa_plan_eval", "success_rate"),
        count_key="planning.n_goals",
        min_count=20,
    )


def _m(value: Any, count: Any, **kw: Any) -> Measurement:
    return Measurement(value=value, path="p/metrics.json", sha256="0" * 64, key="success_rate", count=count, **kw)


def test_zero_completed_is_pending_not_measurable_with_a_null_value() -> None:
    note = "no episode completed: 20 requested, 0 sampled"
    result = evaluate_gate(_gate(), _m(0.0, 0, not_measurable_reason=note))
    block = result["default"]
    assert result["status"] == "pending"
    assert block["value"] is None and block["passes"] is None
    assert block["reason"] == f"not measurable: 0 of the 20 required goals completed (planning.n_goals); {note}"
    assert block["count"] == {"key": "planning.n_goals", "value": 0, "required": 20}
    # the new format: the value itself is null; the count still says why
    assert evaluate_gate(_gate(), _m(None, 0))["default"]["reason"].startswith("not measurable: 0 of the 20")


@pytest.mark.parametrize("rate", [1.0, 0.0])
def test_fewer_than_min_count_is_pending_whatever_the_rate(rate: float) -> None:
    result = evaluate_gate(_gate(), _m(rate, 10))
    assert result["status"] == "pending"
    assert result["default"]["value"] == rate and result["default"]["passes"] is None
    assert result["default"]["reason"] == (
        "insufficient measurement: 10 of the 20 required goals completed (planning.n_goals)"
    )
    assert result["default"]["count"]["value"] == 10


@pytest.mark.parametrize(("rate", "status"), [(0.5, "pass"), (0.45, "fail"), (1.0, "pass")])
def test_enough_goals_are_judged_on_the_rate(rate: float, status: str) -> None:
    result = evaluate_gate(_gate(), _m(rate, 20))
    assert result["status"] == status
    assert "reason" not in result["default"]
    assert result["default"]["count"] == {"key": "planning.n_goals", "value": 20, "required": 20}


@pytest.mark.parametrize(
    ("measurement", "reason", "recorded"),
    [
        (_m(1.0, None, count_reason="p/metrics.json: count missing key planning.n_goals"), "count missing key", None),
        (_m(1.0, 20.0), "expected a non-negative integer", None),
        (_m(1.0, True), "expected a non-negative integer", None),
        (_m(1.0, -1), "expected a non-negative integer", -1),
    ],
)
def test_a_missing_or_bad_count_is_pending(measurement: Measurement, reason: str, recorded: int | None) -> None:
    result = evaluate_gate(_gate(), measurement)
    assert result["status"] == "pending" and reason in result["default"]["reason"]
    assert result["default"]["count"]["value"] == recorded


def test_a_gate_without_the_pair_has_no_count_block() -> None:
    plain = Gate(
        id="M4.planning",
        milestone="M4",
        text="planning",
        scope="scene",
        comparator=">=",
        threshold=0.5,
        binding=True,
        evidence=EvidenceRef("jepa_plan_eval", "success_rate"),
    )
    result = evaluate_gate(plain, _m(0.0, 0))
    assert result["status"] == "fail" and "count" not in result["default"]
    missing = evaluate_gate(_gate(), Measurement.missing("evidence file missing: p"))
    assert missing["status"] == "pending" and missing["default"]["reason"] == "evidence file missing: p"


# --- an exception: the same count condition (as ADR-045 gives it the same `missing_key`) ------------------------

EXCEPTION = GateException(
    gate="M4.planning",
    adr="ADR-999",
    protocol="another way to plan",
    evidence=EvidenceRef("other_plan_eval", "success_rate"),
    comparator=">=",
    threshold=0.5,
)
FAILED = _m(0.45, 20)  # the default protocol has its 20 goals and fails, so the exception decides
COUNT_20 = {"key": "planning.n_goals", "value": 20, "required": 20}


@pytest.mark.parametrize("rate", [1.0, 0.5, 0.0])
def test_an_exception_on_fewer_than_min_count_is_pending_whatever_the_rate(rate: float) -> None:
    """An exception changes the protocol, never the count condition: its rate needs 20 completed goals as well.

    No exception is registered for the gate today; this keeps a later one from reading `exception` on 10 goals.
    """
    result = evaluate_gate(_gate(), FAILED, EXCEPTION, _m(rate, 10))
    block = result["exception"]
    assert result["status"] == "pending"
    assert block["value"] == rate and block["passes"] is None
    assert block["reason"] == "insufficient measurement: 10 of the 20 required goals completed (planning.n_goals)"
    assert block["count"] == {"key": "planning.n_goals", "value": 10, "required": 20}


def test_an_exception_with_zero_completed_is_not_measurable() -> None:
    note = "no episode completed: 20 requested, 0 sampled"
    result = evaluate_gate(_gate(), FAILED, EXCEPTION, _m(1.0, 0, not_measurable_reason=note))
    block = result["exception"]
    assert result["status"] == "pending"
    assert block["value"] is None and block["passes"] is None
    assert block["reason"] == f"not measurable: 0 of the 20 required goals completed (planning.n_goals); {note}"
    assert block["count"] == {"key": "planning.n_goals", "value": 0, "required": 20}


@pytest.mark.parametrize(("rate", "status"), [(0.5, "exception"), (1.0, "exception"), (0.45, "fail")])
def test_an_exception_on_enough_goals_is_judged_on_the_rate(rate: float, status: str) -> None:
    result = evaluate_gate(_gate(), FAILED, EXCEPTION, _m(rate, 20))
    assert result["status"] == status and result["exception"]["value"] == rate
    assert "reason" not in result["exception"] and result["exception"]["count"] == COUNT_20


def test_an_exception_does_not_lift_a_default_with_too_few_goals() -> None:
    result = evaluate_gate(_gate(), _m(0.45, 10), EXCEPTION, _m(1.0, 20))
    assert result["status"] == "pending" and result["default"]["passes"] is None


DEN_PLAN = "jepa_plan_eval/den/metrics.json"
OTHER_PLAN = "other/den/metrics.json"


def _planning_with_exception(
    tmp_path: Path, default: dict[str, Any], other: dict[str, Any], exception: GateException = EXCEPTION
) -> dict[str, Any]:
    evidence = tmp_path / "out"
    for rel, data in ((DEN_PLAN, default), (OTHER_PLAN, other)):
        (evidence / rel).parent.mkdir(parents=True, exist_ok=True)
        (evidence / rel).write_text(json.dumps(data))
    emap_file = tmp_path / "den.yaml"
    emap_file.write_text(yaml.safe_dump({
        "scene": "den", "kind": "real", "stages": ["capture", "jepa_plan_eval", "eval"], "synthetic": "simroom",
        "sources": {
            "jepa_plan_eval": {"path": DEN_PLAN, "base": "evidence"},
            "other_plan_eval": {"path": OTHER_PLAN, "base": "evidence"},
        },
    }, sort_keys=False))  # fmt: skip
    gates = [g for g in load_register(ROOT / "configs" / "gates.yaml") if g.id == "M4.planning"]
    context = ar.Context(evidence_root=evidence, repo_root=tmp_path, attestations=[], attestations_path="a.yaml")
    return ar.build_report(gates, [exception], ar.load_evidence_map(emap_file), context, generated=CLEAN)


def _plan_metrics(rate: float | None, n_goals: int | None, **planning: Any) -> dict[str, Any]:
    counted = {} if n_goals is None else {"n_goals": n_goals}
    return {"success_rate": rate, "held_out": {"trained_split": "rollout"}, "planning": {**counted, **planning}}


def test_the_acceptance_step_reads_the_count_of_the_exception_evidence(tmp_path: Path) -> None:
    """The exception's own file must show 20 completed goals: the count is read from it, not from the default's."""
    failed = _plan_metrics(0.45, 20)
    (enough,) = _planning_with_exception(tmp_path / "a", failed, _plan_metrics(0.9, 20))["gates"]
    assert enough["status"] == "exception" and enough["exception"]["value"] == 0.9
    assert enough["exception"]["count"] == COUNT_20 and "reason" not in enough["exception"]

    (few,) = _planning_with_exception(tmp_path / "b", failed, _plan_metrics(0.9, 10))["gates"]
    assert few["status"] == "pending" and few["exception"]["passes"] is None
    assert few["exception"]["reason"] == (
        "insufficient measurement: 10 of the 20 required goals completed (planning.n_goals)"
    )

    reason = "no episode completed: 20 requested, 0 sampled"
    nothing = _plan_metrics(None, 0, not_measurable_reason=reason)
    (none,) = _planning_with_exception(tmp_path / "c", failed, nothing)["gates"]
    assert none["status"] == "pending" and none["exception"]["value"] is None
    assert none["exception"]["reason"].startswith("not measurable: 0 of the 20 required goals completed")
    assert none["exception"]["reason"].endswith(f"; {reason}")

    (unread,) = _planning_with_exception(tmp_path / "d", failed, _plan_metrics(0.9, None))["gates"]
    assert unread["status"] == "pending" and "planning.n_goals" in unread["exception"]["reason"]


def test_an_exception_with_an_unshown_condition_and_too_few_goals_names_the_condition(tmp_path: Path) -> None:
    """A5 holds the exception's value back when a condition of its ADR is not shown; a short count found after it
    keeps the gate pending and does not hide that reason: the condition comes first, the count follows it."""
    same_goals = Condition(
        text="the other run planned the same 20 goals",
        evidence=EvidenceRef("other_plan_eval", "same_goals"),
        comparator="==",
        threshold=True,
    )
    exception = replace(EXCEPTION, conditions=(same_goals,))
    failed = _plan_metrics(0.45, 20)
    unshown = "condition not shown: the other run planned the same 20 goals"

    few = {**_plan_metrics(0.9, 10), "same_goals": False}
    (gate,) = _planning_with_exception(tmp_path / "a", failed, few, exception)["gates"]
    assert gate["status"] == "pending" and gate["exception"]["passes"] is None
    assert gate["exception"]["value"] is None and gate["exception"]["count"]["value"] == 10
    assert gate["exception"]["reason"] == (
        f"{unshown}; insufficient measurement: 10 of the 20 required goals completed (planning.n_goals)"
    )

    enough = {**_plan_metrics(0.9, 20), "same_goals": False}
    (alone,) = _planning_with_exception(tmp_path / "b", failed, enough, exception)["gates"]
    assert alone["status"] == "pending" and alone["exception"]["reason"] == unshown

    shown = {**_plan_metrics(0.9, 20), "same_goals": True}
    (judged,) = _planning_with_exception(tmp_path / "c", failed, shown, exception)["gates"]
    assert judged["status"] == "exception" and "reason" not in judged["exception"]


# --- the acceptance report on committed maps ---------------------------------------------------------------------

LIVING_ROOM_PLAN = "kaggle/living_room/jepa_plan_eval/artifacts/jepa_plan_eval/living_room/metrics.json"
ROOM_PLAN = "validation/clean-room-evaluation/artifacts/jepa_plan_eval/mipnerf360_room/metrics.json"


def _planning_report(tmp_path: Path, scene: str, rel: str, data: dict[str, Any]) -> dict[str, Any]:
    evidence = tmp_path / "out"
    (evidence / rel).parent.mkdir(parents=True, exist_ok=True)
    (evidence / rel).write_text(json.dumps(data))
    register = load_register(ROOT / "configs" / "gates.yaml")
    gates = [g for g in register if g.id == "M4.planning"]
    exceptions = load_exceptions(ROOT / "configs" / "gate_exceptions.yaml", register)
    emap = ar.load_evidence_map(ROOT / "configs" / "evidence" / f"{scene}.yaml", {g.id for g in register})
    context = ar.Context(evidence_root=evidence, repo_root=ROOT, attestations=[], attestations_path="a.yaml")
    return ar.build_report(gates, exceptions, emap, context, generated=CLEAN)


def test_living_room_legacy_zero_goals_is_pending_and_not_a_pass(tmp_path: Path) -> None:
    legacy = {  # shaped like the stored living_room run: 0.0 written for zero episodes
        "success_rate": 0.0,
        "held_out": {"trained_split": "rollout"},
        "planning": {"n_goals": 0, "n_requested_goals": 20, "n_skipped_goals": 20, "success_rate": 0.0},
    }
    report = _planning_report(tmp_path, "living_room", LIVING_ROOM_PLAN, legacy)
    (gate,) = report["gates"]
    assert gate["status"] == "pending"
    assert gate["default"]["value"] is None
    assert gate["default"]["reason"].startswith("not measurable: 0 of the 20 required goals completed")
    assert gate["default"]["count"] == {"key": "planning.n_goals", "value": 0, "required": 20}
    assert overall_status(report["gates"])[0] != "pass"
    row = docs_sync._gate_row(gate)
    assert "on `planning.n_goals` >= 20 (0)" in row[2] and "not measurable" in row[6]
    assert "0 of 20 `planning.n_goals`" in docs_sync._score_cell(gate)
    assert "on planning.n_goals >= 20 (0)" in ar.to_markdown(report)


def test_new_format_not_measurable_carries_the_file_reason(tmp_path: Path) -> None:
    reason = "no episode completed: 20 requested, 0 sampled (20 had no start and goal with an A* path), 0 left"
    data = {
        "success_rate": None,
        "planning_status": "not_measurable",
        "held_out": {"trained_split": "rollout"},
        "planning": {"n_goals": 0, "success_rate": None, "not_measurable_reason": reason},
    }
    (gate,) = _planning_report(tmp_path, "living_room", LIVING_ROOM_PLAN, data)["gates"]
    assert gate["status"] == "pending" and gate["default"]["value"] is None
    assert gate["default"]["reason"].endswith(f"; {reason}")


def test_room_shaped_20_goals_at_1_passes(tmp_path: Path) -> None:
    data = {"success_rate": 1.0, "held_out": {"trained_split": "rollout"}, "planning": {"n_goals": 20}}
    report = _planning_report(tmp_path, "mipnerf360_room", ROOM_PLAN, data)
    (gate,) = report["gates"]
    assert gate["status"] == "pass" and gate["default"]["value"] == 1.0
    assert overall_status(report["gates"])[0] == "pass"


def test_room_shaped_without_the_count_is_pending(tmp_path: Path) -> None:
    data = {"success_rate": 1.0, "held_out": {"trained_split": "rollout"}}
    (gate,) = _planning_report(tmp_path, "mipnerf360_room", ROOM_PLAN, data)["gates"]
    assert gate["status"] == "pending"
    assert "count" in gate["default"]["reason"] and "planning.n_goals" in gate["default"]["reason"]


def _stored_report_without_counts(name: str) -> dict[str, Any]:
    """A stored report with every gate's `count` block removed: the shape of a report made before ADR-043."""
    report: dict[str, Any] = json.loads((ROOT / "docs" / "results" / f"{name}.acceptance.json").read_text())
    for gate in report["gates"]:
        for side in ("default", "exception"):
            if isinstance(gate.get(side), dict):
                gate[side].pop("count", None)
    return report


COUNT_TEXT = "on `planning.n_goals`"  # the clause `docs_sync._condition` adds for a `count` block


def test_a_report_without_a_count_block_renders_no_count_text() -> None:
    for name in ("living_room", "mipnerf360_room", "mipnerf360_garden", "simroom"):
        block = docs_sync.gate_block(_stored_report_without_counts(name))
        assert COUNT_TEXT not in block, name


def test_a_planning_gate_with_a_count_block_renders_the_count_text() -> None:
    report = _stored_report_without_counts("mipnerf360_room")
    (planning,) = [g for g in report["gates"] if g["id"] == "M4.planning"]
    planning["default"]["count"] = {"key": "planning.n_goals", "value": 20, "required": 20}
    block = docs_sync.gate_block(report)
    assert COUNT_TEXT in block
    assert f"{COUNT_TEXT} >= 20 (20)" in block


# --- the results page -------------------------------------------------------------------------------------------


def _page_report(plan_eval: dict[str, Any]) -> dict[str, Any]:
    return {
        "scene": "x",
        "stages": {"jepa_plan_eval": plan_eval},
        "sources": {"jepa_plan_eval": {"kernel": "u/k", "version": 1, "status": "done"}},
    }


def _new_planning(status: str, completed: int, sampled: int, skipped: int, rate: float | None) -> dict[str, Any]:
    return {
        "n_goals": completed,
        "n_requested_goals": sampled + skipped,
        "n_skipped_goals": skipped + sampled - completed,
        "n_sampled_goals": sampled,
        "n_completed_goals": completed,
        "n_sampling_skipped_goals": skipped,
        "n_budget_unexecuted_goals": sampled - completed,
        "evaluation_status": status,
        "measurable": completed > 0,
        "success_rate": rate,
        "astar_success_rate": rate,
        "astar_baseline_kind": "executed",
    }


def test_page_says_not_measurable() -> None:
    pl = _new_planning("not_measurable", 0, 0, 20, None)
    report = _page_report({"planning": pl, "planning_gt": dict(pl), "planning_status": "not_measurable"})
    text = rp.to_markdown(report)
    expected = "not measurable: 0 of 20 goals completed (20 skipped at sampling, 0 unexecuted)"
    assert f"**{expected}** dead-reckoned" in text
    assert f"{expected} · not measurable" in text  # true-pose ablation · A*
    assert "| goals completed of requested (skipped at sampling · unexecuted) | 0 of 20 (20 · 0) |" in text
    assert "done · planning not measurable" in text


def test_page_says_incomplete() -> None:
    pl = _new_planning("incomplete", 12, 20, 0, 0.75)
    text = rp.to_markdown(_page_report({"planning": pl, "planning_status": "incomplete"}))
    assert "**incomplete: 12 of 20 goals completed (0 skipped at sampling, 8 unexecuted); 9 / 12 reached**" in text
    assert "done · planning incomplete" in text


def test_page_names_completed_goals_when_some_were_skipped_at_sampling() -> None:
    pl = _new_planning("complete", 18, 18, 2, 0.5)
    assert rp._planning_result(pl) == "9 / 18 (18 of 20 goals completed (2 skipped at sampling, 0 unexecuted))"
    assert rp._planning_result(_new_planning("complete", 20, 20, 0, 0.5)) == "10 / 20"


def test_page_marks_a_skipped_ablation_incomplete() -> None:
    pl = _new_planning("complete", 20, 20, 0, 1.0)
    assert rp._plan_eval_note({"planning": pl, "planning_status": "complete", "skipped_gt": True}) == (
        " · planning incomplete"
    )
    cut = {"planning": pl, "planning_gt": _new_planning("incomplete", 5, 20, 0, 1.0)}
    assert rp._plan_eval_note(cut) == " · planning incomplete"
    assert rp._plan_eval_note({"planning": pl, "planning_status": "complete"}) == ""


def test_old_format_pages_still_render() -> None:
    """Stored results files predate the counts: zero goals reads not measurable, a full run reads as before."""
    living = json.loads((ROOT / "docs" / "results" / "living_room.json").read_text())
    text = rp.to_markdown(living)
    assert "**not measurable: 0 of 20 goals completed (20 skipped)** dead-reckoned" in text
    assert "goals completed of requested" not in text
    room = json.loads((ROOT / "docs" / "results" / "mipnerf360_room.json").read_text())
    pl = room["stages"]["jepa_plan_eval"]["planning"]
    assert rp._planning_result(pl) == rp._count(pl["success_rate"], pl["n_goals"])
    assert "not measurable" not in rp.to_markdown(room)
