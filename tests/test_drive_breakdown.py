"""The drive breakdown (ADR-048, C3 B): where a planning run's robot drove, against the default coverage cut.

An empty SimRoom (x -3 to 3 m) whose splat centres are dense for x < 0, 3 % of that density for 0 <= x < 1.5 and
1 % for x >= 1.5. The default cut (0.1) holds about x < 0.15 free for the robot; the run's cut (0.005) frees the
whole room. So a drive at x < -1 is on default floor, and a drive from x = -0.6 towards x = 1.2 crosses onto
added floor.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from world2.capture.synthetic import SimRoomSpec, simroom_program
from world2.eval.drive_breakdown import (
    Bands,
    BreakdownRefusedError,
    breakdown,
    coverage_mask,
    main,
    replay_episode,
)
from world2.eval.planning_eval import planning_grid
from world2.stages import load_stage_config

RUN = {"coverage_mask": True, "coverage_min_frac": 0.005, "goal_radius": 0.5, "max_steps": 40}
DEFAULT = {"coverage_mask": True, "coverage_min_frac": 0.1}
FORWARD = [[1.0, 0.0]] * 40


def _points() -> np.ndarray:
    rng = np.random.default_rng(0)

    def patch(x0: float, x1: float, n: int) -> np.ndarray:
        return np.column_stack([rng.uniform(x0, x1, n), rng.uniform(-2.5, 2.5, n), rng.uniform(0.0, 2.0, n)])

    dense = 40000 / 3.0  # per metre of x
    return np.vstack(
        [patch(-3.0, 0.0, 40000), patch(0.0, 1.5, int(0.03 * dense * 1.5)), patch(1.5, 3.0, int(0.01 * dense * 1.5))]
    )


PROGRAM = simroom_program(SimRoomSpec(objects=[]))
MEANS = _points()


def _episode(
    goal_index: int, start: tuple[float, float], goal: tuple[float, float], yaw0: float = 0.0
) -> dict[str, Any]:
    """A stored episode as ``planning_success`` writes it, driven straight ahead on the run's grid."""
    grid = planning_grid(PROGRAM, coverage_mask(PROGRAM, MEANS, RUN))
    rec: dict[str, Any] = {"goal": goal_index, "start_full": list(start), "goal_full": list(goal), "yaw0_full": yaw0}
    got = replay_episode(grid, {**rec, "action_trace": FORWARD}, goal_radius=0.5, max_steps=40, fps=12, tubelet=2)
    return {
        **rec,
        "action_trace": FORWARD[: got["n_actions"]],
        **{k: got[k] for k in ("steps", "success", "n_blocked_moves", "travelled_m", "final_dist", "closest")},
        "pose_final": [round(x, 4) for x in got["pose_final"]],
    }


def _block(*episodes: dict[str, Any]) -> dict[str, Any]:
    n = len(episodes)
    return {"per_goal": list(episodes), "n_goals": n, "success_rate": sum(e["success"] for e in episodes) / n}


ON_DEFAULT = _episode(0, (-2.0, 0.0), (-1.0, 0.0))
ONTO_ADDED = _episode(1, (-0.6, 0.0), (1.2, 0.0))


def test_each_density_falls_in_its_band() -> None:
    bands = Bands(PROGRAM, MEANS, RUN, DEFAULT)
    assert [bands.of(np.array([x, 0.0])) for x in (-2.0, 0.3, 1.0, 2.3)] == ["A", "B", "C2", "C1"]
    assert not bands.trivial


def test_a_drive_on_default_floor_and_one_onto_added_floor() -> None:
    out = breakdown({"planning": _block(ON_DEFAULT, ONTO_ADDED)}, RUN, PROGRAM, MEANS, default_cfg=DEFAULT)
    assert out["split"] == "split" and out["coverage_min_frac"] == {"run": 0.005, "default": 0.1}
    block = out["blocks"]["planning"]
    on_default, onto_added = block["episodes"]
    assert on_default["success"] and onto_added["success"]
    assert on_default["default_free_step_frac"] == 1.0 and on_default["on_default_floor"]
    assert on_default["band_positions"] == {"A": on_default["n_positions"], "B": 0, "C2": 0, "C1": 0}
    assert on_default["n_positions"] == 1 + 2 * on_default["n_steps"]
    assert 0.0 < onto_added["default_free_step_frac"] < 1.0 and not onto_added["on_default_floor"]
    assert onto_added["start_band"] == "A" and onto_added["goal_band"] == "C2"
    assert onto_added["band_positions"]["B"] > 0 and onto_added["band_positions"]["C2"] > 0
    assert block["default_floor"] == {"n_episodes": 1, "n_success": 1, "success_rate": 1.0}
    assert block["added_floor"] == {"n_episodes": 1, "n_success": 1, "success_rate": 1.0}
    assert block["mean_default_free_step_frac"] == pytest.approx((1.0 + onto_added["default_free_step_frac"]) / 2)
    assert sum(block["band_positions"].values()) == on_default["n_positions"] + onto_added["n_positions"]


def test_no_override_gives_the_trivial_split() -> None:
    """A scene with no coverage key: the run's grid is the stage file's, so every position is default floor."""
    run = load_stage_config("jepa_plan_eval", "simroom")
    out = breakdown({"planning": _block(_episode(0, (-2.0, 0.0), (-1.0, 0.0)))}, run, PROGRAM, MEANS)
    assert out["split"] == "trivial" and out["coverage_min_frac"]["run"] == out["coverage_min_frac"]["default"]
    block = out["blocks"]["planning"]
    assert block["mean_default_free_step_frac"] == 1.0 and block["added_floor"]["n_episodes"] == 0
    assert block["added_floor"]["success_rate"] is None


@pytest.mark.parametrize(
    "block",
    [
        # as the stored living_room run wrote it, before ADR-043
        {"per_goal": [], "n_goals": 0, "success_rate": 0.0, "n_requested_goals": 20, "n_skipped_goals": 20},
        # as a run writes it since ADR-043
        {
            "per_goal": [],
            "n_goals": 0,
            "success_rate": None,
            "measurable": False,
            "not_measurable_reason": "no completed goal: 20 requested, 20 skipped by sampling",
            "evaluation_status": "not_measurable",
            "n_requested_goals": 20,
        },
    ],
)
def test_an_all_skipped_run_is_not_measurable(block: dict[str, Any]) -> None:
    out = breakdown({"planning": block, "planning_gt": block}, RUN, PROGRAM, MEANS, default_cfg=DEFAULT)
    for b in out["blocks"].values():
        assert b["measurable"] is False and "20" in b["not_measurable_reason"]
        assert b["default_floor"]["success_rate"] is None and b["added_floor"]["success_rate"] is None
        assert b["mean_default_free_step_frac"] is None and b["n_episodes"] == 0


@pytest.mark.parametrize(
    ("change", "says"),
    [
        (lambda e: e.update(n_blocked_moves=e["n_blocked_moves"] + 1), "n_blocked_moves"),
        (lambda e: e.update(travelled_m=e["travelled_m"] + 0.01), "travelled_m"),
        (lambda e: e.update(closest=None), "closest"),
        (lambda e: e.update(action_trace=e["action_trace"] + [[1.0, 0.0]]), "action_trace length"),
        (lambda e: e.pop("yaw0_full"), "yaw0_full"),
    ],
)
def test_a_replay_that_disagrees_with_the_run_is_refused(change: Any, says: str) -> None:
    episode = json.loads(json.dumps(ONTO_ADDED))
    change(episode)
    with pytest.raises(BreakdownRefusedError, match=says):
        breakdown({"planning": _block(episode)}, RUN, PROGRAM, MEANS, default_cfg=DEFAULT)


def test_a_wrong_tubelet_or_count_or_block_is_refused() -> None:
    metrics = {"planning": _block(ONTO_ADDED)}
    with pytest.raises(BreakdownRefusedError, match="replay does not give"):
        breakdown(metrics, RUN, PROGRAM, MEANS, default_cfg=DEFAULT, tubelet=3)
    with pytest.raises(BreakdownRefusedError, match="counts 2 completed goals"):
        breakdown({"planning": {**_block(ONTO_ADDED), "n_goals": 2}}, RUN, PROGRAM, MEANS, default_cfg=DEFAULT)
    with pytest.raises(BreakdownRefusedError, match="no 'planning' block"):
        breakdown({"planning_gt": _block(ONTO_ADDED)}, RUN, PROGRAM, MEANS, default_cfg=DEFAULT)


def _artifacts(root: Path, metrics: dict[str, Any], *, proxy_commit: str = "abc") -> tuple[Path, Path]:
    run, proxy = root / "jepa_plan_eval" / "simroom", root / "proxy" / "simroom"
    run.mkdir(parents=True)
    proxy.mkdir(parents=True)
    PROGRAM.save(proxy / "scene_program.json")
    torch.save({"tensors": {"means": torch.from_numpy(MEANS).float()}, "meta": {}}, proxy / "splats.pt")
    (proxy / "manifest.json").write_text(json.dumps({"stage": "proxy", "scene": "simroom", "commit": "abc"}))
    (run / "metrics.json").write_text(json.dumps(metrics))
    manifest = {
        "stage": "jepa_plan_eval",
        "scene": "simroom",
        "commit": "def",
        "config": RUN,
        "inputs": [{"stage": "proxy", "scene": "simroom", "commit": proxy_commit}],
    }
    (run / "manifest.json").write_text(json.dumps(manifest))
    return run, proxy


def test_the_cli_reads_pulled_folders_and_writes_strict_json(tmp_path: Path, capsys: Any) -> None:
    run, proxy = _artifacts(tmp_path / "a", {"planning": _block(ON_DEFAULT, ONTO_ADDED)})
    out = tmp_path / "breakdown.json"
    assert main(["--run", str(run), "--proxy", str(proxy), "--out", str(out)]) == 0
    report = json.loads(out.read_text())
    assert report["schema"] == "world2.drive-breakdown/1" and report["scene"] == "simroom"
    assert report["inputs"]["proxy_commit"] == "abc" and len(report["inputs"]["splats_sha256"]) == 64
    assert report["blocks"]["planning"]["added_floor"]["n_episodes"] == 1
    # the run read another proxy: refused, exit 2, nothing written
    run, proxy = _artifacts(tmp_path / "b", {"planning": _block(ON_DEFAULT)}, proxy_commit="other")
    assert main(["--run", str(run), "--proxy", str(proxy), "--out", str(tmp_path / "no.json")]) == 2
    assert "refused" in capsys.readouterr().err and not (tmp_path / "no.json").exists()


def test_the_replay_gives_what_planning_success_stored() -> None:
    """The executor itself, on SimRoom with the run's coverage mask and its own fps: the breakdown's replay of the
    stored traces gives the stored steps, success, blocked moves, distances and final pose (else it refuses). One
    call plans freely from default floor onto added floor; one is held to a tight left circle by the wall, so some
    sub-steps are blocked."""
    from world2.capture.synthetic import make_simroom
    from world2.eval.planning_eval import planning_success
    from world2.jepa.encoder import TinyEncoder
    from world2.jepa.planner import CemConfig
    from world2.jepa.predictor import ActionConditionedPredictor, PredictorConfig
    from world2.render.backend import CpuSplatRenderer
    from world2.render.compositor import SceneAssets

    room = make_simroom(SimRoomSpec(objects=[], spacing=0.5, image_w=16, image_h=12, n_ring=4, n_corner=0))
    assert room.program.model_dump() == PROGRAM.model_dump()
    torch.manual_seed(0)

    def run(goals: list[tuple[np.ndarray, np.ndarray]], cem: CemConfig) -> dict[str, Any]:
        return planning_success(
            room.program,
            SceneAssets.from_program(room.program, room.gaussians, spacing=0.5),
            CpuSplatRenderer(),
            TinyEncoder(latent_dim=8, size=16, tubelet=2, grid=(2, 2)),
            ActionConditionedPredictor(PredictorConfig(latent_dim=8, n_tokens=4, d_model=16, n_layers=1, n_heads=2)),
            None,
            goals=goals,
            max_steps=12,
            context=1,
            clip_len=2,
            image=(16, 12),
            blocked=coverage_mask(PROGRAM, MEANS, RUN),
            cem=cem,
        )

    free = run([(np.array([-0.6, 0.5]), np.array([1.2, 0.5]))], CemConfig(horizon=1, n_samples=4, n_elite=2, n_iter=1))
    circle = run(
        [(np.array([-2.4, 0.0]), np.array([-1.0, 0.0]))],
        CemConfig(horizon=1, n_samples=2, n_elite=2, n_iter=1, action_low=[1, 1], action_high=[1, 1]),
    )
    assert circle["per_goal"][0]["n_blocked_moves"] > 0 and not circle["per_goal"][0]["success"]
    stored = [*free["per_goal"], *circle["per_goal"]]
    block = breakdown(
        {"planning": {"per_goal": stored, "n_goals": 2}}, {**RUN, "max_steps": 12}, PROGRAM, MEANS, default_cfg=DEFAULT
    )["blocks"]["planning"]
    assert block["measurable"] and block["n_episodes"] == 2
    for episode, rec in zip(block["episodes"], stored, strict=True):
        assert episode["n_positions"] == 1 + 2 * len(rec["action_trace"])
    assert block["episodes"][0]["start_band"] == "A" and block["episodes"][0]["goal_band"] == "C2"
    assert block["episodes"][1]["on_default_floor"] and block["default_floor"]["n_success"] == 0
