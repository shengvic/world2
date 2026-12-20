"""Regression checks for the legacy draw, sparse-floor completion and offline audit."""

from pathlib import Path

import numpy as np
import pytest

from world2.sim.occupancy import OccupancyGrid


@pytest.fixture(autouse=True)
def _experiments(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))


def test_ordered_pair_census_and_seeded_replay() -> None:
    from experiments.goal_sampling import audit

    # Free x = {0, 1, 2, 3, 5} + 0.5. Both ends of the 1-3 m band count.
    grid = OccupancyGrid(np.zeros(2), 1.0, np.array([[False, False, False, False, True, False]]))
    result = audit(grid, n_goals=20, seed=0, yaw_noise=0.3)
    assert result["pairs"] == {"too_short": 5, "too_far": 4, "disconnected": 4, "feasible": 12}
    assert result["component_sizes"] == [4, 1]
    assert result["eligible_starts"] == 4
    assert result["eligible_components"] == 1
    assert result["miss_probability"] == pytest.approx((13 / 25) ** 50, abs=1e-18)
    assert result["draws"]["feasible"] == 20
    assert len(result["requests"]) == 20
    assert all(r["attempts"] == sum(r[k] for k in result["pairs"]) for r in result["requests"])


def test_diagonal_does_not_connect_and_skips_use_all_tries() -> None:
    from experiments.goal_sampling import audit

    grid = OccupancyGrid(np.zeros(2), 1.0, np.array([[False, True], [True, False]]))
    result = audit(grid, n_goals=2, seed=0, yaw_noise=0.5)
    assert result["pairs"] == {"too_short": 2, "too_far": 0, "disconnected": 2, "feasible": 0}
    assert result["all_requests_probability"] == 0
    assert result["draws"]["feasible"] == 0
    assert result["draws"]["disconnected"] + result["draws"]["too_short"] == 100
    assert [(row["goal"], row["attempts"]) for row in result["requests"]] == [(0, 50), (1, 50)]


def test_no_free_cells_is_not_a_pair_rejection() -> None:
    from experiments.goal_sampling import audit

    with pytest.raises(ValueError, match="no free cells"):
        audit(OccupancyGrid(np.zeros(2), 1.0, np.ones((2, 2), bool)), n_goals=1, seed=1, yaw_noise=0.5)


def test_mixed_draw_keeps_goal_indices_and_only_draws_yaw_on_success() -> None:
    from experiments.goal_sampling import audit

    # Two adjacent cells, then seven isolated ones. Only the adjacent pair works in either direction.
    grid = OccupancyGrid(np.zeros(2), 1.0, np.array([[False, False] + [True, False] * 7]))
    result = audit(grid, n_goals=5, seed=0, yaw_noise=0.8)
    assert result["pairs"]["feasible"] == 2
    assert [r["goal"] for r in result["requests"] if not r["feasible"]] == [1, 2]
    assert [r["attempts"] for r in result["requests"]] == [22, 50, 50, 28, 22]
    assert result["draws"] == {"too_short": 22, "too_far": 113, "disconnected": 34, "feasible": 3}


def test_sparse_panel_keeps_every_original_draw_and_fills_distinct_reachable_pairs() -> None:
    from world2.eval.planning_eval import episode_keys, sample_episodes, sample_goal_panel
    from world2.sim.planner import plan_path

    # 30 ordered pairs among the seven contiguous cells. The other 24 cells are isolated.
    grid = OccupancyGrid(np.zeros(2), 1.0, np.array([[False] * 7 + [True, False] * 24]))
    original = sample_episodes(grid, 20, 0, 0.8, 1.0, 3.0)
    gaps = [i for i, ep in enumerate(original) if ep is None]
    assert gaps == [5, 8, 11, 16, 18, 19]
    panel, summary = sample_goal_panel(grid, 20, 0, 0.8)
    replay, again = sample_goal_panel(grid, 20, 0, 0.8)
    assert summary == again
    assert summary["initial_skips"] == summary["filled"] == gaps
    assert summary["duplicates"] == []
    assert summary["n_sampled"] == len(episode_keys(panel)) == 20
    for i, (old, ep, repeat) in enumerate(zip(original, panel, replay, strict=True)):
        assert ep is not None and repeat is not None and ep.goal == repeat.goal == i
        assert 1.0 <= np.linalg.norm(ep.goal_xy - ep.start) <= 3.0
        assert abs(ep.yaw0 - ep.heading) <= 0.8
        np.testing.assert_array_equal(ep.path, plan_path(grid, ep.start, ep.goal_xy))
        for ref in (repeat, old):
            if ref is not None:
                assert ep.yaw0 == ref.yaw0 and ep.heading == ref.heading
                np.testing.assert_array_equal(ep.start, ref.start)
                np.testing.assert_array_equal(ep.goal_xy, ref.goal_xy)
                np.testing.assert_array_equal(ep.path, ref.path)


def test_panel_reports_shortage_and_respects_exclusion_direction_and_bounds() -> None:
    from world2.eval.planning_eval import episode_keys, goal_counts, sample_goal_panel

    grid = OccupancyGrid(np.zeros(2), 1.0, np.array([[False] * 4 + [True, False] * 21]))
    exclude = {(0.5, 0.5, 3.5, 0.5)}
    panel, info = sample_goal_panel(grid, 20, 0, 0.0, exclude=exclude)
    expected = {(x + 0.5, 0.5, y + 0.5, 0.5) for x in range(4) for y in range(4) if x != y} - exclude
    assert episode_keys(panel) == expected
    assert info["duplicates"] and info["filled"]
    assert info["n_sampled"] == 11 and goal_counts(panel, 0)["n_sampling_skipped_goals"] == 9
    assert all(ep is None or (ep.goal == i and ep.yaw0 == ep.heading) for i, ep in enumerate(panel))


def test_sampled_ranks_match_brute_force_astar_on_unequal_components() -> None:
    from world2.eval.planning_eval import _remaining_pairs, episode_key
    from world2.sim.planner import astar

    # The L has many more eligible starts and goals than the small component. The island
    # next to the L is connected only by a diagonal. Cell centres include the 0.6–0.8–1 triangle.
    occupied = np.ones((10, 31), dtype=bool)
    occupied[0, :30] = occupied[:9, 0] = occupied[1, 30] = occupied[9, 14:26] = False
    grid = OccupancyGrid(np.array([-1.3, 0.7]), 0.1, occupied)
    cells = [tuple(rc) for rc in grid.free_cells().tolist()]
    excluded = {episode_key(grid.cell_to_world((0, 0)), grid.cell_to_world((0, 20)))}
    population = []
    for a in cells:
        for b in cells:
            x, y = grid.cell_to_world(a), grid.cell_to_world(b)
            key = episode_key(x, y)
            if key not in excluded and 1 <= np.linalg.norm(y - x) <= 3 and astar(grid, a, b) is not None:
                population.append(key)
    ranks = np.random.default_rng(7).choice(len(population), size=20, replace=False)
    pairs = _remaining_pairs(grid, np.random.default_rng(7), 20, excluded)
    assert [episode_key(x, y) for x, y in pairs] == [population[i] for i in ranks]


def test_audit_distinguishes_initial_misses_from_the_final_panel() -> None:
    from experiments.goal_sampling import audit

    grid = OccupancyGrid(np.zeros(2), 1.0, np.array([[False] * 7 + [True, False] * 24]))
    old = audit(grid, 20, 0, 0.8)
    result = audit(grid, 20, 0, 0.8, fill_missing_goals=True)
    info = result.pop("goal_sampling")
    assert result == old
    assert info["filled"] == [5, 8, 11, 16, 18, 19]
    assert info["n_sampled"] == 20 and old["draws"]["feasible"] == 14


def test_saved_drives_must_match_the_exact_proxy_and_the_complete_seeded_panel() -> None:
    from copy import deepcopy

    from experiments.goal_sampling import verify_drives
    from world2.eval.drive_breakdown import PROXY_FILES, REPLAY_INPUTS
    from world2.eval.planning_eval import goal_counts, sample_goal_panel

    grid = OccupancyGrid(np.zeros(2), 1.0, np.array([[False] * 7 + [True, False] * 24]))
    panel, info = sample_goal_panel(grid, 20, 0, 0.8)
    hashes = {"scene_program.json": "a" * 64, "splats.pt": "b" * 64}
    inputs = {k: hashes[name] for k, name in PROXY_FILES.items()}
    rows = [
        {"goal": ep.goal, "start_full": ep.start.tolist(), "goal_full": ep.goal_xy.tolist(), "yaw0_full": ep.yaw0}
        for ep in panel
    ]
    block = dict(goal_counts(panel, 20), n_requested_goals=20, n_goals=20, n_skipped_goals=0, per_goal=rows)
    arms = ("planning", "planning_gt", "planning_head", "planning_noreloc")
    metrics = {
        "replay_inputs": {"schema": REPLAY_INPUTS, "fps": 12, "tubelet": 2, "proxy": inputs},
        "goal_sampling": info,
        **{name: deepcopy(block) for name in arms},
    }
    assert verify_drives(metrics, panel, info, hashes) == dict.fromkeys(arms, 20)
    with pytest.raises(ValueError, match="proxy"):
        verify_drives(metrics, panel, info, {**hashes, "splats.pt": "c" * 64})
    with pytest.raises(ValueError, match="sampling"):
        verify_drives({**metrics, "goal_sampling": {**info, "filled": []}}, panel, info, hashes)
    for key, value in (("goal", 1), ("start_full", [0, 0]), ("goal_full", [1, 1]), ("yaw0_full", 0.123)):
        changed = deepcopy(metrics)
        changed["planning_head"]["per_goal"][info["filled"][0]][key] = value
        with pytest.raises(ValueError, match="planning_head"):
            verify_drives(changed, panel, info, hashes)
    for bad in (None, {**block, "n_completed_goals": 19}, {**block, "per_goal": rows[:-1]}):
        with pytest.raises(ValueError, match="planning_gt"):
            verify_drives({**metrics, "planning_gt": bad}, panel, info, hashes)


@pytest.mark.parametrize("occupied", [[[True]], [[False]], [[False, True], [True, False]]])
def test_no_feasible_pairs_leave_real_skips(occupied: list[list[bool]]) -> None:
    from world2.eval.planning_eval import sample_goal_panel

    panel, info = sample_goal_panel(OccupancyGrid(np.zeros(2), 1.0, np.array(occupied)), 20, 0, 0.8)
    assert panel == [None] * 20
    assert info["n_sampled"] == 0 and info["filled"] == []


def test_only_living_room_opts_into_panel_completion() -> None:
    from world2.stages import load_stage_config

    cfg = load_stage_config("jepa_plan_eval", "living_room")
    assert cfg.get("fill_missing_goals") is True
    assert (cfg.get("seed", 0), cfg["n_goals"], cfg["yaw_noise"], cfg["coverage_min_frac"]) == (0, 20, 0.8, 0.005)
    assert load_stage_config("rollouts", "living_room")["coverage_min_frac"] == 0.005
    for scene in ("simroom", "mipnerf360_room", "mipnerf360_garden"):
        assert not load_stage_config("jepa_plan_eval", scene).get("fill_missing_goals")
