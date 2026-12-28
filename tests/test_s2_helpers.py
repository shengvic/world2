"""S2 shared helpers (B13, B16): the episode sampler, the context encoder and ``plan_protocol`` are
extracted from the closed-loop planning eval without changing its output (goldens recorded at base
``1d4d1d7`` with S3's stable tie-order line in the CPU renderer applied, see ``tests/s2_golden.py``), and
``replay-check`` re-draws a recorded run's episodes."""

from __future__ import annotations

import copy
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent))
import s2_golden as golden

NEW_PER_GOAL = {"start_full", "goal_full", "yaw0_full"}
# purely additive keys of the planning-validity fix (owner decision 2026-12-07): the goal counts and the
# evaluation status of every planning block, and the stage's headline status and completeness; the golden runs
# complete every sampled goal, so `not_measurable_reason` (written only when none completed) is not among them
NEW_PLANNING = {
    "n_sampled_goals", "n_completed_goals", "n_sampling_skipped_goals", "n_budget_unexecuted_goals",
    "measurable", "evaluation_status",
}  # fmt: skip
# `replay_inputs` (2026-12-12, ADR-048 C3 B) is additive too: what the drive breakdown replays a run with;
# so are `latents_verified` and `latents_reason` (2026-12-28): whether the features' latents were checked against the
# rollouts input and read with their own clip_len and encoder, and why not; and `rollouts_proxy_verified` and
# `rollouts_proxy_reason` (2026-12-28): whether the rollouts input was made from the proxy this stage reads
NEW_STAGE = {
    "planning_status", "complete", "replay_inputs", "latents_verified", "latents_reason",
    "rollouts_proxy_verified", "rollouts_proxy_reason",
}  # fmt: skip


def _new_keys_only_per_goal(old: Any, new: Any) -> None:
    extra = golden.extra_keys(old, new)
    assert extra, "the three per-goal keys are missing"
    for path in extra:
        head, _, key = path.rpartition("/")
        per_goal = key in NEW_PER_GOAL and head.endswith("/per_goal[*]")
        counts = key in NEW_PLANNING and (head == "" or re.fullmatch(r"/planning(_\w+)?", head) is not None)
        stage = key in NEW_STAGE and head == ""
        assert per_goal or counts or stage, f"unexpected new key {path}"


@pytest.fixture(scope="module")
def plain_run() -> dict[str, Any]:
    return golden.strip_timing(golden.simroom_plan_eval(weighted=False))


@pytest.fixture(scope="module")
def weighted_run() -> dict[str, Any]:
    return golden.strip_timing(golden.simroom_plan_eval(weighted=True))


@pytest.fixture(scope="module")
def stage_run(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    return golden.strip_timing(golden.simroom_stage_metrics(tmp_path_factory.mktemp("s2_stage")))


# The values are compared only on the platform the goldens were recorded on (tests/goldens/s2_golden_env.json):
# across platforms the BLAS floats differ and the closed loop amplifies them (see tests/s2_golden.py).
@pytest.mark.slow
def test_plan_eval_unchanged(plain_run: dict[str, Any]) -> None:
    old = json.loads(golden.GOLDEN_PLAIN.read_text())
    golden.compare_values(old, plain_run)
    _new_keys_only_per_goal(old, plain_run)
    expected = {f"/per_goal[*]/{k}" for k in NEW_PER_GOAL} | {f"/{k}" for k in NEW_PLANNING}
    assert {p for p in golden.extra_keys(old, plain_run)} == expected


@pytest.mark.slow
def test_plan_eval_unchanged_weighted(weighted_run: dict[str, Any]) -> None:
    new = weighted_run
    old = json.loads(golden.GOLDEN_WEIGHTED.read_text())
    assert old["cem"]["collision_weight"] == 4.0 and old["metric_goal"]  # the production weights were on
    golden.compare_values(old, new)
    assert golden.extra_keys(old, new) == {f"/per_goal[*]/{k}" for k in NEW_PER_GOAL} | {f"/{k}" for k in NEW_PLANNING}


@pytest.mark.slow
def test_jepa_plan_eval_stage_unchanged(stage_run: dict[str, Any]) -> None:
    new = stage_run
    old = json.loads(golden.GOLDEN_STAGE.read_text())
    golden.compare_values(old, new)
    _new_keys_only_per_goal(old, new)
    blocks = sorted(k for k in old if k == "planning" or k.startswith("planning_"))
    assert len(blocks) >= 2  # the headline and at least one ablation went through plan_protocol
    expected = {f"/{b}/per_goal[*]/{k}" for b in blocks for k in NEW_PER_GOAL}
    expected |= {f"/{b}/{k}" for b in blocks for k in NEW_PLANNING} | {f"/{k}" for k in NEW_STAGE}
    assert golden.extra_keys(old, new) == expected


@pytest.mark.slow
def test_default_blocked_correction_equals_the_golden(stage_run: dict[str, Any]) -> None:
    """The committed config's ``blocked_correction`` is ``head``; the stage under it equals the Task 1 golden,
    and ``planning_success`` with ``blocked_correction="head"`` passed explicitly equals the weighted golden."""
    from world2.stages import load_stage_config

    assert load_stage_config("jepa_plan_eval", "simroom")["blocked_correction"] == "head"
    golden.compare_values(json.loads(golden.GOLDEN_STAGE.read_text()), stage_run)
    from world2.eval.planning_eval import planning_success
    from world2.eval.relocalize import RelocConfig
    from world2.jepa.planner import CemConfig
    from world2.render.backend import CpuSplatRenderer

    room, assets, enc, model = golden._tiny_world()  # the arguments of golden.simroom_plan_eval(weighted=True)
    explicit = planning_success(
        room.program,
        assets,
        CpuSplatRenderer(),
        enc,
        model,
        {"mean": [0.0] * 64, "std": [1.0] * 64},
        n_goals=2,
        max_steps=6,
        image=(64, 48),
        cem=CemConfig(**golden.TINY_CEM, **golden.PRODUCTION_WEIGHTS),
        seed=0,
        context=2,
        clip_len=8,
        localization="deadreckon",
        yaw_source="command",
        backoff_after=3,
        reloc=RelocConfig(every=5),
        blocked_correction="head",
    )
    explicit = golden.strip_timing(explicit)
    golden.compare_values(json.loads(golden.GOLDEN_WEIGHTED.read_text()), explicit)


_GOLDENS = {"plain": golden.GOLDEN_PLAIN, "weighted": golden.GOLDEN_WEIGHTED, "stage": golden.GOLDEN_STAGE}


@pytest.mark.slow
@pytest.mark.parametrize("name", sorted(_GOLDENS))
def test_golden_structure(name: str, request: pytest.FixtureRequest) -> None:
    """On every platform: each golden key is in the new output with a leaf of the same JSON type."""
    golden.assert_structure(json.loads(_GOLDENS[name].read_text()), request.getfixturevalue(f"{name}_run"))


def _env(**over: str) -> dict[str, str]:
    return {**json.loads(golden.ENV_FILE.read_text()), **over}


@pytest.mark.slow
def test_value_tests_skip_on_another_platform(
    monkeypatch: pytest.MonkeyPatch,
    plain_run: dict[str, Any],
    weighted_run: dict[str, Any],
    stage_run: dict[str, Any],
) -> None:
    recorded = golden.env_label(_env())
    other = _env(system=f"not-{_env()['system']}", machine="otherarch")  # foreign to the sidecar, any host
    monkeypatch.setattr(golden, "current_env", lambda: other)
    calls = [
        lambda: test_plan_eval_unchanged(plain_run),
        lambda: test_plan_eval_unchanged_weighted(weighted_run),
        lambda: test_jepa_plan_eval_stage_unchanged(stage_run),
    ]
    for call in calls:
        with pytest.raises(pytest.skip.Exception) as skip:
            call()
        assert recorded in str(skip.value) and golden.env_label(other) in str(skip.value)
    runs = {"plain": plain_run, "weighted": weighted_run, "stage": stage_run}
    for name, path in _GOLDENS.items():  # the structure check still runs and passes
        golden.assert_structure(json.loads(path.read_text()), runs[name])


def test_compare_values_runs_on_the_same_platform_with_other_versions(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Host-independent: a synthetic sidecar, golden and output through ``compare_values``, with ``current_env``
    patched to the sidecar's system/machine and another torch version (no real pipeline output involved)."""
    rec = {"system": "TestOS", "machine": "testarch", "python": "3.0.0", "torch": "1.0.0", "numpy": "1.0.0"}
    cur = {**rec, "torch": "0.0.0+other"}
    env_file = tmp_path / "s2_golden_env.json"
    env_file.write_text(json.dumps(rec))
    monkeypatch.setattr(golden, "ENV_FILE", env_file)
    monkeypatch.setattr(golden, "current_env", lambda: cur)
    old: dict[str, Any] = {"per_goal": [{"final_dist": 2.25, "success": False, "action_trace": [[0.5, -0.25]]}], "n": 2}
    golden.compare_values(old, copy.deepcopy(old))  # compared, not skipped, and equal
    changed = copy.deepcopy(old)
    changed["per_goal"][0]["final_dist"] += 1e-3
    with pytest.raises(AssertionError) as err:
        golden.compare_values(old, changed)
    msg = str(err.value)
    assert "/per_goal[0]/final_dist" in msg
    assert golden.env_label(rec) in msg and golden.env_label(cur) in msg and "tests/s2_golden.py" in msg
    monkeypatch.setattr(golden, "current_env", lambda: {**rec, "machine": "otherarch"})
    with pytest.raises(pytest.skip.Exception, match=r"testarch.*otherarch"):  # another machine: skipped
        golden.compare_values(old, changed)


def test_assert_structure_checks_keys_and_leaf_types() -> None:
    gold = {"a": 1, "b": [0.5, {"c": None, "d": "x"}, True], "e": 2.0}
    golden.assert_structure(gold, {"a": 7, "b": [0.25, {"c": None, "d": "y"}, False], "e": 3.5, "extra": 1})
    with pytest.raises(AssertionError, match="/b\\[1\\]/d: missing"):
        golden.assert_structure(gold, {"a": 1, "b": [0.5, {"c": None}, True], "e": 2.0})
    for bad, where in (
        ({"a": 1.0}, "/a"),
        ({"e": 2}, "/e"),
        ({"b": [0.5, {"c": 0.0, "d": "x"}, True]}, "/b[1]/c"),
        ({"b": [False, {"c": None, "d": "x"}, True]}, "/b[0]"),
        ({"b": {"0": 0.5}}, "/b"),
    ):
        with pytest.raises(AssertionError, match=re.escape(where) + ":"):
            golden.assert_structure(gold, {**gold, **bad})


def test_assert_structure_compares_list_lengths() -> None:
    """[80] a list of another length fails (an empty list cannot pass vacuously); only a per-step trace (a key
    ending in ``_trace``) may differ in length, because the closed loop runs other step counts on other
    platforms."""
    gold = {"per_goal": [{"x": 1.0, "action_trace": [[0.5, 0.5], [0.5, 0.5]], "reloc_trace": [1.0]}]}
    for bad, where in (({"per_goal": []}, "/per_goal"), ({"per_goal": gold["per_goal"] * 2}, "/per_goal")):
        with pytest.raises(AssertionError, match=re.escape(where) + ": length"):
            golden.assert_structure(gold, bad)
    short_step = {"per_goal": [{"x": 2.0, "action_trace": [[0.1, 0.2]], "reloc_trace": []}]}
    golden.assert_structure(gold, short_step)  # traces: other step counts are fine
    with pytest.raises(AssertionError, match=re.escape("/per_goal[0]/action_trace[0]") + ": length"):
        golden.assert_structure(gold, {"per_goal": [{"x": 2.0, "action_trace": [[0.1]], "reloc_trace": []}]})


@pytest.mark.slow
def test_start_full_rounds_to_start(plain_run: dict[str, Any]) -> None:
    for g in plain_run["per_goal"]:
        assert [round(v, 3) for v in g["start_full"]] == g["start"]
        assert [round(v, 3) for v in g["goal_full"]] == g["goal_xy"]
        heading = float(np.arctan2(g["goal_full"][1] - g["start_full"][1], g["goal_full"][0] - g["start_full"][0]))
        assert round(g["yaw0_full"] - heading, 3) == g["yaw_off"]


def _simroom_grid() -> Any:
    from world2.capture.synthetic import SimRoomSpec, make_simroom
    from world2.eval.planning_eval import planning_grid

    room = make_simroom(SimRoomSpec(spacing=0.25, image_w=32, image_h=24, n_ring=4, n_corner=0))
    return planning_grid(room.program)


def test_sample_episodes_matches_the_golden_draws() -> None:
    from world2.eval.planning_eval import Episode, sample_episodes

    eps = sample_episodes(_simroom_grid(), 2, 0, 0.8, 1.0, 3.0)
    old = json.loads(golden.GOLDEN_PLAIN.read_text())["per_goal"]
    assert len(eps) == 2 and all(isinstance(e, Episode) for e in eps)
    for e, g in zip(eps, old, strict=True):
        assert e is not None and e.goal == g["goal"]
        assert [round(float(v), 3) for v in e.start] == g["start"]
        assert [round(float(v), 3) for v in e.goal_xy] == g["goal_xy"]
        assert round(e.yaw0 - e.heading, 3) == g["yaw_off"] and len(e.path) >= 2
    with pytest.raises(AttributeError):
        eps[0].yaw0 = 0.0  # type: ignore[misc,union-attr]  # frozen


def test_sample_episodes_with_goals_draws_only_the_yaw() -> None:
    from world2.eval.planning_eval import sample_episodes

    grid = _simroom_grid()
    free = sample_episodes(grid, 2, 3, 0.0, 1.0, 3.0)
    pairs = [(e.start, e.goal_xy) for e in free if e is not None]
    walled = (np.array([-50.0, -50.0]), np.array([50.0, 50.0]))  # off the grid: no A* path, skipped
    eps = sample_episodes(grid, 99, 7, 0.8, 1.0, 3.0, goals=[pairs[0], walled, pairs[1]])
    assert len(eps) == 3 and eps[1] is None
    rng = np.random.default_rng(7)  # one draw per kept episode, nothing for the pair or the skipped goal
    for e, (s, g) in zip((eps[0], eps[2]), (pairs[0], pairs[1]), strict=True):
        assert e is not None and np.array_equal(e.start, s) and np.array_equal(e.goal_xy, g)
        heading = float(np.arctan2(g[1] - s[1], g[0] - s[0]))
        assert e.heading == heading and e.yaw0 == heading + float(rng.uniform(-0.8, 0.8))
    assert [e.goal for e in eps if e is not None] == [0, 2]


def test_sample_episodes_logs_the_skipped_goals(caplog: pytest.LogCaptureFixture) -> None:
    """Skipped goals are logged with the requested and skipped counts; when no episode is left a second warning
    says every success rate is then a reading from zero episodes (log only: the draw is unchanged)."""
    import logging

    from world2.eval.planning_eval import sample_episodes
    from world2.sim.occupancy import OccupancyGrid

    def warnings() -> list[str]:
        return [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]

    grid = _simroom_grid()
    with caplog.at_level(logging.INFO, logger="world2"):
        sample_episodes(grid, 2, 0, 0.8, 1.0, 3.0)
    assert not [m for m in warnings() if "requested" in m]  # nothing skipped: no count line

    free = sample_episodes(grid, 2, 3, 0.0, 1.0, 3.0)
    pairs = [(e.start, e.goal_xy) for e in free if e is not None]
    walled = (np.array([-50.0, -50.0]), np.array([50.0, 50.0]))
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="world2"):
        eps = sample_episodes(grid, 99, 7, 0.8, 1.0, 3.0, goals=[pairs[0], walled, pairs[1]])
    assert sum(e is None for e in eps) == 1
    assert any("3 goals requested" in m and "1 skipped" in m for m in warnings()), warnings()
    assert not [m for m in warnings() if "zero episodes" in m]

    tiny = OccupancyGrid(origin=np.zeros(2), resolution=0.1, occupied=np.zeros((4, 4), dtype=bool))  # 0.4 m across
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="world2"):
        eps = sample_episodes(tiny, 5, 0, 0.8, 1.0, 3.0)  # no pair can be 1 m apart
    assert eps == [None] * 5
    assert any("5 goals requested" in m and "5 skipped" in m for m in warnings()), warnings()
    assert any("zero episodes" in m and "success rate" in m for m in warnings()), warnings()


def _draw(grid: Any, seed: int = 3, n: int = 6, **kw: Any) -> list[Any]:
    from world2.eval.planning_eval import sample_episodes

    return sample_episodes(grid, n, seed, 0.8, 1.0, 3.0, **kw)


def _same_episode(a: Any, b: Any) -> bool:
    return (
        a.goal == b.goal
        and np.array_equal(a.start, b.start)
        and np.array_equal(a.goal_xy, b.goal_xy)
        and a.yaw0 == b.yaw0
        and a.heading == b.heading
    )


def test_sample_episodes_exclude_none_is_the_plain_draw() -> None:
    grid = _simroom_grid()
    plain, none = _draw(grid), _draw(grid, exclude=None)
    assert len(plain) == len(none) == 6
    assert all(_same_episode(a, b) for a, b in zip(plain, none, strict=True) if a is not None and b is not None)
    assert [e is None for e in plain] == [e is None for e in none]


def test_sample_episodes_exclude_rejects_the_pair_and_keeps_the_prefix() -> None:
    from world2.eval.planning_eval import episode_key

    grid = _simroom_grid()
    plain = _draw(grid)
    k = 2
    assert plain[k] is not None
    ex = {episode_key(plain[k].start, plain[k].goal_xy)}
    got = _draw(grid, exclude=ex)
    assert len(got) == 6 and {e.goal for e in got if e is not None} <= set(range(6))
    assert all(e is None or episode_key(e.start, e.goal_xy) not in ex for e in got)
    assert all(_same_episode(a, b) for a, b in zip(plain[:k], got[:k], strict=True) if a is not None)
    assert got[k] is None or not _same_episode(plain[k], got[k])
    again = _draw(grid, exclude=ex)
    assert all(_same_episode(a, b) for a, b in zip(got, again, strict=True) if a is not None and b is not None)
    assert [e is None for e in got] == [e is None for e in again]


def test_sample_episodes_exclude_of_an_undrawn_key_changes_nothing() -> None:
    grid = _simroom_grid()
    plain = _draw(grid)
    got = _draw(grid, exclude={(9.0, 9.0, 8.0, 8.0)})
    assert all(_same_episode(a, b) for a, b in zip(plain, got, strict=True) if a is not None and b is not None)


def test_sample_episodes_exclude_with_goals_raises() -> None:
    grid = _simroom_grid()
    pairs = [(e.start, e.goal_xy) for e in _draw(grid, n=2) if e is not None]
    with pytest.raises(ValueError, match="exclude"):
        _draw(grid, goals=pairs, exclude={(0.0, 0.0, 1.0, 1.0)})


def test_sampler_and_check_disjoint_share_one_key() -> None:
    """A draw with ``exclude=keys(tuning)`` passes ``check_disjoint``, where the plain draw fails it. The SimRoom grid
    has no natural cross-seed collision within a small search, so the collision is built directly: the tuning set is
    the plain draw of the evaluation seed itself (a plain redraw repeats every pair)."""
    from world2.eval.blocked_motion import check_disjoint
    from world2.eval.planning_eval import episode_keys

    grid = _simroom_grid()
    tuning = _draw(grid, seed=0)
    ev_seed = 3
    plain = _draw(grid, seed=ev_seed)
    tuning_colliding = plain  # the tuning set equals the plain evaluation draw
    with pytest.raises(ValueError, match="disjoint"):
        check_disjoint(tuning_colliding, plain)
    got = _draw(grid, seed=ev_seed, exclude=episode_keys(tuning_colliding))
    check_disjoint(tuning_colliding, got)
    assert episode_keys([None, tuning[0]]) == episode_keys([tuning[0]])


@pytest.mark.slow
def test_planning_success_runs_the_handed_episode_list() -> None:
    from world2.eval.planning_eval import planning_grid, planning_success, sample_episodes
    from world2.eval.relocalize import RelocConfig
    from world2.jepa.planner import CemConfig
    from world2.render.backend import CpuSplatRenderer

    room, assets, enc, model = golden._tiny_world()
    cem = CemConfig(**golden.TINY_CEM)
    norm = {"mean": [0.0] * 64, "std": [1.0] * 64}

    def run(**kw: Any) -> dict[str, Any]:
        return planning_success(
            room.program,
            assets,
            CpuSplatRenderer(),
            enc,
            model,
            norm,
            max_steps=4,
            image=(64, 48),
            cem=cem,
            context=2,
            clip_len=8,
            localization="deadreckon",
            yaw_source="command",
            backoff_after=3,
            reloc=RelocConfig(every=5),
            **kw,
        )

    eps = sample_episodes(planning_grid(room.program), 2, 0, 0.8, 1.0, 3.0)
    own = run(n_goals=2, seed=0)
    handed = run(n_goals=99, seed=12345, episodes=eps)  # n_goals and seed play no part when the list is handed in
    assert [(r["goal"], r["start_full"], r["goal_full"]) for r in handed["per_goal"]] == [
        (e.goal, [float(v) for v in e.start], [float(v) for v in e.goal_xy]) for e in eps if e is not None
    ]
    as_json = lambda out: json.dumps(golden.strip_timing(out), sort_keys=True, default=str)  # noqa: E731  # NaN != NaN
    assert as_json(own) == as_json(handed)
    with pytest.raises(ValueError, match="episodes"):
        run(episodes=eps, goals=[(eps[0].start, eps[0].goal_xy)])  # type: ignore[union-attr]


def test_encode_context_pads_short_history_and_normalises() -> None:
    from world2.eval.planning_eval import encode_context
    from world2.jepa.encoder import TinyEncoder
    from world2.jepa.features import frames_to_tensor

    enc = TinyEncoder()
    rng = np.random.default_rng(0)
    frames = [rng.integers(0, 255, (48, 64, 3), dtype=np.uint8) for _ in range(3)]
    acts = [np.array([0.5, -0.25], np.float32), np.array([1.0, 0.0], np.float32)]
    norm = {"mean": [0.1] * 64, "std": [2.0] * 64}
    out = encode_context(enc, frames, acts, 2, enc.tubelet, 8, norm)
    clip = np.stack([frames[0]] * 5 + frames)  # the first view at rest fills the clip
    want = (enc.encode(frames_to_tensor(clip)[None])[0][-2:] - 0.1) / 2.0
    assert torch.equal(out.z_ctx, want)
    assert out.info["observed_frames"] == 3 and out.info["padded_frames"] == 5
    assert out.info["normalized_rms"] == float(want.float().square().mean().sqrt())
    # context 2, tubelet 2: one past step = the mean of the first tubelet's actions (zero-padded)
    assert out.past is not None and out.past.shape == (1, 2)
    assert torch.allclose(out.past[0], torch.tensor([0.25, -0.125]))
    one = encode_context(enc, frames, acts, 1, enc.tubelet, 8, None)
    assert one.past is None and one.z_ctx.shape[0] == 1


def test_plan_protocol_rejects_an_unknown_correction() -> None:
    from world2.stages import plan_protocol

    kw: dict[str, Any] = dict(seed=0, n_goals=1, context=2)
    with pytest.raises(ValueError, match="correction"):
        plan_protocol(None, None, None, None, None, None, None, {}, None, correction="maybe", **kw)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="probe"):
        plan_protocol(None, None, None, None, None, None, None, {}, None, probe={"actions": []}, **kw)  # type: ignore[arg-type]


def test_plan_protocol_refuses_a_protocol_that_disagrees() -> None:
    """``correction`` is the only carrier of the correction and ``cfg`` of the back-off speed: a protocol (a
    ``build_arm`` result or a merged ablation) that says otherwise raises before any episode runs."""
    from types import SimpleNamespace

    from world2.eval import blocked_motion as bm
    from world2.stages import plan_protocol

    kw: dict[str, Any] = dict(seed=0, n_goals=1, context=2)
    ctx = SimpleNamespace(cfg={"backoff_speed": -0.5})
    args: tuple[Any, ...] = (None, None, None, None, None, None)
    with pytest.raises(ValueError, match=r"blocked_correction.*'none'.*'head'"):
        plan_protocol(ctx, *args, {"blocked_correction": "none"}, None, **kw)  # type: ignore[arg-type]
    proto, _ = bm.build_arm({"localization": "deadreckon"}, {}, "nohead")
    with pytest.raises(ValueError, match="blocked_correction"):
        plan_protocol(ctx, *args, proto, None, **kw)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=r"backoff_speed.*-0\.25.*-0\.5"):
        plan_protocol(ctx, *args, {"backoff_speed": -0.25}, None, **kw)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="backoff_speed"):  # absent from cfg: the stage's default -0.5
        plan_protocol(SimpleNamespace(cfg={}), *args, {"backoff_speed": -0.25}, None, **kw)  # type: ignore[arg-type]
    # agreeing keys pass the check (and fail later, on the missing protocol keys, not on the check)
    with pytest.raises(KeyError, match="image"):
        plan_protocol(ctx, *args, {"blocked_correction": "none", "backoff_speed": -0.5}, None, correction="none", **kw)  # type: ignore[arg-type]


def _replay_fixture(tmp_path: Path) -> tuple[Path, Path, str]:
    """A recorded run's trace (metrics.json + manifest.json) whose goals come from the plain golden,
    and the SimRoom proxy it was drawn on."""
    from world2.common.paths import Workspace

    ws = Workspace(tmp_path / "ws")
    golden._write_proxy(ws, "simroom")
    old = json.loads(golden.GOLDEN_PLAIN.read_text())
    trace = tmp_path / "trace"
    trace.mkdir()
    keep = ("goal", "start", "goal_xy", "yaw_off")
    metrics = {"planning": {"per_goal": [{k: g[k] for k in keep} for g in old["per_goal"]]}}
    (trace / "metrics.json").write_text(json.dumps(metrics))
    (trace / "manifest.json").write_text(json.dumps({"config": {"yaw_noise": 0.8, "coverage_mask": False}}))
    sha = hashlib.sha256((trace / "metrics.json").read_bytes()).hexdigest()
    return trace / "metrics.json", ws.stage_dir("proxy", "simroom", create=False), sha


def test_replay_check_reproduces_and_rejects(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from world2.eval.blocked_motion import main

    trace, proxy, sha = _replay_fixture(tmp_path)
    base = ["replay-check", "--trace", str(trace), "--seed", "0", "--n-goals", "2", "--proxy", str(proxy)]
    assert main([*base, "--sha256", sha]) == 0
    assert "2 / 2 goals match" in capsys.readouterr().out
    assert main([*base, "--sha256", "0" * 64]) != 0  # the trace is not the audited one
    assert "sha256" in capsys.readouterr().out
    assert main([*base[:4], "1", *base[5:], "--sha256", sha]) == 1  # another seed draws other episodes
    data = json.loads(trace.read_text())
    data["planning"]["per_goal"][1]["yaw_off"] += 0.001
    trace.write_text(json.dumps(data))
    sha2 = hashlib.sha256(trace.read_bytes()).hexdigest()
    assert main([*base, "--sha256", sha2]) != 0
    assert "goal 1" in capsys.readouterr().out


def test_replay_check_seed_defaults_to_the_manifest(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """[65] without ``--seed`` the replay uses the run's own seed (``manifest.json`` ``config.seed``), never 0."""
    from world2.eval.blocked_motion import main

    trace, proxy, sha = _replay_fixture(tmp_path)
    base = ["replay-check", "--trace", str(trace), "--n-goals", "2", "--proxy", str(proxy), "--sha256", sha]
    assert main(base) == 0  # no seed in the manifest: the stage's default, 0
    assert "(seed 0," in capsys.readouterr().out
    man = trace.parent / "manifest.json"
    man.write_text(json.dumps({"config": {**json.loads(man.read_text())["config"], "seed": 1}}))
    assert main(base) == 1  # the run says seed 1: its draw is not the golden's
    assert "(seed 1," in capsys.readouterr().out
    assert main([*base, "--seed", "0"]) == 0  # an explicit seed still wins


def test_replay_check_counts_goals_over_every_block(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """[66] the "N / M" line counts a goal as matching only when no block (ablations included) disagrees on it,
    and a replayed goal missing from the trace is one goal that does not match, not a goal off the matching ones."""
    from world2.eval.blocked_motion import main

    trace, proxy, _sha = _replay_fixture(tmp_path)
    base = ["replay-check", "--trace", str(trace), "--seed", "0", "--n-goals", "2", "--proxy", str(proxy)]
    data = json.loads(trace.read_text())

    def run(d: dict[str, Any]) -> tuple[int, str]:
        trace.write_text(json.dumps(d))
        rc = main([*base, "--sha256", hashlib.sha256(trace.read_bytes()).hexdigest()])
        return rc, capsys.readouterr().out

    abl = copy.deepcopy(data)
    abl["planning_noreloc"] = copy.deepcopy(data["planning"])
    abl["planning_noreloc"]["per_goal"][0]["yaw_off"] += 0.001
    rc, out = run(abl)
    assert rc == 1 and "planning_noreloc goal 0" in out and "1 / 2 goals match" in out
    missing = copy.deepcopy(data)
    missing["planning"]["per_goal"] = [g for g in data["planning"]["per_goal"] if g["goal"] != 1]
    rc, out = run(missing)
    assert rc == 1 and "planning goal 1: replayed, but not in the trace" in out and "1 / 2 goals match" in out
    rc, out = run(data)
    assert rc == 0 and "2 / 2 goals match" in out


@pytest.mark.slow
def test_cached_head_arm_equals_the_weighted_golden() -> None:
    """The head arm with the next-encoding cache on (the closed loop's only path) reproduces the weighted golden
    and still calls the encoder once for the goal latent plus once per executed step."""
    from world2.eval.planning_eval import planning_success
    from world2.eval.relocalize import RelocConfig
    from world2.jepa.planner import CemConfig
    from world2.render.backend import CpuSplatRenderer

    class Counting(type(golden._tiny_world()[2])):  # TinyEncoder
        calls = 0

        def encode(self, frames: torch.Tensor) -> torch.Tensor:
            self.calls += 1
            return super().encode(frames)

    room, assets, _enc, model = golden._tiny_world()
    enc = Counting()
    out = planning_success(
        room.program, assets, CpuSplatRenderer(), enc, model, {"mean": [0.0] * 64, "std": [1.0] * 64},
        n_goals=2, max_steps=6, image=(64, 48), cem=CemConfig(**golden.TINY_CEM, **golden.PRODUCTION_WEIGHTS),
        seed=0, context=2, clip_len=8, localization="deadreckon", yaw_source="command", backoff_after=3,
        reloc=RelocConfig(every=5), blocked_correction="head",
    )  # fmt: skip
    out = golden.strip_timing(out)
    golden.compare_values(json.loads(golden.GOLDEN_WEIGHTED.read_text()), out)
    assert enc.calls == sum(1 + len(r["action_trace"]) for r in out["per_goal"])


def test_planning_distances_have_one_source() -> None:
    """[65] the episode distance band lives in ``planning_eval`` only: ``planning_success`` defaults to it and
    ``blocked_motion`` holds no copy."""
    import inspect

    from world2.eval import blocked_motion as bm
    from world2.eval import planning_eval as pe

    assert (pe.MIN_DIST, pe.MAX_DIST) == (1.0, 3.0)
    params = inspect.signature(pe.planning_success).parameters
    assert params["min_dist"].default == pe.MIN_DIST and params["max_dist"].default == pe.MAX_DIST
    assert not hasattr(bm, "MIN_DIST") and not hasattr(bm, "MAX_DIST")
