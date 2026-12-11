"""S2 counterfactual blocked probe (§6.1; plan rulings D2–D5, D11): the batched first-step score, its
simulator-truth labels, the per-step trace and ``probe_metrics``."""

from __future__ import annotations

import copy
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from world2.common.config import load_yaml
from world2.eval import blocked_motion as bm
from world2.eval.planning_eval import PROBE_CLASSES, planning_grid, probe_classes, step_blocked_fraction
from world2.eval.reliability import probe_metrics
from world2.jepa.encoder import TinyEncoder
from world2.jepa.planner import CemConfig, evaluate_sequence, probe_first_step
from world2.jepa.predictor import ActionConditionedPredictor, PredictorConfig
from world2.sim.occupancy import OccupancyGrid
from world2.sim.robots import DiffDriveController
from world2.stages import load_stage_config

sys.path.insert(0, str(Path(__file__).parent))
import s2_golden as golden

PANEL = np.asarray(load_yaml(Path(__file__).parents[1] / "configs" / "blocked_motion.yaml")["probe"]["actions"])


def _step(p: list[float], frac: list[float], step: int = 0, backoff: bool = False) -> dict[str, Any]:
    return {"step": step, "probe_p": p, "probe_blocked_frac": frac, "is_backoff": backoff, "true_pose": [0.0, 0.0, 0.0]}


def _episode(goal: int, steps: list[dict[str, Any]], classes: list[str]) -> dict[str, Any]:
    k = len(classes)
    return {"goal": goal, "probe_panel": [[0.5, 0.0]] * k, "probe_classes": classes, "probe_trace": steps}


# S2-A1: two episodes, a K = 2 panel (one forward, one reverse action), one step each.
#   goal 0: p = [0.9, 0.4],       blocked fraction = [1.0, 0.0]   -> positive 0.9, negative 0.4
#   goal 1: p = [0.3, 1.2339e-4], blocked fraction = [0.75, 0.0]  -> positive 0.3, negative 1.2339e-4
LITERAL = [
    _episode(0, [_step([0.9, 0.4], [1.0, 0.0])], ["forward", "reverse"]),
    _episode(1, [_step([0.3, 1.2339e-4], [0.75, 0.0])], ["forward", "reverse"]),
]


# ---------------------------------------------------------------- the panel


def test_panel_is_d4() -> None:
    assert PANEL.shape == (14, 2)
    forward = {(v, w) for v in (0.33, 0.67, 1.0) for w in (0.0, 0.5, -0.5)}
    want = forward | {(0.0, 1.0), (0.0, -1.0)} | {(-0.5, w) for w in (0.0, 0.5, -0.5)}
    assert {(float(v), float(w)) for v, w in PANEL} == want
    classes = probe_classes(PANEL)
    assert [classes.count(c) for c in PROBE_CLASSES] == [9, 2, 3]


# ---------------------------------------------------------------- S2-A1 metrics on a literal trace


def test_literal_trace_metrics() -> None:
    m = probe_metrics(LITERAL, n_boot=200)
    # AUROC: positives {0.9, 0.3} vs negatives {0.4, 1.2339e-4}: 0.9 beats both, 0.3 beats 1.2339e-4 only -> 3/4
    assert m["auroc"] == pytest.approx(0.75)
    # at threshold 0.5 only 0.9 is predicted blocked: tp 1, fp 0, fn 1
    assert m["recall"] == pytest.approx(0.5)
    assert m["precision"] == pytest.approx(1.0)
    # ranking 0.9 P, 0.4 N, 0.3 P, 1.2e-4 N: AP = (1/1 + 2/3) / 2
    assert m["ap"] == pytest.approx(5 / 6)
    assert (m["n_pairs"], m["n_pos"], m["n_goals_pos"]) == (4, 2, 2)
    assert m["by_class"]["forward"]["n_pos"] == 2 and m["by_class"]["reverse"]["n_pos"] == 0
    assert m["by_class"]["reverse"]["auroc"] is None and m["by_class"]["reverse"]["recall"] is None
    json.dumps(m)  # serialisable as it stands


def test_unrounded_probability_survives_json() -> None:
    back = json.loads(json.dumps(LITERAL))
    assert back[1]["probe_trace"][0]["probe_p"][1] == 1.2339e-4
    assert probe_metrics(back, n_boot=50) == probe_metrics(LITERAL, n_boot=50)


# ---------------------------------------------------------------- undefined metrics and support


def test_undefined_metrics_are_null() -> None:
    no_pos = [_episode(0, [_step([0.9, 0.1], [0.0, 0.0])], ["forward", "turn"])]
    m = probe_metrics(no_pos, n_boot=20)
    assert m["auroc"] is None and m["ap"] is None and m["recall"] is None
    assert m["precision"] == pytest.approx(0.0)  # one predicted positive, wrong
    no_pred = [_episode(0, [_step([0.2, 0.1], [1.0, 0.0])], ["forward", "turn"])]
    m = probe_metrics(no_pred, n_boot=20)
    assert m["precision"] is None and m["recall"] == pytest.approx(0.0) and m["auroc"] == pytest.approx(1.0)
    assert m["status"] == "pending"


def test_support_minima_give_pending_with_shortfall() -> None:
    m = probe_metrics(LITERAL, n_boot=50)
    assert m["status"] == "pending"
    assert m["shortfall"]["n_pos"] == {"have": 2, "need": 200}
    assert m["shortfall"]["n_goals_pos"] == {"have": 2, "need": 10}
    assert m["by_class"]["reverse"]["status"] == "pending"
    # the same data meets lowered minima: measured, no shortfall
    m = probe_metrics(LITERAL, n_boot=50, min_pos=2, min_goals=2, min_rev_pos=0, min_rev_goals=0)
    assert m["status"] == "measured" and m["shortfall"] is None


def test_bootstrap_over_goals() -> None:
    rng = np.random.default_rng(1)
    eps = []
    for g in range(12):
        steps = []
        for s in range(5):
            frac = (rng.random(4) < 0.4).astype(float)
            p = np.clip(0.6 * frac + 0.5 * rng.random(4), 0, 1)
            steps.append(_step(p.tolist(), frac.tolist(), step=s))
        eps.append(_episode(g, steps, ["forward", "forward", "turn", "reverse"]))
    a, b = probe_metrics(eps, n_boot=300, seed=0), probe_metrics(eps, n_boot=300, seed=0)
    assert a == b  # deterministic per seed
    for key in ("auroc", "ap", "recall", "precision"):
        lo, hi = a["ci95"][key]
        assert lo <= a[key] <= hi
        assert a["n_invalid"][key] <= 15
    # an interval with more than 5 % invalid replicates is null: two goals, one holding every positive
    m = probe_metrics(LITERAL[:1] + [_episode(1, [_step([0.1, 0.2], [0.0, 0.0])], ["forward", "reverse"])], n_boot=200)
    assert m["n_invalid"]["recall"] > 10 and m["ci95"]["recall"] is None


def test_pool_over_different_episode_lists_is_refused() -> None:
    """[93]: the bootstrap clusters by goal id, so a pool may only join runs over one episode list. Rows that
    carry their episode (start, goal, start yaw) and disagree under one goal id are refused, not merged."""

    def run(start: list[float]) -> list[dict[str, Any]]:
        eps = copy.deepcopy(LITERAL)
        for ep in eps:
            ep.update(start_full=start, goal_full=[1.0, float(ep["goal"])], yaw0_full=0.0)
        return eps

    same = probe_metrics(run([0.0, 0.0]) + run([0.0, 0.0]), n_boot=20)
    assert same["n_goals"] == 2 and same["n_pairs"] == 8  # one episode list, run twice: two clusters
    with pytest.raises(ValueError, match="goal 0"):
        probe_metrics(run([0.0, 0.0]) + run([2.0, 0.0]), n_boot=20)
    # rows without the episode keys (``load_trace`` rows) are clustered by goal id as before
    assert probe_metrics(LITERAL + LITERAL, n_boot=20)["n_goals"] == 2


# ---------------------------------------------------------------- the batched probe function (D3)


def _model() -> ActionConditionedPredictor:
    torch.manual_seed(0)
    return ActionConditionedPredictor(PredictorConfig(d_model=32, n_layers=1, n_heads=4)).eval()


def test_probe_first_step_equals_evaluate_sequence() -> None:
    model = _model()
    g = torch.Generator().manual_seed(3)
    z_ctx = torch.randn(2, 16, 64, generator=g)
    past = torch.randn(1, 2, generator=g).clamp(-1, 1)
    cfg = CemConfig(horizon=3)
    for past_actions in (past.numpy(), None):
        with torch.no_grad():
            p, z1 = probe_first_step(model, z_ctx, PANEL, past_actions)
        assert p.dtype == np.float64 and p.shape == (14,) and z1.shape == (14, 16, 64)
        pt = torch.from_numpy(past_actions) if past_actions is not None else None
        for k, a in enumerate(PANEL):
            one = torch.from_numpy(a[None].astype(np.float32))
            with torch.no_grad():
                h1 = evaluate_sequence(model, z_ctx, one, cfg, pt)
                tail = torch.tensor([[0.2, -0.7], [-1.0, 1.0]], dtype=torch.float32)
                h3 = evaluate_sequence(model, z_ctx, torch.cat([one, tail]), cfg, pt)
            assert h1.blocked is not None and h3.blocked is not None
            assert abs(p[k] - float(h1.blocked[0])) < 1e-6
            assert abs(float(h1.blocked[0]) - float(h3.blocked[0])) < 1e-6  # horizon 1 = first step of horizon 3


def test_probe_first_step_pads_short_past_actions_with_zeros_in_front() -> None:
    """[95] with C = 4 the model gets C - 1 = 3 past actions per panel row: one given action lands last, after
    two zero rows; ``None`` gives three zero rows; a longer history keeps its last three; the panel action is
    the C-th."""
    model = _model()
    seen: list[torch.Tensor] = []
    real = model.rollout_heads

    def spy(z: torch.Tensor, acts: torch.Tensor) -> Any:
        seen.append(acts.detach().clone())
        return real(z, acts)

    model.rollout_heads = spy  # type: ignore[method-assign]
    z_ctx = torch.zeros(4, 16, 64)
    panel = np.asarray([[0.5, 0.25], [-0.5, 1.0]])
    zero = [0.0, 0.0]
    cases = (
        (np.asarray([[0.75, -0.25]]), [zero, zero, [0.75, -0.25]]),
        (None, [zero, zero, zero]),
        (np.asarray([[1.0, 1.0], [0.5, 0.5], [0.25, 0.25], [-1.0, 0.5]]), [[0.5, 0.5], [0.25, 0.25], [-1.0, 0.5]]),
    )
    for past, want in cases:
        probe_first_step(model, z_ctx, panel, past)
        acts = seen.pop()
        assert acts.shape == (2, 4, 2)
        for k in range(2):
            assert acts[k, :3].tolist() == want
            assert acts[k, 3].tolist() == panel[k].tolist()


def test_probe_first_step_needs_a_blocked_head() -> None:
    torch.manual_seed(0)
    model = ActionConditionedPredictor(PredictorConfig(d_model=32, n_layers=1, n_heads=4, blocked_head=False))
    with pytest.raises(ValueError, match="blocked head"):
        probe_first_step(model, torch.zeros(2, 16, 64), PANEL, None)


# ---------------------------------------------------------------- labels (D5, S2-A3)


def _independent_label(grid: OccupancyGrid, pos: np.ndarray, yaw: float, a: np.ndarray, tb: int, fps: int) -> float:
    """The executor of ``planning_success`` restated: ``tb`` sub-steps, the move refused on an occupied cell."""
    c = DiffDriveController()
    v, w = float(a[0]) * c.max_v, float(a[1]) * c.max_w
    dt = 1.0 / fps
    p, y, refused = np.array([pos[0], pos[1], 0.0]), float(yaw), 0
    for _ in range(tb):
        y2 = y + w * dt
        mid = y + 0.5 * w * dt
        q = np.array([p[0] + v * math.cos(mid) * dt, p[1] + v * math.sin(mid) * dt, 0.0])
        if grid.is_free(q[:2]):
            p = q
        else:
            refused += 1
        y = (y2 + math.pi) % (2 * math.pi) - math.pi
    return refused / tb


def _wall_grid() -> OccupancyGrid:
    """4 m × 4 m of 0.1 m cells, a wall at x ≥ 3.0, inflated like ``planning_grid`` (radius 0.3 + 0.05)."""
    occ = np.zeros((40, 40), bool)
    occ[:, 30:] = True
    occ[0, :] = occ[-1, :] = occ[:, 0] = True
    return OccupancyGrid(np.zeros(2), 0.1, occ).inflated(0.35)


def test_labels_equal_independent_loop() -> None:
    grid = _wall_grid()
    rng = np.random.default_rng(0)
    for _ in range(300):
        pos = rng.uniform(0.0, 4.0, 2)
        yaw = float(rng.uniform(-math.pi, math.pi))
        a = PANEL[rng.integers(len(PANEL))]
        tb = int(rng.integers(1, 4))
        got = step_blocked_fraction(grid, pos, yaw, float(a[0]), float(a[1]), tb, 1.0 / 12)
        assert got == _independent_label(grid, pos, yaw, a, tb, 12)


def test_forward_into_wall_is_blocked_and_open_floor_is_not() -> None:
    grid = _wall_grid()
    near = np.array([2.9, 2.0])  # 0.1 m from the wall face at x = 3.0, facing it
    assert step_blocked_fraction(grid, near, 0.0, 1.0, 0.0, 2, 1.0 / 12) == 1.0
    assert step_blocked_fraction(grid, np.array([1.5, 2.0]), 0.0, 1.0, 0.0, 2, 1.0 / 12) == 0.0
    # at the free region's edge the second sub-step is refused only
    # the inflated band starts at x = 2.6: the first sub-step ends at 2.567, the second at 2.633
    edge = np.array([2.5, 2.0])
    assert grid.is_free(edge + [1 / 15, 0.0]) and not grid.is_free(edge + [2 / 15, 0.0])
    assert step_blocked_fraction(grid, edge, 0.0, 1.0, 0.0, 2, 1.0 / 12) == 0.5


# ---------------------------------------------------------------- the closed loop with the probe (D2)


def _run(probe: dict[str, Any] | None) -> tuple[dict[str, Any], Any]:
    from world2.eval.planning_eval import planning_success
    from world2.eval.relocalize import RelocConfig
    from world2.render.backend import CpuSplatRenderer

    room, assets, enc, model = golden._tiny_world()
    out = planning_success(
        room.program,
        assets,
        CpuSplatRenderer(),
        enc,
        model,
        {"mean": [0.0] * 64, "std": [1.0] * 64},
        n_goals=1,
        max_steps=6,
        image=(64, 48),
        cem=CemConfig(**golden.TINY_CEM),
        seed=1,  # on the recording host this goal has a blocked move and a back-off
        context=2,
        clip_len=8,
        localization="deadreckon",
        yaw_source="command",
        backoff_after=1,
        reloc=RelocConfig(every=5),
        probe=probe,
    )
    return golden.strip_timing(out), room


@pytest.fixture(scope="module")
def probed() -> tuple[dict[str, Any], Any]:
    return _run({"actions": PANEL.tolist()})


PROBE_KEYS = {"probe_panel", "probe_classes", "probe_trace"}


@pytest.mark.slow
def test_probe_does_not_change_the_run(probed: tuple[dict[str, Any], Any]) -> None:
    with_probe, _ = probed
    without, _ = _run(None)
    assert not PROBE_KEYS & set(without["per_goal"][0])
    stripped = copy.deepcopy(with_probe)
    for row in stripped["per_goal"]:
        assert set(row) >= PROBE_KEYS
        for k in PROBE_KEYS:
            del row[k]
    stripped.pop("probe", None)
    assert json.dumps(stripped, sort_keys=True) == json.dumps(without, sort_keys=True)


@pytest.mark.slow
def test_probe_trace_and_labels_match_the_executor(probed: tuple[dict[str, Any], Any]) -> None:
    out, room = probed
    row = out["per_goal"][0]
    assert row["probe_panel"] == PANEL.tolist() and row["probe_classes"] == probe_classes(PANEL)
    trace = row["probe_trace"]
    assert len(trace) == len(row["action_trace"]) == len(row["blocked_true_trace"]) > 0
    grid = planning_grid(room.program)
    for t, a, truth in zip(trace, row["action_trace"], row["blocked_true_trace"], strict=True):
        assert len(t["probe_p"]) == len(t["probe_blocked_frac"]) == 14 and len(t["true_pose"]) == 3
        assert all(isinstance(x, float) and 0.0 <= x <= 1.0 for x in t["probe_p"])
        pose = np.asarray(t["true_pose"])
        # the label of the executed action, from the recorded true pose, equals what the executor did
        assert step_blocked_fraction(grid, pose[:2], float(pose[2]), a[0], a[1], 2, 1.0 / 12) == truth
        for k, frac in enumerate(t["probe_blocked_frac"]):
            assert frac == _independent_label(grid, pose[:2], float(pose[2]), PANEL[k], 2, 12)
    assert any(t["is_backoff"] for t in trace) == (row["n_backoffs"] > 0)
    for t, a in zip(trace, row["action_trace"], strict=True):
        if t["is_backoff"]:  # a back-off step executes the reverse override, and is probed too
            assert a == [-0.5, 0.0]
    assert json.loads(json.dumps(trace)) == trace  # unrounded float64 survives json
    m = probe_metrics(out["per_goal"], n_boot=50)
    assert m["n_pairs"] == 14 * len(trace) and m["status"] == "pending"


# ---------------------------------------------------------------- arms and the correction switch (D6, S2-A2, S2-A4)

PROTOCOL: dict[str, Any] = {
    "localization": "deadreckon",
    "yaw_source": "command",
    "reloc_every": 5,
    "backoff_after": 3,
    "image": [64, 48],
}


def test_arms_are_d6() -> None:
    assert bm.ARMS == {
        "head": {"blocked_weight": 2.0, "blocked_correction": "head"},
        "nohead": {"blocked_weight": 0.0, "blocked_correction": "none"},
        "posterior": {"blocked_weight": 0.0, "blocked_correction": "posterior"},
        "costonly": {"blocked_weight": 2.0, "blocked_correction": "none"},
    }
    assert sorted(bm.ARM_PRIORITY, key=bm.ARM_PRIORITY.__getitem__) == ["head", "nohead", "posterior", "costonly"]


def test_build_arm_resolves_cem_and_protocol() -> None:
    cem_in = {**golden.TINY_CEM, **golden.PRODUCTION_WEIGHTS, "not_a_cem_field": 1}
    for arm, over in bm.ARMS.items():
        proto, cem = bm.build_arm(PROTOCOL, cem_in, arm)
        assert isinstance(cem, CemConfig) and cem.blocked_weight == over["blocked_weight"]
        assert cem.blocked_threshold == 0.5 and cem.horizon == 3 and cem.collision_weight == 4.0
        assert proto == {**PROTOCOL, "blocked_correction": over["blocked_correction"]}
    assert "blocked_correction" not in PROTOCOL  # the inputs are not changed
    assert cem_in["blocked_weight"] == 2.0


def test_build_arm_unknown_key_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(KeyError, match="nonsense"):
        bm.build_arm({**PROTOCOL, "nonsense": 1}, dict(golden.TINY_CEM), "head")
    monkeypatch.setitem(bm.ARMS, "bad", {"blocked_weight": 0.0, "max_steps": 99})
    with pytest.raises(KeyError, match="max_steps"):
        bm.build_arm(PROTOCOL, dict(golden.TINY_CEM), "bad")
    with pytest.raises(KeyError, match="nosuch"):
        bm.build_arm(PROTOCOL, dict(golden.TINY_CEM), "nosuch")
    with pytest.raises(ValueError, match="blocked_correction"):
        bm.build_arm({**PROTOCOL, "blocked_correction": "maybe"}, dict(golden.TINY_CEM), "nohead")
    monkeypatch.setitem(bm.ARMS, "worse", {"blocked_correction": "sometimes"})
    with pytest.raises(ValueError, match="blocked_correction"):
        bm.build_arm(PROTOCOL, dict(golden.TINY_CEM), "worse")


def _rows(n: int = 2, **change: Any) -> list[dict[str, Any]]:
    rows = [
        {"goal": g, "start_full": [0.1 * g, 1.0], "goal_full": [2.0, 0.5 + g], "yaw0_full": 0.25 * g, "success": True}
        for g in range(n)
    ]
    rows[-1].update(change)
    return rows


def test_check_pairing_accepts_equal_and_rejects_unequal_episodes() -> None:
    bm.check_pairing({"head": _rows(), "nohead": [{**r, "success": False} for r in _rows()]})  # outcomes may differ
    for other in (
        _rows(3),  # one more episode
        _rows(1),  # one fewer
        _rows(goal=5),
        _rows(start_full=[0.1, 1.0000001]),
        _rows(goal_full=[2.0, 1.4]),
        _rows(yaw0_full=0.26),
    ):
        with pytest.raises(ValueError):
            bm.check_pairing({"head": _rows(), "nohead": other})
    missing = _rows()
    del missing[0]["yaw0_full"]
    with pytest.raises(ValueError, match="yaw0_full"):
        bm.check_pairing({"head": _rows(), "nohead": missing})


def test_default_policy_is_head() -> None:
    cfg = load_stage_config("jepa_plan_eval", "mipnerf360_room")
    assert cfg["blocked_correction"] == "head" and cfg["cem"]["blocked_weight"] == 2.0
    assert bm.default_policy_arm(cfg, {"backoff_speed": -0.5}) == "head"


def test_default_policy_follows_the_config() -> None:
    cfg = load_stage_config("jepa_plan_eval", "mipnerf360_room")
    for arm, over in bm.ARMS.items():
        c = copy.deepcopy(cfg)
        c["cem"]["blocked_weight"] = over["blocked_weight"]
        c["blocked_correction"] = over["blocked_correction"]
        if arm == "posterior":
            c["posterior_margin"] = 0.05
            assert bm.default_policy_arm(c, {"posterior_margin": 0.05}) == arm
        else:
            assert bm.default_policy_arm(c, {}) == arm


def test_default_policy_no_match_raises() -> None:
    cfg = load_stage_config("jepa_plan_eval", "mipnerf360_room")
    c = copy.deepcopy(cfg)
    c["cem"]["blocked_weight"] = 1.0  # no arm runs with this weight
    with pytest.raises(ValueError, match="no arm"):
        bm.default_policy_arm(c, {})
    with pytest.raises(ValueError, match="no arm"):  # the arms ran another back-off speed than the stage
        bm.default_policy_arm(cfg, {"backoff_speed": -0.25})
    c = copy.deepcopy(cfg)
    c["cem"]["blocked_weight"] = 0.0
    c["blocked_correction"] = "posterior"
    c["posterior_margin"] = 0.1
    with pytest.raises(ValueError, match="no arm"):  # posterior, but not the evaluated margin
        bm.default_policy_arm(c, {"posterior_margin": 0.05})


def _run_arm(arm: str, probe: dict[str, Any] | None, **cem_over: Any) -> dict[str, Any]:
    from world2.eval.planning_eval import planning_success
    from world2.eval.relocalize import RelocConfig
    from world2.render.backend import CpuSplatRenderer

    proto, cem = bm.build_arm(PROTOCOL, {**golden.TINY_CEM, **golden.PRODUCTION_WEIGHTS, **cem_over}, arm)
    room, assets, enc, model = golden._tiny_world()
    out = planning_success(
        room.program,
        assets,
        CpuSplatRenderer(),
        enc,
        model,
        {"mean": [0.0] * 64, "std": [1.0] * 64},
        n_goals=1,
        max_steps=6,
        image=(int(proto["image"][0]), int(proto["image"][1])),
        cem=cem,
        seed=1,
        context=2,
        clip_len=8,
        localization=proto["localization"],
        yaw_source=proto["yaw_source"],
        backoff_after=1,
        reloc=RelocConfig(every=int(proto["reloc_every"])),
        probe=probe,
        blocked_correction=proto["blocked_correction"],
    )
    return golden.strip_timing(out)


@pytest.mark.slow
def test_head_arm_probe_on_equals_probe_off() -> None:
    """S2-A2: under the ``head`` arm (head in the cost and in the correction) the probe changes nothing."""
    on, off = _run_arm("head", {"actions": PANEL.tolist()}), _run_arm("head", None)
    assert on["cem"]["blocked_weight"] == 2.0 and len(on["per_goal"]) == len(off["per_goal"]) == 1
    for a, b in zip(on["per_goal"], off["per_goal"], strict=True):
        assert a["probe_trace"] and "probe_trace" not in b
        assert np.array_equal(np.asarray(a["action_trace"]), np.asarray(b["action_trace"]))
        for k in ("pose_final", "est_final", "drift_trace", "blocked_pred_trace", "blocked_true_trace"):
            assert np.array_equal(np.asarray(a[k]), np.asarray(b[k])), k
        for k in ("success", "steps", "final_dist", "closest", "n_blocked_moves", "n_backoffs", "n_est_blocked"):
            assert a[k] == b[k], k


@pytest.mark.slow
def test_correction_switch_turns_the_head_correction_off() -> None:
    """With the threshold at 0 the head holds every dead-reckoning step under ``head``; ``none`` holds none, both
    with the head in the cost (``costonly``) and without it (``nohead``, the evaluated retire candidate)."""
    head = _run_arm("head", None, blocked_threshold=0.0)
    costonly = _run_arm("costonly", None, blocked_threshold=0.0)
    nohead = _run_arm("nohead", None, blocked_threshold=0.0)
    assert head["total_est_blocked"] == len(head["per_goal"][0]["action_trace"]) > 0
    assert costonly["total_est_blocked"] == 0 and nohead["total_est_blocked"] == 0
    assert nohead["cem"]["blocked_weight"] == 0.0 and costonly["cem"]["blocked_weight"] == 2.0
    for run in (head, costonly, nohead):
        assert run["per_goal"][0]["blocked_pred_trace"]


def test_posterior_correction_needs_a_margin() -> None:
    """Fix B (S2 §6.4 B): ``posterior`` without ``posterior_margin`` raises before any episode runs."""
    from world2.eval.planning_eval import planning_success

    args: list[Any] = [None] * 6
    with pytest.raises(ValueError, match="posterior_margin"):
        planning_success(*args, blocked_correction="posterior")
    with pytest.raises(ValueError, match="posterior_margin"):
        planning_success(*args, blocked_correction="posterior", posterior_margin=None)
    with pytest.raises(ValueError, match="blocked_correction"):
        planning_success(*args, blocked_correction="maybe")


def test_plan_protocol_carries_the_posterior_margin() -> None:
    """``plan_protocol`` needs a margin under ``posterior`` and refuses a protocol whose ``posterior_margin``
    differs from its keyword (a ``build_arm`` protocol carries it), as for ``blocked_correction``."""
    from types import SimpleNamespace

    from world2.stages import plan_protocol

    kw: dict[str, Any] = dict(seed=0, n_goals=1, context=2)
    ctx = SimpleNamespace(cfg={"backoff_speed": -0.5})
    args: tuple[Any, ...] = (None, None, None, None, None, None)
    with pytest.raises(ValueError, match="posterior_margin"):
        plan_protocol(ctx, *args, {}, None, correction="posterior", **kw)  # type: ignore[arg-type]
    proto, _ = bm.build_arm({"localization": "deadreckon", "posterior_margin": 0.05}, {}, "posterior")
    with pytest.raises(ValueError, match=r"posterior_margin.*0\.05.*0\.1"):
        plan_protocol(  # type: ignore[arg-type]
            ctx, *args, proto, None, correction="posterior", posterior_margin=0.1, **kw
        )
    # agreeing keys pass the check (and fail later, on the missing protocol keys, not on the check)
    with pytest.raises(KeyError, match="image"):
        plan_protocol(  # type: ignore[arg-type]
            ctx, *args, proto, None, correction="posterior", posterior_margin=0.05, **kw
        )
    with pytest.raises(KeyError, match="image"):  # no margin key in the protocol: the keyword is the carrier
        plan_protocol(  # type: ignore[arg-type]
            ctx, *args, {}, None, correction="posterior", posterior_margin=0.05, **kw
        )


def test_stage_config_carries_a_null_margin() -> None:
    cfg = load_stage_config("jepa_plan_eval", "mipnerf360_room")
    assert "posterior_margin" in cfg and cfg["posterior_margin"] is None


# ---------------------------------------------------------------- the next-encoding cache (B10, D8 step 1)


class _CountingEncoder(TinyEncoder):
    """A ``TinyEncoder`` that counts its ``encode`` calls (a test helper; production code has no counter)."""

    calls = 0

    def encode(self, frames: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        return super().encode(frames)


def _counted_run(arm: str, **over: Any) -> tuple[dict[str, Any], _CountingEncoder]:
    from world2.eval.planning_eval import planning_success
    from world2.eval.relocalize import RelocConfig
    from world2.render.backend import CpuSplatRenderer

    room, assets, _enc, model = golden._tiny_world()
    enc = _CountingEncoder()
    proto, cem = bm.build_arm(PROTOCOL, {**golden.TINY_CEM, **golden.PRODUCTION_WEIGHTS}, arm)
    kw: dict[str, Any] = {
        "n_goals": 1, "max_steps": 4, "image": (64, 48), "seed": 1, "context": 2, "clip_len": 8,
        "localization": "deadreckon", "yaw_source": "command", "backoff_after": 3, "reloc": RelocConfig(every=5),
    }  # fmt: skip
    kw.update(over)
    out = planning_success(
        room.program, assets, CpuSplatRenderer(), enc, model, {"mean": [0.0] * 64, "std": [1.0] * 64},
        cem=cem, blocked_correction=proto["blocked_correction"], **kw,
    )  # fmt: skip
    return golden.strip_timing(out), enc


@pytest.mark.parametrize("arm", ["head", "nohead"])
@pytest.mark.slow
def test_encoder_calls_are_one_plus_steps_per_episode(arm: str) -> None:
    out, enc = _counted_run(arm)
    rows = out["per_goal"]
    assert rows and sum(len(r["action_trace"]) for r in rows) > 0
    assert enc.calls == sum(1 + len(r["action_trace"]) for r in rows)  # goal latent + one context per step
    assert all(len(r["context_trace"]) == len(r["action_trace"]) for r in rows)


def test_goal_reached_at_the_first_step_makes_no_context_encode() -> None:
    out, enc = _counted_run("head", n_goals=1, goal_radius=100.0)  # terminal before any step
    assert out["per_goal"][0]["action_trace"] == [] and out["per_goal"][0]["success"]
    assert enc.calls == 1  # the goal latent only


def test_cached_context_equals_a_fresh_encode() -> None:
    from world2.eval.planning_eval import encode_context

    room, assets, _e, _m = golden._tiny_world()
    from world2.render.backend import CpuSplatRenderer
    from world2.sim.world import World

    world = World.from_program(room.program)
    from world2.eval.planning_eval import _observe

    frames = [_observe(world, assets, CpuSplatRenderer(), 64, 48) for _ in range(5)]
    acts = [np.array([0.3, -0.1], np.float32) for _ in range(4)]
    enc = _CountingEncoder()
    cache: dict[int, Any] = {}
    first = encode_context(enc, frames, acts, 2, 2, 8, None, cache=cache)
    assert enc.calls == 1 and list(cache) == [len(frames)]
    again = encode_context(enc, frames, acts, 2, 2, 8, None, cache=cache)
    assert enc.calls == 1 and again is first  # reused, not re-encoded
    fresh = encode_context(enc, frames, acts, 2, 2, 8, None)
    assert enc.calls == 2 and fresh is not first
    assert torch.equal(first.z_ctx, fresh.z_ctx) and first.info == fresh.info
    assert (first.past is None) == (fresh.past is None) and torch.equal(first.past, fresh.past)  # type: ignore[arg-type]
    encode_context(enc, frames + frames[:1], acts + acts[:1], 2, 2, 8, None, cache=cache)
    assert enc.calls == 3 and sorted(cache) == [5, 6]  # a new length is a new key


# ---------------------------------------------------------------- fix B: posterior check and calibration (D8)


def test_choose_margin_literal() -> None:
    """S2-R8: the margin maximises F1 of ``d_cmd - d_rot > margin`` against the labels; it is a value of the
    difference (stayed = strictly above it), so a literal case has a hand-picked answer."""
    # diff = d_cmd - d_rot = [0.5, 0.1, 0.3, -0.2]; stayed steps are the 1st and 3rd
    d_rot = np.array([0.1, 0.2, 0.2, 0.4])
    d_cmd = d_rot + np.array([0.5, 0.1, 0.3, -0.2])
    m = bm.choose_margin(d_cmd, d_rot, [True, False, True, False])
    # margin 0.1 keeps {0.5, 0.3}: precision 1, recall 1; -0.2 would also take 0.1 (F1 0.8)
    assert m["margin"] == pytest.approx(0.1)
    assert (m["precision"], m["recall"], m["f1"], m["n_pos"]) == (1.0, 1.0, 1.0, 2)


def test_choose_margin_ties_take_the_smallest_margin() -> None:
    # diff [0.3, 0.2, 0.1, 0.0], stayed = 1st and 4th. margin 0.2 -> {0.3}: P 1, R 1/2, F1 2/3.
    # every step (a margin just below 0.0) -> P 1/2, R 1, F1 2/3: the tie goes to the smaller margin
    diff = np.array([0.3, 0.2, 0.1, 0.0])
    m = bm.choose_margin(diff, np.zeros(4), [True, False, False, True])
    assert m["margin"] < 0.0 and m["margin"] == np.nextafter(0.0, -np.inf)
    assert (m["precision"], m["recall"], m["n_pos"]) == (0.5, 1.0, 2)
    assert m["f1"] == pytest.approx(2 / 3)
    json.dumps(m)


def test_choose_margin_without_positives() -> None:
    m = bm.choose_margin([0.2, 0.1], [0.0, 0.0], [False, False])
    assert m == {"margin": None, "precision": None, "recall": None, "f1": None, "n_pos": 0}
    with pytest.raises(ValueError, match="length"):
        bm.choose_margin([0.2, 0.1], [0.0], [False, False])


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_choose_margin_refuses_non_finite_distances(bad: float) -> None:
    """[137]: a NaN distance would count as "moved" and bias the margin; a non-finite distance is refused."""
    with pytest.raises(ValueError, match="finite"):
        bm.choose_margin([0.2, bad], [0.0, 0.0], [True, False])
    with pytest.raises(ValueError, match="finite"):
        bm.choose_margin([0.2, 0.1], [bad, 0.0], [True, False])


def test_posterior_check_compares_the_command_with_its_rotation() -> None:
    from world2.jepa.planner import posterior_check

    _room, _assets, _enc, model = golden._tiny_world()
    g = torch.Generator().manual_seed(3)
    z_ctx = torch.randn(2, 16, 64, generator=g)
    past = np.array([[0.4, -0.2]], np.float32)
    a = np.array([0.8, 0.5], np.float32)
    acts = torch.tensor([[[0.4, -0.2], [0.8, 0.5]], [[0.4, -0.2], [0.0, 0.5]]])
    pred, _pose, _blk = model.rollout_heads(z_ctx[None].expand(2, 2, 16, 64), acts)
    z_next = pred[1, 0].clone()  # the observation is exactly the rotation-only prediction
    stayed, d_cmd, d_rot = posterior_check(model, z_ctx, z_next, a, past, margin=0.0)
    assert d_rot == pytest.approx(0.0, abs=1e-12)
    assert d_cmd == pytest.approx(float((pred[0, 0] - z_next).pow(2).mean()))
    assert d_cmd > 0 and stayed
    assert posterior_check(model, z_ctx, z_next, a, past, margin=d_cmd + 1e-6)[0] is False
    z_moved = pred[0, 0].clone()  # the observation is the commanded prediction: it moved
    stayed2, d_cmd2, d_rot2 = posterior_check(model, z_ctx, z_moved, torch.from_numpy(a), past, margin=0.0)
    assert not stayed2 and d_cmd2 == pytest.approx(0.0, abs=1e-12) and d_rot2 == pytest.approx(d_cmd)
    with pytest.raises(ValueError, match="action"):
        posterior_check(model, z_ctx, z_next, np.zeros(3), past, margin=0.0)


class _RecordingEncoder(TinyEncoder):
    """A ``TinyEncoder`` that records, per ``encode`` call, the frame indices of its clip (frame ``i`` of the
    fixture has the constant value ``3 i``)."""

    def __init__(self) -> None:
        super().__init__()
        self.clips: list[list[int]] = []

    def encode(self, frames: torch.Tensor) -> torch.Tensor:
        self.clips.append([round(float(v) * 255 / 3) for v in frames[0, :, 0, 0, 0]])
        return super().encode(frames)


def _calib_fixture(root: Path, name: str = "r0", n_frames: int = 9) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A rollout dir ``root/name`` with ``rgb/`` PNG frames (frame i = 3 i everywhere) and ``rollout.npz``.
    Tubelet 2: step 1 (frames 2-3) is blocked, step 3 is half blocked (label False)."""
    import imageio.v3 as iio

    d = root / name / "rgb"
    d.mkdir(parents=True)
    frames = np.stack([np.full((48, 64, 3), 3 * i, np.uint8) for i in range(n_frames)])
    for i, f in enumerate(frames):
        iio.imwrite(d / f"{i:05d}.png", f)
    rng = np.random.default_rng(0)
    action = rng.uniform(-1, 1, (n_frames, 2)).astype(np.float32)
    blocked = np.zeros(n_frames, bool)
    blocked[[2, 3, 6]] = True
    np.savez(root / name / "rollout.npz", action=action, blocked=blocked)
    return frames, action, blocked


def _clip(length: int, n_clip: int = 4) -> list[int]:
    """The frame indices ``encode_context`` feeds the encoder for the first ``length`` frames."""
    idx = list(range(length))[-n_clip:]
    return [idx[0]] * (n_clip - len(idx)) + idx


@pytest.mark.slow
def test_calibration_windows_are_causal(tmp_path: Path) -> None:
    """D8: step s is scored from the pre-context of ``frames[: s·tb + 1]`` and the post-context of
    ``frames[: (s+1)·tb + 1]`` with the planner's ``encode_context`` and ``posterior_check``; the post-context
    is reused as the next step's pre-context (one cache per rollout)."""
    from world2.eval.planning_eval import encode_context
    from world2.jepa.planner import posterior_check

    frames, action, _blocked = _calib_fixture(tmp_path)
    _room, _assets, _e, model = golden._tiny_world()
    enc = _RecordingEncoder()
    norm = {"mean": [0.1] * 64, "std": [2.0] * 64}
    out = bm.calibrate_posterior(model, enc, tmp_path, ["r0"], norm, 2, 2, None, 0, clip_len=4)
    assert out["n_steps"] == 4 and out["labels"] == [False, True, False, False] and out["n_pos"] == 1
    assert out["steps"] == [["r0", s] for s in range(4)]
    # pre of step 0 (1 frame), then the post of each step = 3, 5, 7, 9 frames
    assert enc.clips == [_clip(n) for n in (1, 3, 5, 7, 9)]
    ref = TinyEncoder()
    for s in range(4):
        pre = encode_context(ref, list(frames[: s * 2 + 1]), list(action[: s * 2]), 2, 2, 4, norm)
        post = encode_context(ref, list(frames[: (s + 1) * 2 + 1]), list(action[: (s + 1) * 2]), 2, 2, 4, norm)
        a = action[s * 2 : (s + 1) * 2].mean(0)
        _st, d_cmd, d_rot = posterior_check(model, pre.z_ctx, post.z_ctx[-1], a, pre.past, 0.0)
        assert (out["d_cmd"][s], out["d_rot"][s]) == (d_cmd, d_rot)
    json.dumps(out)


@pytest.mark.slow
def test_calibration_subsample_keeps_every_blocked_step(tmp_path: Path) -> None:
    _calib_fixture(tmp_path, "r0", 13)
    _calib_fixture(tmp_path, "r1", 13)
    _room, _assets, _e, model = golden._tiny_world()
    enc = _RecordingEncoder()
    a = bm.calibrate_posterior(model, enc, tmp_path, ["r0", "r1"], None, 2, 2, 3, 7, clip_len=4)
    b = bm.calibrate_posterior(model, TinyEncoder(), tmp_path, ["r0", "r1"], None, 2, 2, 3, 7, clip_len=4)
    assert a["n_steps"] == 5 and a["n_pos"] == 2 and sum(a["labels"]) == 2  # both blocked steps + 3 others
    assert a["steps"] == b["steps"] and a["d_cmd"] == b["d_cmd"]  # seeded
    assert ["r0", 1] in a["steps"] and ["r1", 1] in a["steps"]
    full = bm.calibrate_posterior(model, TinyEncoder(), tmp_path, ["r0", "r1"], None, 2, 2, None, 0, clip_len=4)
    assert full["n_steps"] == 12 and full["n_pos"] == 2
    big = bm.calibrate_posterior(model, TinyEncoder(), tmp_path, ["r0", "r1"], None, 2, 2, 100, 0, clip_len=4)
    assert big["steps"] == full["steps"]  # more others asked than exist: every step
    with pytest.raises(ValueError, match="subsample"):  # [136] a negative count is refused, not clamped to 0
        bm.calibrate_posterior(model, TinyEncoder(), tmp_path, ["r0", "r1"], None, 2, 2, -1, 0, clip_len=4)
    assert bm._pick_steps([True, False, False], 0, 0) == [0]  # 0 others: the blocked steps only
    for k, (name, s) in enumerate(a["steps"]):
        j = full["steps"].index([name, s])
        assert (a["d_cmd"][k], a["d_rot"][k], a["labels"][k]) == (full["d_cmd"][j], full["d_rot"][j], full["labels"][j])


def test_calibration_on_cached_features(tmp_path: Path) -> None:
    """The cached-feature path (CPU tests and diagnostics only) scores latent step k from the cached
    latents ``z[k-C+1 : k+1]`` and ``z[k+1]`` with the same ``posterior_check``."""
    from world2.jepa.planner import posterior_check

    _room, _assets, _e, model = golden._tiny_world()
    g = torch.Generator().manual_seed(5)
    z = torch.randn(6, 16, 64, generator=g).numpy()
    action = np.linspace(-1, 1, 12, dtype=np.float32).reshape(6, 2)
    blocked = np.array([0.0, 1.0, 0.5, 0.0, 1.0, 0.0], np.float32)
    np.savez(tmp_path / "r0.npz", z=z, action=action, blocked=blocked)
    out = bm.calibrate_posterior_cached(model, tmp_path, ["r0"], None, 2, None, 0)
    assert out["n_steps"] == 4 and out["labels"] == [True, False, False, True]  # k = 1 … 4
    zt = torch.from_numpy(z)
    _st, d_cmd, d_rot = posterior_check(model, zt[1:3], zt[3], action[2], action[1:2], 0.0)
    assert (out["d_cmd"][1], out["d_rot"][1]) == (d_cmd, d_rot)
    sub = bm.calibrate_posterior_cached(model, tmp_path, ["r0"], None, 2, 1, 0)
    assert sub["n_steps"] == 3 and sub["n_pos"] == 2


@pytest.mark.slow
def test_posterior_arm_records_the_check_and_encodes_two_plus_steps() -> None:
    """D8: under ``posterior`` the post-step context is encoded after every executed step (the last one too):
    goal latent + first context + one per step = 2 + S. Per goal ``posterior_trace`` holds one record per
    executed step and ``n_est_blocked`` counts the stayed ones. The ``head`` arm, on the same episode, which uses
    all its steps, encodes nothing after the last step (1 + S) and records no ``posterior_trace``."""
    out, enc = _counted_run("posterior", posterior_margin=0.0)
    row = out["per_goal"][0]
    s = len(row["action_trace"])
    assert s == row["steps"] == 4 and not row["success"]  # the episode runs to max_steps
    assert enc.calls == 2 + s
    trace = row["posterior_trace"]
    assert len(trace) == s and all(set(r) == {"posterior_stayed", "d_cmd", "d_rot"} for r in trace)
    assert all(r["posterior_stayed"] == (r["d_cmd"] - r["d_rot"] > 0.0) for r in trace)
    assert row["n_est_blocked"] == sum(r["posterior_stayed"] for r in trace)
    head, henc = _counted_run("head")
    hrow = head["per_goal"][0]
    assert len(hrow["action_trace"]) == hrow["steps"] == 4 and not hrow["success"]
    assert henc.calls == 1 + 4  # no encode after the last allowed step
    assert "posterior_trace" not in hrow
    nohead, _ = _counted_run("nohead")
    assert "posterior_trace" not in nohead["per_goal"][0]


@pytest.mark.slow
@pytest.mark.parametrize("margin", [math.inf, -math.inf])
def test_posterior_margin_extremes(margin: float) -> None:
    """An infinite margin never holds a step: the run equals ``nohead`` (same planner weight, no correction)
    but for ``posterior_trace``; a margin of -inf holds every dead-reckoning step."""
    post, _ = _counted_run("posterior", posterior_margin=margin)
    prow = post["per_goal"][0]
    stayed = [r["posterior_stayed"] for r in prow["posterior_trace"]]
    if margin > 0:
        nohead, _ = _counted_run("nohead")
        nrow = nohead["per_goal"][0]
        assert not any(stayed) and prow["n_est_blocked"] == 0
        assert {k: v for k, v in prow.items() if k != "posterior_trace"} == nrow
    else:
        assert all(stayed) and prow["n_est_blocked"] == len(stayed) > 0


# ---------------------------------------------------------------- fix D: back-off coverage (D7)


def _write_rollout(root: Path, name: str, v: list[float], blocked: list[bool] | None) -> None:
    from world2.common.io import save_npz

    a = np.stack([np.asarray(v, np.float32), np.full(len(v), 0.3, np.float32)], 1)  # w is never read
    arrays: dict[str, Any] = {"action": a}
    if blocked is not None:
        arrays["blocked"] = np.asarray(blocked, bool)
    (root / name).mkdir(parents=True)
    save_npz(root / name / "rollout.npz", **arrays)


@pytest.fixture
def d_rollouts(tmp_path: Path) -> Path:
    """Three rollouts; the worked counts are in ``test_backoff_coverage_literal``."""
    _write_rollout(tmp_path, "r0", [0.5, -0.5, -0.5, -0.3, 0.0], [False, False, True, False, False])
    _write_rollout(tmp_path, "r1", [-0.2, -0.48, -0.46, 1.0], [True, False, False, False])
    _write_rollout(tmp_path, "r2", [-0.5, 0.2], None)  # no blocked flag: its reverse frame counts 0
    return tmp_path


def test_backoff_coverage_literal(d_rollouts: Path) -> None:
    # frames 5 + 4 + 2 = 11. reverse (v < 0): r0 -0.5, -0.5, -0.3; r1 -0.2, -0.48, -0.46; r2 -0.5 -> 7.
    # near -0.5 (|v + 0.5| <= 0.05): -0.5, -0.5, -0.48, -0.46, -0.5 -> 5 (-0.3 and -0.2 are not).
    # reverse and blocked: r0's second -0.5 and r1's -0.2 -> 2. |v| sorted 0.2 0.3 0.46 0.48 0.5 0.5 0.5:
    # p90 at index 0.9 * 6 = 5.4, between 0.5 and 0.5 -> 0.5
    r = bm.backoff_coverage(d_rollouts, ["r0", "r1", "r2"])
    assert (r["n_frames"], r["n_reverse"], r["n_near"], r["n_reverse_blocked"]) == (11, 7, 5, 2)
    assert r["reverse_frac"] == pytest.approx(7 / 11) and r["near_frac"] == pytest.approx(5 / 7)
    assert r["p90_abs_v"] == pytest.approx(0.5)
    assert r["fires"] is False and r["replacement_speed"] is None
    assert set(r) == {
        "n_frames", "n_reverse", "reverse_frac", "n_near", "near_frac", "n_reverse_blocked",
        "p90_abs_v", "fires", "replacement_speed",
    }  # fmt: skip
    json.dumps(r)  # plain Python values only
    for k in ("n_frames", "n_reverse", "n_near", "n_reverse_blocked"):
        assert type(r[k]) is int
    for k in ("reverse_frac", "near_frac", "p90_abs_v"):
        assert type(r[k]) is float


def test_backoff_coverage_fires_with_the_p90_replacement(d_rollouts: Path) -> None:
    # back-off -0.9: no reverse frame within 0.05 -> near_frac 0 < 0.01 -> fires; p90 0.5 -> -0.5
    r = bm.backoff_coverage(d_rollouts, ["r0", "r1", "r2"], backoff_speed=-0.9)
    assert r["n_near"] == 0 and r["near_frac"] == 0.0 and r["fires"] is True
    assert r["replacement_speed"] == -round(r["p90_abs_v"], 2) == -0.5 and type(r["replacement_speed"]) is float
    # one rollout, reverse |v| 0.2 0.3 0.4 0.5 0.6: p90 at index 0.9 * 4 = 3.6 -> 0.5 + 0.6 * 0.1 = 0.56
    _write_rollout(d_rollouts, "r3", [-0.2, -0.3, -0.4, -0.5, -0.6], None)
    r3 = bm.backoff_coverage(d_rollouts, ["r3"], backoff_speed=-0.9)
    assert r3["p90_abs_v"] == pytest.approx(0.56) and r3["replacement_speed"] == -0.56


def test_backoff_coverage_takes_the_back_off_speed_from_the_stage_defaults(
    d_rollouts: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """[337] (a): without ``backoff_speed`` the coverage is measured at ``STAGE_POLICY_DEFAULTS["backoff_speed"]``,
    not at a second copy of the number."""
    from world2 import stages

    names = ["r0", "r1", "r2"]
    monkeypatch.setitem(stages.STAGE_POLICY_DEFAULTS, "backoff_speed", -0.9)
    r = bm.backoff_coverage(d_rollouts, names)
    assert r == bm.backoff_coverage(d_rollouts, names, backoff_speed=-0.9) and r["fires"] is True
    assert bm.backoff_coverage(d_rollouts, names, backoff_speed=-0.5)["fires"] is False


def test_backoff_coverage_one_percent_and_near_edges(d_rollouts: Path) -> None:
    names = ["r0", "r1", "r2"]
    # near_frac 5/7 and min_frac 5/7: not below it, so no fire; just above it, fires
    assert bm.backoff_coverage(d_rollouts, names, min_frac=5 / 7)["fires"] is False
    assert bm.backoff_coverage(d_rollouts, names, min_frac=0.72)["fires"] is True
    assert bm.backoff_coverage(d_rollouts, names, backoff_speed=-0.9, min_frac=0.0)["fires"] is False
    # the near band is closed: |-0.25 + 0.5| = 0.25 <= near 0.25 (exact in binary), -0.2 is 0.3 away
    _write_rollout(d_rollouts, "e", [-0.25, -0.2], None)
    assert bm.backoff_coverage(d_rollouts, ["e"], near=0.25)["n_near"] == 1
    assert bm.backoff_coverage(d_rollouts, ["e"], near=0.2)["n_near"] == 0


def test_backoff_coverage_without_reverse_frames(tmp_path: Path) -> None:
    _write_rollout(tmp_path, "fwd", [0.0, 0.4, 1.0], [False, True, False])
    r = bm.backoff_coverage(tmp_path, ["fwd"])
    assert (r["n_frames"], r["n_reverse"], r["n_near"], r["n_reverse_blocked"]) == (3, 0, 0, 0)
    assert r["reverse_frac"] == 0.0
    assert r["near_frac"] is None and r["p90_abs_v"] is None
    assert r["fires"] is False and r["replacement_speed"] is None
    json.dumps(r)


def test_backoff_coverage_rejects_bad_arguments(d_rollouts: Path, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="names"):
        bm.backoff_coverage(d_rollouts, [])
    with pytest.raises(ValueError, match="replacement"):
        bm.backoff_coverage(d_rollouts, ["r0"], replacement="mean")
    with pytest.raises(ValueError, match="near"):
        bm.backoff_coverage(d_rollouts, ["r0"], near=-0.01)
    for bad in (-0.1, 1.5):
        with pytest.raises(ValueError, match="min_frac"):
            bm.backoff_coverage(d_rollouts, ["r0"], min_frac=bad)
    with pytest.raises(ValueError, match="ghost"):
        bm.backoff_coverage(d_rollouts, ["ghost"])
    _write_rollout(tmp_path, "empty", [], None)
    with pytest.raises(ValueError, match="no action frames"):
        bm.backoff_coverage(tmp_path, ["empty"])


@pytest.mark.parametrize("blocked", [[False, True], [False, True, False, False]])
def test_backoff_coverage_refuses_a_blocked_length_mismatch(tmp_path: Path, blocked: list[bool]) -> None:
    """[152]: a ``blocked`` array longer or shorter than the action frames raises (no truncation, no padding)."""
    _write_rollout(tmp_path, "r", [-0.5, 0.2, -0.4], blocked)
    with pytest.raises(ValueError, match="blocked"):
        bm.backoff_coverage(tmp_path, ["r"])


def test_fix_d_config_section() -> None:
    cfg = load_yaml(Path(__file__).resolve().parents[1] / "configs" / "blocked_motion.yaml")
    assert cfg["fix_d"] == {"near": 0.05, "min_frac": 0.01, "replacement": "p90"}
