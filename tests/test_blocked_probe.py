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
from world2.eval.planning_eval import PROBE_CLASSES, planning_grid, probe_classes, step_blocked_fraction
from world2.eval.reliability import probe_metrics
from world2.jepa.planner import CemConfig, evaluate_sequence, probe_first_step
from world2.jepa.predictor import ActionConditionedPredictor, PredictorConfig
from world2.sim.occupancy import OccupancyGrid
from world2.sim.robots import DiffDriveController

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
