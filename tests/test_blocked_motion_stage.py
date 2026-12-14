"""Stage ``blocked_motion`` in tuning mode (S2 §6.3, plan Task 7): SimRoom runs at tiny settings.

One module fixture runs the SimRoom chain (proxy = ground truth, rollouts, jepa_features, jepa_train) once; each
stage run copies that workspace, so the runs do not share an output folder."""

from __future__ import annotations

import ast
import hashlib
import json
import math
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))

from s2_golden import TINY_CEM, _tiny_world, _write_proxy, strip_timing

SCENE = "simroom"
REPO = Path(__file__).resolve().parents[1]
TINY = [
    "n_goals=2",
    "max_steps=6",
    "image=[64,48]",
    "cem.horizon=3",
    "cem.n_samples=16",
    "cem.n_elite=4",
    "cem.n_iter=1",
    "clip_len=8",
    "encoder=tiny",
    "renderer=cpu",
    "fix_b.subsample=4",
]
EVAL_KEYS = {
    "schema",
    "mode",
    "scene",
    "seed",
    "n_goals",
    "arms",
    "pairing",
    "probe",
    "ppg",
    "rpg",
    "gpos",
    "grev",
    "s_goal_arm",
    "fix_b",
    "fix_d",
    "identity",
    "tuning_episodes_sha256",
    "config_sha256",
    "retire_candidate",
    "config",
    "resolved_config_sha256",
    "timing",
}
EVAL_MODE_KEYS = EVAL_KEYS | {"identity_ok", "evaluation_episodes_sha256", "profile"}
TIMING_KEYS = {"budget_timeout_s", "margin_s", "setup_s", "fix_b_s", "fix_d_s", "arms_s", "stage_s"}
ARM_ROW_KEYS = {
    "arm",
    "policy",
    "complete",
    "n_goals_done",
    "success",
    "success_rate",
    "mean_drift_m",
    "astar_success",
    "n_est_blocked",
}
HASHED = {"trace.npz", "grid.npz", "tuning_episodes.json", "eval_result.json"}
EVAL_HASHED = HASHED | {"evaluation_episodes.json"}
PROFILE = "configs/validation/blocked-motion-eval.yaml"
LAUNCH = [
    "--rollouts-suffix=-v6",
    "--rollouts-version=6",
    "--features-suffix=-v3",
    "--features-version=3",
    "--train-suffix=-v4",
    "--train-version=4",
    "--kernel-suffix=-eval1",
]


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def upstream(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The SimRoom chain up to ``jepa_train``, run once. Longer than ``s2_golden.simroom_stage_metrics``'s chain, with
    more press walks and reverse segments, so the training rollouts hold reverse frames (fix D) and the validation
    rollouts (``val_frac`` 0.34 of 6, seed 0: r00002, r00003) blocked steps (fix B)."""
    from world2 import stages
    from world2.common.budget import TimeBudget
    from world2.common.paths import Workspace

    root = tmp_path_factory.mktemp("bm_upstream")
    ws = Workspace(root)
    _write_proxy(ws, SCENE)
    overrides = {
        "rollouts": [
            "n_rollouts=6",
            "duration_s=3",
            "image_w=64",
            "image_h=48",
            "blocked_frac=0.5",
            "reverse_prob=0.5",
        ],
        "jepa_features": [],
        "jepa_train": ["train.steps=20", "train.checkpoint_every=20", "train.log_every=10", "train.val_frac=0.34"],
    }
    for st, ov in overrides.items():
        stages.run(st, SCENE, stages.load_stage_config(st, SCENE, ov), ws, TimeBudget.unlimited())
    return root


def _run(
    upstream: Path, dest: Path, extra: list[str], timeout_s: float | None = None, launch: list[str] | None = None
) -> tuple[dict[str, Any], Path]:
    """``blocked_motion`` on a copy of the upstream workspace; returns the stage's metrics and its folder. ``launch``
    replaces the ``TINY`` overrides (an eval launch from a root whose committed config is already tiny);
    ``timeout_s`` gives the run a runner budget (``TimeBudget.from_timeout(timeout_s, 300)``)."""
    from world2 import stages
    from world2.common.budget import TimeBudget
    from world2.common.paths import Workspace

    shutil.copytree(upstream, dest)
    ws = Workspace(dest)
    cfg = stages.load_stage_config("blocked_motion", SCENE, [*TINY, *extra] if launch is None else launch)
    budget = TimeBudget.unlimited() if timeout_s is None else TimeBudget.from_timeout(timeout_s, 300)
    metrics = stages.run("blocked_motion", SCENE, cfg, ws, budget)
    return metrics, ws.stage_dir("blocked_motion", SCENE, create=False)


@pytest.fixture(scope="module")
def main_run(upstream: Path, tmp_path_factory: pytest.TempPathFactory) -> tuple[dict[str, Any], Path]:
    """The tuning run every tuning test and the freeze read; under a 3600 s runner budget so its ``timing`` block
    holds a ``budget_timeout_s`` (freeze needs one)."""
    return _run(upstream, tmp_path_factory.mktemp("bm_main") / "ws", [], timeout_s=3600)


def _tiny_root(root: Path) -> Path:
    """A repository root for eval-mode tests: a copy of ``configs/`` whose committed ``blocked_motion.yaml`` is the
    tiny resolved config (so the eval launch is ``-o mode=eval`` only) and whose profile is the blank SimRoom one.
    Tests point ``world2.common.paths.repo_root`` at it."""
    import yaml

    from world2 import stages
    from world2.eval.blocked_motion import blank_profile, render_profile

    shutil.copytree(REPO / "configs", root / "configs")
    cfg = stages.load_stage_config("blocked_motion", SCENE, TINY)
    cfg.pop("scene_meta", None)
    (root / "configs" / "blocked_motion.yaml").write_text(yaml.safe_dump(cfg, sort_keys=True))
    (root / PROFILE).write_bytes(render_profile(blank_profile(SCENE)))
    return root


# ``freeze`` plans with ``cap = 20 * floor((R - bootstrap - margin - setup) / per_goal / 20)`` where ``R`` is the
# integer ``--remaining-s`` (``freeze`` applies ``int()``) and ``per_goal = s_goal_arm * n_arms`` is measured.
# With ``F = bootstrap + margin + setup`` the ratio is ``x = (R - F) / per_goal`` and ``cap == 20`` iff
# ``20 <= x < 40``; ``cap < 20`` iff ``x < 20``. ``R`` is an integer, so rounding it moves ``x`` by up to
# ``1 / per_goal`` goals; the targets below sit away from both edges so that no positive timing flips them:
#   fits:      R = ceil(F + 25 * per_goal)      -> x in [25, 25 + 1/per_goal): cap >= 20 always, and cap == 20
#                                                  whenever 1/per_goal <= 15, i.e. per_goal >= EXACT_CAP_PER_GOAL
#   too short: R = ceil(F + 15 * per_goal) - 1  -> R - F < 15 * per_goal, so x < 15 and cap == 0 for any per_goal
# (the pure test ``test_freeze_remaining_times_do_not_depend_on_the_timings`` runs both over a spread of timings).
EXACT_CAP_PER_GOAL = 1 / 15  # s per goal over all arms; below it one second of ``R`` is worth more than 15 goals
BOOTSTRAP_S = 100  # _freeze_args: push timeout = the run's budget + 100 s


def _kaggle_margin_s() -> int:
    from world2.kaggle.cli import stage_kaggle_config

    return int(stage_kaggle_config("blocked_motion")["margin_s"])


MARGIN_S = _kaggle_margin_s()  # the margin ``freeze`` reads: configs/kaggle/blocked_motion.yaml ``margin_s``


def _fits_remaining(fixed_s: float, per_goal_s: float) -> int:
    """The ``--remaining-s`` whose cap is 20 goals (exactly 20 once ``per_goal_s >= EXACT_CAP_PER_GOAL``)."""
    return math.ceil(fixed_s + 25 * per_goal_s)


def _too_short_remaining(fixed_s: float, per_goal_s: float) -> int:
    """The ``--remaining-s`` whose cap is under 20 goals, for any positive ``per_goal_s``."""
    return math.ceil(fixed_s + 15 * per_goal_s) - 1


def _measured_plan_inputs(d: Path) -> tuple[float, float]:
    """``(fixed_s, per_goal_s)`` of the tuning pull ``d``: bootstrap + margin + setup, and the slowest arm's mean
    seconds per goal times the number of arms; both measured, so they change with the machine."""
    from world2.eval.blocked_motion import load_trace

    ev = json.loads((d / "eval_result.json").read_text())
    arms = ["head", "nohead"] + (["posterior"] if ev["retire_candidate"] == "posterior" else [])
    tr = load_trace(d / "trace.npz")["arms"]
    s_max = max(sum(r["seconds"] for r in tr[a]["per_goal"]) / len(tr[a]["per_goal"]) for a in arms)
    return BOOTSTRAP_S + MARGIN_S + float(ev["timing"]["setup_s"]), s_max * len(arms)


def _freeze_args(d: Path, remaining: int | None = None) -> list[str]:
    """``freeze`` arguments for the tuning pull ``d``: a push timeout 100 s above the run's budget (bootstrap 100 s)
    and, unless ``remaining`` is given, a remaining time whose cap is 20 goals (see ``_fits_remaining``)."""
    ev = json.loads((d / "eval_result.json").read_text())
    push = ev["timing"]["budget_timeout_s"] + BOOTSTRAP_S
    if remaining is None:
        remaining = _fits_remaining(*_measured_plan_inputs(d))
    return ["--pull", str(d), f"--remaining-s={remaining}", f"--push-timeout-s={push}", f"--profile={PROFILE}"]


def test_freeze_remaining_times_do_not_depend_on_the_timings() -> None:
    from world2.eval.blocked_motion import plan_n_goals

    kw = {"ppg": 100.0, "rpg": 100.0, "gpos": 100.0, "grev": 100.0, "bootstrap_s": float(BOOTSTRAP_S)}
    for s_goal in (0.01, 0.03, 0.07, 0.1, 0.37, 1.0, 2.5, 13.0, 100.0):
        for setup in (0.0, 0.4, 7.9, 600.0):
            for n_arms in (2, 3):
                per_goal = s_goal * n_arms
                fixed = BOOTSTRAP_S + MARGIN_S + setup
                plan = dict(s_goal_arm=s_goal, n_arms=n_arms, margin_s=float(MARGIN_S), setup_s=setup, **kw)
                fits = plan_n_goals(remaining_s=float(int(_fits_remaining(fixed, per_goal))), **plan)
                short = plan_n_goals(remaining_s=float(int(_too_short_remaining(fixed, per_goal))), **plan)
                assert fits["n_goals"] == 20 and fits["cap"] >= 20, (s_goal, setup, n_arms, fits)
                if per_goal >= EXACT_CAP_PER_GOAL:
                    assert fits["cap"] == 20, (s_goal, setup, n_arms, fits)
                assert short["n_goals"] == 0 and short["cap"] < 20, (s_goal, setup, n_arms, short)
    # want < cap: the support asks for 10 goals (need = max(200/400, 30/60, 10/1, 5/1) = 10, want 20) and the
    # remaining time holds at least 100, so the plan takes the 20 it wants and is not capped
    many = {"ppg": 400.0, "rpg": 60.0, "gpos": 1.0, "grev": 1.0, "bootstrap_s": float(BOOTSTRAP_S)}
    for s_goal in (0.01, 1.0, 13.0):
        roomy = math.ceil(BOOTSTRAP_S + MARGIN_S + 7.9 + 100 * s_goal * 2)
        out = plan_n_goals(
            remaining_s=float(roomy), s_goal_arm=s_goal, n_arms=2, margin_s=float(MARGIN_S), setup_s=7.9, **many
        )
        assert out["n_goals"] == 20 and out["need"] == 10.0 and not out["capped"], (s_goal, out)
        assert out["cap"] >= 100, (s_goal, out)


@pytest.fixture(scope="module")
def frozen(main_run: tuple[dict[str, Any], Path], tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A temporary root whose profile ``freeze`` wrote from the tuning run."""
    import world2.common.paths as paths
    from world2.eval.blocked_motion import main

    root = _tiny_root(tmp_path_factory.mktemp("bm_root"))
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(paths, "repo_root", lambda: root)
        assert main(["freeze", *_freeze_args(main_run[1]), *LAUNCH]) == 0
    return root


# The time limit of every test that requests ``eval_run`` (pytest-timeout counts a test's fixture set-up against the
# test's own limit). The fixture's work is fixed by what the tests check: eval mode runs 20 goals for each arm of the
# frozen profile, three arms when the tuning run picks ``posterior`` (it does on macOS and on the CI runners; on macOS
# by 57 mm of mean drift over two goals), and each goal re-localises once on the stage's default grid, about 55 of
# the goal's 76 CPU renders. That is 160 to 200 s on a loaded developer machine and, read from the CI log of PR #14
# (run 48858122108), about 610 to 720 s on a GitHub runner, past the 600 s of ``addopts``. A cheaper
# re-localisation in TINY turns the tuning run's pick to ``nohead`` (no posterior arm in eval mode) or keeps it by
# 0.6 mm, so this module would check less or depend on platform floats. 2400 s keeps the set-up under a third of
# its limit at four times the local time.
EVAL_RUN_TIMEOUT_S = 2400


@pytest.fixture(scope="module")
def eval_run(upstream: Path, frozen: Path, tmp_path_factory: pytest.TempPathFactory) -> tuple[dict[str, Any], Path]:
    """The one eval-mode run: launched with ``-o mode=eval`` only, from the frozen profile. A test that requests it
    carries ``pytest.mark.timeout(EVAL_RUN_TIMEOUT_S)``."""
    import world2.common.paths as paths

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(paths, "repo_root", lambda: frozen)
        return _run(upstream, tmp_path_factory.mktemp("bm_eval") / "ws", [], launch=["mode=eval"])


@pytest.mark.slow
def test_stage_writes_every_field(main_run: tuple[dict[str, Any], Path]) -> None:
    from world2.eval.blocked_motion import ARM_PRIORITY

    metrics, d = main_run
    on_disk = json.loads((d / "metrics.json").read_text())
    for k in ("arms", "probe", "fix_b", "fix_d", "episodes", "identity", "config_sha256", "seconds", "complete"):
        assert k in on_disk, k
    assert set(on_disk["arms"]) == set(ARM_PRIORITY)  # metrics.json is written with sorted keys; order: eval_result
    for name, a in on_disk["arms"].items():
        assert {"complete", "per_goal", "summary", "arm", "policy"} <= set(a), name
        assert set(a["policy"]) == {"blocked_weight", "blocked_correction", "posterior_margin", "backoff_speed"}
    ev = json.loads((d / "eval_result.json").read_text())
    assert set(ev) == EVAL_KEYS
    assert ev["schema"] == "world2.blocked-eval-result/1" and ev["mode"] == "tune" and ev["scene"] == SCENE
    assert ev["seed"] == 0 and ev["n_goals"] == 2
    assert [a["arm"] for a in ev["arms"]] == ["head", "nohead", "posterior", "costonly"]
    for a in ev["arms"]:
        assert ARM_ROW_KEYS <= set(a) <= ARM_ROW_KEYS | {"skipped"}
    assert {"status", "by_class"} <= set(ev["probe"])
    assert set(ev["identity"]) == {"checkpoint_sha256", "program_sha256", "norm_sha256", "split_provenance_sha256"}
    trained = d.parents[1] / "jepa_train" / SCENE / "predictor.pt"
    prog = d.parents[1] / "proxy" / SCENE / "scene_program.json"
    assert ev["identity"]["checkpoint_sha256"] == _sha(trained)
    assert ev["identity"]["program_sha256"] == _sha(prog)
    assert ev["config_sha256"] == on_disk["config_sha256"] and len(ev["config_sha256"]) == 64
    assert ev["retire_candidate"] in ("posterior", "nohead")
    text = (d / "eval_result.json").read_text()
    assert str(d.parents[2]) not in text and "/tmp" not in text and "/private" not in text
    man = json.loads((d / "manifest.json").read_text())
    assert man["status"] == "done" and metrics["complete"] is True
    assert man["metrics"]["config_sha256"] == ev["config_sha256"] == man["metrics"]["resolved_config_sha256"]
    # tune mode: the resolved config is in the file, and both hashes are its canonical-JSON hash
    assert ev["config"] == man["config"]
    assert "profile" not in man  # M1: the profile block is written in mode eval only
    assert ev["resolved_config_sha256"] == ev["config_sha256"] == hashlib.sha256(canonical(ev["config"])).hexdigest()
    t = ev["timing"]
    assert set(t) == TIMING_KEYS and t["budget_timeout_s"] == 3600 and t["margin_s"] == 300
    assert set(t["arms_s"]) == set(ARM_PRIORITY) and all(v > 0 for v in t["arms_s"].values())
    assert 0 < t["setup_s"] < t["stage_s"] and t["fix_d_s"] >= 0 and t["fix_b_s"] > 0


def canonical(obj: Any) -> bytes:
    from world2.eval.blocked_motion import canonical_json

    return canonical_json(obj)


@pytest.mark.slow
def test_arms_ran_the_tuning_episodes(main_run: tuple[dict[str, Any], Path]) -> None:
    """Every arm's per-goal goal index and start equal ``tuning_episodes.json`` (the file is what ran)."""
    metrics, d = main_run
    eps = json.loads((d / "tuning_episodes.json").read_text())
    want = [(e["goal"], [float(v) for v in e["start"]], [float(v) for v in e["goal_xy"]]) for e in eps if e]
    assert want
    for name, a in metrics["arms"].items():
        got = [(r["goal"], list(r["start_full"]), list(r["goal_full"])) for r in a["per_goal"]]
        assert got == want, name


@pytest.mark.slow
def test_artifact_hashes_match_files(main_run: tuple[dict[str, Any], Path]) -> None:
    _metrics, d = main_run
    hashes = json.loads((d / "artifact_hashes.json").read_text())
    assert set(hashes) == HASHED
    for name, h in hashes.items():
        assert h == _sha(d / name), name
    assert {p.name for p in d.iterdir()} == HASHED | {"artifact_hashes.json", "metrics.json", "manifest.json"}


@pytest.mark.slow
def test_trace_round_trip(main_run: tuple[dict[str, Any], Path]) -> None:
    from world2.eval.blocked_motion import arm_summary, json_safe, load_trace
    from world2.eval.reliability import probe_metrics

    _metrics, d = main_run
    ev = json.loads((d / "eval_result.json").read_text())
    with np.load(d / "trace.npz", allow_pickle=False) as z:
        assert all(np.issubdtype(z[k].dtype, np.number) for k in z.files)
    tr = load_trace(d / "trace.npz")
    by_arm = {a["arm"]: a for a in ev["arms"]}
    assert list(tr["arms"]) == list(by_arm)
    pooled: list[dict[str, Any]] = []
    for name, a in tr["arms"].items():
        assert a["complete"] == by_arm[name]["complete"]
        s = arm_summary(a["per_goal"])
        for k, v in s.items():
            assert by_arm[name][k] == v, (name, k)
        if a["complete"]:
            pooled.extend(a["per_goal"])
    assert json_safe(probe_metrics(pooled)) == ev["probe"]
    with np.load(d / "grid.npz", allow_pickle=False) as g:
        assert {"occupied", "origin", "resolution"} <= set(g.files)


@pytest.mark.slow
def test_tuning_episodes_file_is_the_canonical_list(main_run: tuple[dict[str, Any], Path]) -> None:
    from world2.eval.blocked_motion import DEFAULTS, episodes_json, replay_episodes

    _metrics, d = main_run
    ev = json.loads((d / "eval_result.json").read_text())
    raw = (d / "tuning_episodes.json").read_bytes()
    assert ev["tuning_episodes_sha256"] == hashlib.sha256(raw).hexdigest()
    eps = replay_episodes(d.parents[1] / "proxy" / SCENE, 0, 2, {**DEFAULTS, "yaw_noise": 0.8})
    assert episodes_json(eps) == raw == episodes_json(eps)


@pytest.mark.slow
def test_posterior_rows_carry_posterior_trace(main_run: tuple[dict[str, Any], Path]) -> None:
    metrics, _d = main_run
    post = metrics["arms"]["posterior"]
    assert "skipped" not in post and metrics["fix_b"]["margin"] is not None
    assert post["complete"] and post["per_goal"]
    assert all("posterior_trace" in r for r in post["per_goal"])


def test_write_trace_is_byte_stable(tmp_path: Path) -> None:
    from world2.eval.blocked_motion import load_trace, write_trace

    row = {
        "goal": 1,
        "success": True,
        "drift_m": 0.125,
        "astar_execution": {"success": False},
        "n_est_blocked": 2,
        "seconds": 1.5,
        "probe_classes": ["forward", "reverse"],
        "probe_trace": [{"probe_p": [0.2, 0.9], "probe_blocked_frac": [0.0, 1.0]}],
    }
    arms = {"head": {"complete": True, "per_goal": [row]}, "nohead": {"complete": False, "per_goal": []}}
    write_trace(tmp_path / "a.npz", arms)
    write_trace(tmp_path / "b.npz", arms)
    assert (tmp_path / "a.npz").read_bytes() == (tmp_path / "b.npz").read_bytes()
    assert load_trace(tmp_path / "a.npz")["arms"] == arms


def test_episodes_json_is_byte_stable() -> None:
    from world2.eval.blocked_motion import episodes_json
    from world2.eval.planning_eval import Episode

    ep = Episode(
        goal=3,
        start=np.array([0.1, 1.0 / 3.0]),
        goal_xy=np.array([np.float32(2.5), 1e-17]),
        path=[np.array([0.1, 1.0 / 3.0]), (1.0, 2.0)],
        heading=np.float64(0.7),
        yaw0=-0.25,
    )
    a, b = episodes_json([ep, None]), episodes_json([ep, None])
    assert a == b
    assert a == (
        b'[{"goal":3,"goal_xy":[2.5,1e-17],"heading":0.7,"path":[[0.1,0.3333333333333333],[1.0,2.0]],'
        b'"start":[0.1,0.3333333333333333],"yaw0":-0.25},null]'
    )
    bad = Episode(goal=0, start=np.array([math.nan, 0.0]), goal_xy=np.zeros(2), path=[], heading=0.0, yaw0=0.0)
    with pytest.raises(ValueError):
        episodes_json([bad])


def _redraw_pair() -> tuple[list[Any], list[Any]]:
    """Redrawn episodes (one ``None``) and the rows parsed from the file ``episodes_json`` writes for them."""
    from world2.eval.blocked_motion import episodes_json
    from world2.eval.planning_eval import Episode

    eps: list[Any] = [
        Episode(
            goal=g,
            start=np.array([0.1 * g, 1.0 / 3.0]),
            goal_xy=np.array([2.5 + g, 0.7]),
            path=[np.array([0.1 * g, 1.0 / 3.0]), (1.0, 2.0 + g)],
            heading=3.465326757847421 + g,
            yaw0=-0.25 * g,
        )
        for g in (1, 2)
    ]
    return [eps[0], None, eps[1]], json.loads(episodes_json([eps[0], None, eps[1]]))


def _nudge(x: float, to: float = math.inf) -> float:
    return math.nextafter(x, to)


def test_check_redraw_accepts_equal_and_last_bit_angles() -> None:
    from world2.eval.blocked_motion import check_redraw

    eps, rows = _redraw_pair()
    check_redraw(rows, eps)
    for i in (0, 2):
        rows[i]["heading"] = _nudge(rows[i]["heading"])
        rows[i]["yaw0"] = _nudge(rows[i]["yaw0"], -math.inf)
    check_redraw(rows, eps)
    check_redraw([None], [None])


@pytest.mark.parametrize(
    ("field", "value", "word"),
    [
        ("yaw0", lambda v: v + 1e-9, "yaw0"),
        ("heading", lambda v: v + 1e-9, "heading"),
        ("start", lambda v: [_nudge(v[0]), v[1]], "start"),
        ("goal_xy", lambda v: [v[0], _nudge(v[1])], "goal_xy"),
        ("path", lambda v: [*v[:-1], [1.0, 9.0]], "path"),
        ("goal", lambda v: v + 1, "goal"),
    ],
)
def test_check_redraw_refuses_a_real_difference(field: str, value: Any, word: str) -> None:
    from world2.eval.blocked_motion import check_redraw

    eps, rows = _redraw_pair()
    rows[2][field] = value(rows[2][field])
    with pytest.raises(ValueError, match=rf"episode 2.*{word}"):
        check_redraw(rows, eps)


def test_check_redraw_refuses_length_and_none_mismatch() -> None:
    from world2.eval.blocked_motion import check_redraw

    eps, rows = _redraw_pair()
    with pytest.raises(ValueError, match=r"3.*2|2.*3"):
        check_redraw(rows[:2], eps)
    with pytest.raises(ValueError, match="episode 1"):
        check_redraw([rows[0], rows[0], rows[2]], eps)  # an episode where the redraw has None
    with pytest.raises(ValueError, match="episode 0"):
        check_redraw([None, None, rows[2]], eps)  # None where the redraw has an episode


def _assert_every_file(d: Path) -> dict[str, Any]:
    """Every output exists, the hashes match, the manifest reads ``partial``; returns ``eval_result.json``."""
    hashes = json.loads((d / "artifact_hashes.json").read_text())
    assert set(hashes) == HASHED and all(hashes[n] == _sha(d / n) for n in HASHED)
    assert json.loads((d / "manifest.json").read_text())["status"] == "partial"
    ev: dict[str, Any] = json.loads((d / "eval_result.json").read_text())
    return ev


@pytest.mark.slow
def test_zero_budget_skips_every_arm_and_writes_every_file(upstream: Path, tmp_path: Path) -> None:
    """``budget_s: 0``: the stop check is true before fix B and before every arm, deterministically."""
    from world2.eval.blocked_motion import ARMS, load_trace

    metrics, d = _run(upstream, tmp_path / "ws", ["budget_s=0"])
    assert metrics["complete"] is False and metrics["fix_b"] == {"skipped": "time_budget"}
    assert set(metrics["arms"]) == set(ARMS)
    for a in metrics["arms"].values():
        assert a["complete"] is False and a["per_goal"] == [] and a["skipped"] == "time_budget"
    ev = _assert_every_file(d)
    assert all(a["complete"] is False and a["skipped"] == "time_budget" for a in ev["arms"])
    assert ev["pairing"] == "not_checked" and ev["retire_candidate"] is None
    for k in ("ppg", "rpg", "gpos", "grev", "s_goal_arm"):  # not measured: null, not a measured zero
        assert ev[k] is None and metrics[k] is None, k
    assert load_trace(d / "trace.npz")["arms"] == {a: {"complete": False, "per_goal": []} for a in metrics["arms"]}


@pytest.mark.slow
def test_a_null_coverage_cut_reads_as_the_default(upstream: Path, tmp_path: Path) -> None:
    """``coverage_min_frac: null`` is the default cut here as in the rollouts stage (round 4, finding 11); before,
    the stage stopped in ``float(None)`` when it built its grid. Zero budget: the grid is built, no arm runs."""
    metrics, d = _run(upstream, tmp_path / "ws", ["budget_s=0", "coverage_min_frac=null"])
    assert metrics["complete"] is False and metrics["fix_b"] == {"skipped": "time_budget"}
    _assert_every_file(d)


@pytest.mark.slow
def test_the_checkpoints_rollouts_must_be_finished(upstream: Path, tmp_path: Path) -> None:
    """Round 3 (P2-3): tuning opens the rollouts the checkpoint names for training and validation by name, so
    those names go through the finished-rollout check. Latents with no source record (read unverified) and the
    validation rollout r00002 left with no finished state: the stage stops and names it. Since round 4 the
    latent of r00002 is refused first (a latent with no record must be of a finished rollout); with that latent
    away the checkpoint's own check still names the rollout."""
    from world2.common.io import load_npz, save_npz
    from world2.sim import generation as gen

    prep = tmp_path / "prep"
    shutil.copytree(upstream, prep)
    for p in (prep / "artifacts" / "jepa_features" / SCENE / "latents").glob("*.npz"):
        save_npz(p, **{k: v for k, v in load_npz(p).items() if k != "source_record"})
    ro = prep / "artifacts" / "rollouts" / SCENE / "rollouts"
    (ro / "r00002" / gen.STATE_FILE).unlink()
    with pytest.raises(RuntimeError, match=r"latents in .* are not all of finished rollouts .*\(r00002\)"):
        _run(prep, tmp_path / "ws", ["budget_s=0"])
    (prep / "artifacts" / "jepa_features" / SCENE / "latents" / "r00002.npz").unlink()
    with pytest.raises(RuntimeError, match=r"not all finished rollouts of this run's input \(r00002\)"):
        _run(prep, tmp_path / "ws2", ["budget_s=0"])


@pytest.mark.slow
def test_stop_after_one_episode_leaves_started_arms_incomplete(
    upstream: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stop check that turns true after each arm's first episode: the arm started, stopped early, is incomplete."""
    from world2 import stages
    from world2.eval.blocked_motion import load_trace

    orig = stages.plan_protocol

    def cut(*a: Any, should_stop: Any = None, **k: Any) -> dict[str, Any]:
        calls = [0]

        def once() -> bool:
            calls[0] += 1
            return calls[0] > 1

        return orig(*a, should_stop=once, **k)

    monkeypatch.setattr(stages, "plan_protocol", cut)
    metrics, d = _run(upstream, tmp_path / "ws", ["arms=[head,nohead]", "n_goals=2"])
    assert metrics["complete"] is False
    for a in metrics["arms"].values():
        assert a["complete"] is False and "skipped" not in a and a["planning"]["stopped_early"] is True
        assert len(a["per_goal"]) == 1
    ev = _assert_every_file(d)
    assert ev["pairing"] == "not_checked" and ev["retire_candidate"] is None and ev["ppg"] is None
    tr = load_trace(d / "trace.npz")["arms"]
    assert {a: (t["complete"], len(t["per_goal"])) for a, t in tr.items()} == {"head": (False, 1), "nohead": (False, 1)}


@pytest.mark.slow
def test_posterior_only_no_margin_writes_every_file(
    upstream: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import world2.eval.blocked_motion as bm

    none = {"margin": None, "precision": None, "recall": None, "f1": None, "n_pos": 0}
    monkeypatch.setattr(bm, "choose_margin", lambda *_a, **_k: dict(none))
    metrics, d = _run(upstream, tmp_path / "ws", ["arms=[posterior]", "n_goals=1"])
    post = metrics["arms"]["posterior"]
    assert post["complete"] is False and post["per_goal"] == [] and post["skipped"] == "no_margin"
    ev = _assert_every_file(d)
    assert ev["ppg"] is None and ev["s_goal_arm"] is None
    assert bm.load_trace(d / "trace.npz")["arms"] == {"posterior": {"complete": False, "per_goal": []}}


@pytest.mark.slow
def test_rollouts_of_another_proxy_stop_the_stage(
    upstream: Path, main_run: tuple[dict[str, Any], Path], tmp_path: Path
) -> None:
    """Whole-branch review, P2-4, through the stage: the rollouts folder names the proxy it was made from. With
    that proxy the stage writes ``rollouts_proxy_verified: true``; with the same scene program and other splats it
    stops before any episode, its manifest reads ``failed``, and the rollouts, features and checkpoint it read
    are as they were."""
    from world2 import stages
    from world2.common.budget import TimeBudget
    from world2.common.io import load_json, sha256_file
    from world2.common.paths import Workspace
    from world2.recon.gaussians import GaussianSet

    assert main_run[0]["rollouts_proxy_verified"] is True and main_run[0]["rollouts_proxy_reason"] == ""
    shutil.copytree(upstream, tmp_path / "ws")
    ws = Workspace(tmp_path / "ws")
    splats_pt = ws.stage_dir("proxy", SCENE, create=False) / "splats.pt"
    splats = GaussianSet.load_pt(splats_pt)
    splats.means = splats.means + 0.01
    splats.save_pt(splats_pt)

    def read() -> dict[str, str]:
        kept = [ws.stage_dir(st, SCENE, create=False) for st in ("rollouts", "jepa_features", "jepa_train")]
        return {str(p.relative_to(ws.root)): sha256_file(p) for d in kept for p in sorted(d.rglob("*")) if p.is_file()}

    before = read()
    cfg = stages.load_stage_config("blocked_motion", SCENE, TINY)
    with pytest.raises(RuntimeError, match=r"blocked_motion: the rollouts input .* was made from another proxy"):
        stages.run("blocked_motion", SCENE, cfg, ws, TimeBudget.unlimited())
    d = ws.stage_dir("blocked_motion", SCENE, create=False)
    assert load_json(d / "manifest.json")["status"] == "failed"
    assert not (d / "trace.npz").exists() and not (d / "metrics.json").exists()
    assert read() == before


def _run_empty(dest: Path, extra: list[str]) -> None:
    """``blocked_motion`` on an empty workspace: for checks that must raise before any input is read."""
    from world2 import stages
    from world2.common.budget import TimeBudget
    from world2.common.paths import Workspace

    ws = Workspace(dest)
    stages.run(
        "blocked_motion",
        SCENE,
        stages.load_stage_config("blocked_motion", SCENE, [*TINY, *extra]),
        ws,
        TimeBudget.unlimited(),
    )


def test_unknown_arm_raises_before_any_episode(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="bogus"):
        _run_empty(tmp_path / "ws", ["arms=[head,bogus]"])
    assert not (tmp_path / "ws" / "artifacts" / "blocked_motion" / SCENE / "trace.npz").exists()


def test_unknown_mode_raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="mode"):
        _run_empty(tmp_path / "b", ["mode=other"])


@pytest.mark.slow
def test_fix_d_replacement_speed_reaches_every_arm(upstream: Path, tmp_path: Path) -> None:
    metrics, d = _run(upstream, tmp_path / "ws", ["fix_d.min_frac=1.0", "arms=[head,nohead]", "n_goals=1"])
    fd = metrics["fix_d"]
    if fd["n_reverse"] == 0:
        pytest.fail("the SimRoom training rollouts hold no reverse frame; fix D cannot fire")
    assert fd["fires"] is True and fd["backoff_speed_used"] == fd["replacement_speed"]
    for a in metrics["arms"].values():
        assert a["policy"]["backoff_speed"] == fd["replacement_speed"]
    ev = json.loads((d / "eval_result.json").read_text())
    assert [a["policy"]["backoff_speed"] for a in ev["arms"]] == [fd["replacement_speed"]] * 2
    assert ev["fix_b"] == {"skipped": "arm_not_requested"}
    man = json.loads((d / "manifest.json").read_text())  # fix D works on a copy: the launched config is unchanged
    assert man["config"]["backoff_speed"] == -0.5 and ev["config"]["backoff_speed"] == -0.5


@pytest.mark.slow
def test_no_margin_skips_posterior(upstream: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import world2.eval.blocked_motion as bm

    none = {"margin": None, "precision": None, "recall": None, "f1": None, "n_pos": 0}
    monkeypatch.setattr(bm, "choose_margin", lambda *_a, **_k: dict(none))
    metrics, d = _run(upstream, tmp_path / "ws", ["arms=[nohead,posterior]", "n_goals=1"])
    post = metrics["arms"]["posterior"]
    assert post["complete"] is False and post["per_goal"] == [] and post["skipped"] == "no_margin"
    assert metrics["arms"]["nohead"]["complete"] is True
    ev = json.loads((d / "eval_result.json").read_text())
    assert ev["retire_candidate"] == "nohead" and ev["fix_b"]["margin"] is None
    assert metrics["complete"] is False


@pytest.mark.slow
def test_should_stop_default_leaves_planning_output_unchanged() -> None:
    from world2.eval.planning_eval import planning_success
    from world2.jepa.planner import CemConfig
    from world2.render.backend import CpuSplatRenderer

    def plan(**kw: Any) -> dict[str, Any]:
        room, assets, enc, model = _tiny_world()
        norm = {"mean": [0.0] * 64, "std": [1.0] * 64}
        return planning_success(
            room.program,
            assets,
            CpuSplatRenderer(),
            enc,
            model,
            norm,
            n_goals=1,
            max_steps=4,
            image=(64, 48),
            cem=CemConfig(**TINY_CEM),
            seed=0,
            context=2,
            clip_len=8,
            **kw,
        )

    def text(out: dict[str, Any]) -> str:  # NaN != NaN in a dict compare (an undefined AUROC); compare the JSON
        return json.dumps(strip_timing(out), sort_keys=True)

    base = plan()
    assert "stopped_early" not in base
    assert text(plan(should_stop=lambda: False)) == text(base)
    stopped = plan(should_stop=lambda: True)
    assert stopped["stopped_early"] is True and stopped["per_goal"] == [] and stopped["n_goals"] == 0


def test_shared_config_keys_equal_jepa_plan_eval() -> None:
    from world2.common.config import load_yaml

    bm = load_yaml(REPO / "configs" / "blocked_motion.yaml")
    pe = load_yaml(REPO / "configs" / "jepa_plan_eval.yaml")
    shared = [
        "encoder",
        "renderer",
        "max_steps",
        "image",
        "cem",
        "waypoints",
        "lookahead_m",
        "collision_margin_m",
        "localization",
        "yaw_source",
        "backoff_after",
        "backoff_steps",
        "backoff_speed",
        "reloc_every",
        "reloc",
        "goal_radius",
        "yaw_noise",
        "coverage_mask",
        "context",
        "goal_clip",
        "clip_len",
    ]
    for k in shared:
        assert k in bm and bm[k] == pe[k], k
    assert bm["mode"] == "tune" and bm["budget_s"] is None and bm["seed"] == 0 and bm["n_goals"] == 20
    assert bm["arms"] == ["head", "nohead", "posterior", "costonly"] and bm["fix_b"] == {"subsample": 300}


def test_kernel_render_lists_the_four_upstreams(tmp_path: Path) -> None:
    from world2.kaggle.cli import GPU_STAGES, render_kernel, stage_kaggle_config

    assert "blocked_motion" in GPU_STAGES
    kcfg = stage_kaggle_config("blocked_motion")
    assert kcfg["timeout_s"] == 3600 and kcfg["margin_s"] == 300 and kcfg["accelerator"] == "NvidiaTeslaT4"
    folder = render_kernel("blocked_motion", "mipnerf360_room", user="tester", out_root=tmp_path)
    meta = json.loads((folder / "kernel-metadata.json").read_text())
    want = [f"tester/world2-{s.replace('_', '-')}-mipnerf360-room" for s in ("proxy", "rollouts")]
    want += [f"tester/world2-{s.replace('_', '-')}-mipnerf360-room" for s in ("jepa_features", "jepa_train")]
    assert meta["kernel_sources"] == want
    assert meta["machine_shape"] == "NvidiaTeslaT4"
    assert "--margin-s 300" in (folder / "run.py").read_text()


# --- Task 8: the frozen profile (S2 §6.1), eval mode and the identity checks (S2 §6.2), the n_goals rule (D13) ---


def test_committed_profile_is_written_by_code() -> None:
    """``configs/validation/blocked-motion-eval.yaml`` is written by code in either state: the blank layout before
    the freeze, the frozen values after it. Its bytes are ``render_profile`` of what the loader reads, and its sha256
    is that of the raw bytes."""
    from world2.eval.blocked_motion import PROFILE_PATH, blank_profile, load_blocked_profile, render_profile

    assert PROFILE_PATH == PROFILE
    raw = (REPO / PROFILE).read_bytes()
    prof = load_blocked_profile(REPO)
    assert raw == render_profile(prof.values)
    assert prof.path == PROFILE and prof.sha256 == hashlib.sha256(raw).hexdigest()
    if prof.values["frozen"] is False:
        assert raw == render_profile(blank_profile("mipnerf360_room"))
    else:
        v = prof.values
        assert v["frozen"] is True and v["scene"] == "mipnerf360_room"
        for key in ("n_goals", "retire_candidate", "tuning_episodes_sha256", "seeds"):
            assert v[key] is not None, key
        assert v["seeds"]["tuning"] != v["seeds"]["evaluation"]


def _write_profile(root: Path, values: dict[str, Any]) -> None:
    from world2.eval.blocked_motion import render_profile

    (root / PROFILE).parent.mkdir(parents=True, exist_ok=True)
    (root / PROFILE).write_bytes(render_profile(values))


def test_frozen_profile_round_trips_with_the_same_header(tmp_path: Path) -> None:
    """A frozen file written by code reads back and re-renders to the same bytes; the header is the blank's header."""
    from world2.eval import blocked_motion as bm

    arms = ["head", "nohead"]
    v = bm.blank_profile("mipnerf360_room")
    v.update(
        frozen=True,
        config={"mode": "eval", "arms": arms, "seed": bm.SEEDS["evaluation"], "n_goals": 20, "backoff_speed": -0.5},
        arms=arms,
        retire_candidate="nohead",
        backoff_speed=-0.5,
        n_goals=20,
        tuning={"seed": 0, "n_goals": 20},
        tuning_episodes_sha256="e" * 64,
        identity=dict.fromkeys(bm.IDENTITY_KEYS, "f" * 64),
        launch={**{k: {"suffix": "-t1", "version": 1} for k in bm.LAUNCH_UPSTREAM}, "kernel_suffix": "-e1"},
        plan={**dict.fromkeys(bm.PLAN_KEYS, 1), "need": None, "n_goals": 20, "capped": False},
    )
    _write_profile(tmp_path, v)
    raw = (tmp_path / PROFILE).read_bytes()
    prof = bm.load_blocked_profile(tmp_path)
    assert prof.values["frozen"] is True
    assert raw == bm.render_profile(prof.values)
    assert b"the freeze commit replaces it with the frozen values" in raw
    assert b"The committed file is the blank layout" not in raw


def test_profile_loader_is_strict(tmp_path: Path) -> None:
    from world2.eval.blocked_motion import blank_profile, load_blocked_profile

    v = blank_profile(SCENE)
    v["extra"] = 1
    _write_profile(tmp_path, v)
    with pytest.raises(ValueError, match="extra"):
        load_blocked_profile(tmp_path)
    v = blank_profile(SCENE)
    del v["n_goals"]
    _write_profile(tmp_path, v)
    with pytest.raises(ValueError, match="n_goals"):
        load_blocked_profile(tmp_path)
    v = blank_profile(SCENE)
    v["plan"]["bogus"] = 2
    _write_profile(tmp_path, v)
    with pytest.raises(ValueError, match="bogus"):
        load_blocked_profile(tmp_path)
    v = blank_profile(SCENE)
    v["frozen"] = True
    _write_profile(tmp_path, v)
    with pytest.raises(ValueError, match="frozen"):
        load_blocked_profile(tmp_path)
    with pytest.raises(ValueError, match="relative"):
        load_blocked_profile(tmp_path, str(tmp_path / PROFILE))


def test_default_policy_arm_reads_the_profile_values() -> None:
    """``default_policy_arm`` takes ``BlockedProfile.values`` as is (top-level ``backoff_speed`` and
    ``posterior_margin``); a blank profile's nulls leave the stage's own values."""
    from world2 import stages
    from world2.eval.blocked_motion import blank_profile, default_policy_arm

    cfg = stages.load_stage_config("jepa_plan_eval", "mipnerf360_room")
    v = blank_profile("mipnerf360_room")
    assert default_policy_arm(cfg, v) == "head"
    v.update(backoff_speed=-0.5, posterior_margin=0.05)
    assert default_policy_arm(cfg, v) == "head"
    v["backoff_speed"] = -0.25  # the stage runs -0.5: no arm matches
    with pytest.raises(ValueError, match="no arm matches"):
        default_policy_arm(cfg, v)


def _is_number(node: ast.expr | None) -> bool:
    """A numeric literal, signed or not (``0.8``, ``-1``, ``+.5``); a bool is not one."""
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        node = node.operand
    return isinstance(node, ast.Constant) and type(node.value) in (int, float)


# the policy keys of ``stages.STAGE_POLICY_DEFAULTS`` and the literal each takes (a bool is not a number)
POLICY_KEYS = {"yaw_noise": "number", "backoff_speed": "number", "blocked_correction": "string"}


def _is_policy_literal(node: ast.expr | None, key: str) -> bool:
    if POLICY_KEYS[key] == "string":
        return isinstance(node, ast.Constant) and isinstance(node.value, str)
    return _is_number(node)


def _target_name(target: ast.expr) -> str | None:
    """The name an assignment binds: ``x``, ``obj.x`` or ``d["x"]`` (a constant key); else None."""
    if isinstance(target, ast.Name):
        return target.id
    if isinstance(target, ast.Attribute):
        return target.attr
    if isinstance(target, ast.Subscript) and isinstance(target.slice, ast.Constant):
        key = target.slice.value
        return key if isinstance(key, str) else None
    return None


def _policy_literals(src: Path) -> list[tuple[str, int, str, str]]:
    """Every literal bound to a policy key in the package (a number for ``yaw_noise`` and ``backoff_speed``, a
    string for ``blocked_correction``), as ``(path, line, key, kind)``: a keyword argument (``f(yaw_noise=0.8)``), a
    parameter default, a dict key, an assignment to a name, attribute or constant subscript (``p["yaw_noise"] =
    0.8``), or the default of ``.get("yaw_noise", 0.8)`` / ``.pop`` / ``.setdefault``, positional or ``default=``.
    Only the name of the key counts, so ``yaw_source="head"`` or a comparison with
    ``"posterior"`` is not one. The dict assigned to ``STAGE_POLICY_DEFAULTS`` is reported with that kind, the one
    allowed copy; the dicts inside the value assigned to ``ARMS`` with kind ``ARMS`` (each arm's own setting of
    ``blocked_correction``, which no default stands in for)."""
    found: list[tuple[str, int, str, str]] = []
    for f in sorted(src.rglob("*.py")):
        path = f.relative_to(src).as_posix()
        tree = ast.parse(f.read_text(encoding="utf-8"), filename=str(f))
        allowed: dict[int, str] = {}
        for node in ast.walk(tree):
            if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                bound = {t.id for t in targets if isinstance(t, ast.Name)}
                if "STAGE_POLICY_DEFAULTS" in bound and isinstance(node.value, ast.Dict):
                    allowed[id(node.value)] = "STAGE_POLICY_DEFAULTS"
                if "ARMS" in bound and isinstance(node.value, ast.Dict):
                    allowed.update((id(d), "ARMS") for d in node.value.values if isinstance(d, ast.Dict))
        for node in ast.walk(tree):
            hits: list[tuple[int, str, str]] = []
            if isinstance(node, ast.keyword) and node.arg in POLICY_KEYS and _is_policy_literal(node.value, node.arg):
                hits.append((node.value.lineno, node.arg, "keyword"))
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                a = node.args
                positional = [*a.posonlyargs, *a.args]
                pairs = [
                    *zip(positional[len(positional) - len(a.defaults) :], a.defaults, strict=True),
                    *zip(a.kwonlyargs, a.kw_defaults, strict=True),
                ]
                hits += [
                    (d.lineno, arg.arg, "parameter")
                    for arg, d in pairs
                    if arg.arg in POLICY_KEYS and d and _is_policy_literal(d, arg.arg)
                ]
            elif isinstance(node, ast.Dict):
                kind = allowed.get(id(node), "dict")
                for k, v in zip(node.keys, node.values, strict=True):
                    if isinstance(k, ast.Constant) and k.value in POLICY_KEYS and _is_policy_literal(v, k.value):
                        hits.append((v.lineno, k.value, kind))
            elif isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                names = [_target_name(t) for t in targets]
                hits += [
                    (node.lineno, n, "assignment")
                    for n in names
                    if n in POLICY_KEYS and _is_policy_literal(node.value, n)
                ]
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.args:
                first = node.args[0]
                given = [k.value for k in node.keywords if k.arg == "default"]
                default = node.args[1] if len(node.args) >= 2 else (given[0] if given else None)
                name = first.value if isinstance(first, ast.Constant) and isinstance(first.value, str) else None
                is_key = name in POLICY_KEYS and _is_policy_literal(default, str(name))
                if node.func.attr in ("get", "pop", "setdefault") and default is not None and name and is_key:
                    hits.append((default.lineno, name, f".{node.func.attr} default"))
            found += [(path, line, key, kind) for line, key, kind in hits]
    return sorted(found)


def test_the_policy_literal_scan_finds_each_copy_and_no_other_parameter(tmp_path: Path) -> None:
    """The scan behind the one-source test: every way of binding a literal to a policy key is found, while
    ``yaw_source="head"``, comparisons, non-literal values, ``None`` and the other keys of a dict are not."""
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "m.py").write_text(
        """STAGE_POLICY_DEFAULTS = {"blocked_correction": "head", "backoff_speed": -0.5, "yaw_noise": 0.8}
ARMS = {"head": {"blocked_weight": 2.0, "blocked_correction": "head"}}


def f(blocked_correction="head", yaw_source="head", backoff_speed=-0.5, *, yaw_noise=0.8, image=(64, 48)):
    if blocked_correction == "posterior" or yaw_source == "head":
        return {"blocked_correction": "none", "localization": "gt", "yaw_noise": True}
    g(blocked_correction="posterior", yaw_source="command", backoff_speed=STAGE_POLICY_DEFAULTS["backoff_speed"])
    cfg.get("backoff_speed", -0.5)
    cfg.get("yaw_source", "head")
    cfg.setdefault("blocked_correction", "head")
    cfg.get("yaw_noise", None)
    self.yaw_noise = 0.8
    yaw_source = "head"
    backoff_speed: float = -0.25
    blocked_correction = cfg["blocked_correction"]
    p["backoff_speed"] = -0.5
    p["blocked_correction"] = "head"
    p["yaw_source"] = "head"
    p[key] = -0.5
    cfg.get("blocked_correction", default="head")
    cfg.pop("yaw_noise", default=0.8)
    cfg.get("yaw_source", default="head")
    cfg.get("backoff_speed", default=None)
""",
        encoding="utf-8",
    )
    m = "sub/m.py"
    assert _policy_literals(tmp_path) == [
        (m, 1, "backoff_speed", "STAGE_POLICY_DEFAULTS"),
        (m, 1, "blocked_correction", "STAGE_POLICY_DEFAULTS"),
        (m, 1, "yaw_noise", "STAGE_POLICY_DEFAULTS"),
        (m, 2, "blocked_correction", "ARMS"),
        (m, 5, "backoff_speed", "parameter"),
        (m, 5, "blocked_correction", "parameter"),
        (m, 5, "yaw_noise", "parameter"),
        (m, 7, "blocked_correction", "dict"),
        (m, 8, "blocked_correction", "keyword"),
        (m, 9, "backoff_speed", ".get default"),
        (m, 11, "blocked_correction", ".setdefault default"),
        (m, 13, "yaw_noise", "assignment"),
        (m, 15, "backoff_speed", "assignment"),
        (m, 17, "backoff_speed", "assignment"),
        (m, 18, "blocked_correction", "assignment"),
        (m, 21, "blocked_correction", ".get default"),
        (m, 22, "yaw_noise", ".pop default"),
    ]


def test_stage_policy_is_the_one_source_of_the_policy_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    """[111] + [199] ``stages.stage_policy`` fills the stage's policy defaults once; ``default_policy_arm``,
    ``freeze`` and the run config read it, and no other copy of the literals is left."""
    import re

    from world2 import stages
    from world2.eval import blocked_motion as bm

    assert stages.STAGE_POLICY_DEFAULTS == {"blocked_correction": "head", "backoff_speed": -0.5, "yaw_noise": 0.8}
    assert stages.stage_policy({}) == {
        "blocked_correction": "head",
        "posterior_margin": None,
        "backoff_speed": -0.5,
        "yaw_noise": 0.8,
    }
    cfg = {"blocked_correction": "none", "posterior_margin": 0.05, "backoff_speed": -0.25, "yaw_noise": 0.4}
    assert stages.stage_policy(cfg) == cfg
    seen: list[Any] = []
    real = stages.stage_policy

    def spy(c: Any) -> dict[str, Any]:
        seen.append(c)
        return real(c)

    monkeypatch.setattr(stages, "stage_policy", spy)
    v = bm.blank_profile("mipnerf360_room")
    no_policy = {"cem": {"blocked_weight": 2.0}}  # no policy key: every policy value comes from the defaults
    assert bm.default_policy_arm(no_policy, v) == "head" and seen == [no_policy]
    src = Path(__file__).parents[1] / "src" / "world2"
    literal = re.compile(r"""get\(\s*["'](yaw_noise|backoff_speed|blocked_correction)["']\s*,\s*[-"'0-9]""")
    for f in (src / "stages.py", src / "eval" / "blocked_motion.py"):
        assert not literal.findall(f.read_text()), f
    assert "yaw_noise" not in bm.DEFAULTS
    # [337] (a): no other copy of a policy default anywhere in the package; only STAGE_POLICY_DEFAULTS holds them,
    # beside the arms' own settings of blocked_correction in blocked_motion.ARMS
    copies = _policy_literals(src)
    assert [c for c in copies if c[3] not in ("STAGE_POLICY_DEFAULTS", "ARMS")] == [], copies
    defaults = [(path, key) for path, _, key, kind in copies if kind == "STAGE_POLICY_DEFAULTS"]
    assert defaults == [("stages.py", key) for key in sorted(stages.STAGE_POLICY_DEFAULTS)], copies
    arms = [(path, key) for path, _, key, kind in copies if kind == "ARMS"]
    assert arms == [("eval/blocked_motion.py", "blocked_correction")] * len(bm.ARMS), copies


def test_planning_success_draws_with_the_stage_yaw_noise_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """[337] (a): ``planning_success`` without ``yaw_noise`` draws its episodes with
    ``STAGE_POLICY_DEFAULTS["yaw_noise"]``, not a second copy of the number."""
    from world2 import stages
    from world2.eval import planning_eval as pe
    from world2.render.backend import CpuSplatRenderer

    class DrawnError(Exception):
        pass

    seen: list[float] = []

    def spy(grid: Any, n_goals: int, seed: int, yaw_noise: float, *args: Any, **kwargs: Any) -> Any:
        seen.append(yaw_noise)
        raise DrawnError

    monkeypatch.setattr(pe, "sample_episodes", spy)
    monkeypatch.setitem(stages.STAGE_POLICY_DEFAULTS, "yaw_noise", 0.25)
    room, assets, enc, model = _tiny_world()
    with pytest.raises(DrawnError):
        pe.planning_success(room.program, assets, CpuSplatRenderer(), enc, model, None, n_goals=1)
    with pytest.raises(DrawnError):
        pe.planning_success(room.program, assets, CpuSplatRenderer(), enc, model, None, n_goals=1, yaw_noise=0.5)
    assert seen == [0.25, 0.5]


def test_planning_success_takes_the_stage_blocked_correction_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """[337] (a): ``planning_success`` without ``blocked_correction`` uses
    ``STAGE_POLICY_DEFAULTS["blocked_correction"]``, not a second copy; a value passed in is used as given."""
    from world2 import stages
    from world2.eval import planning_eval as pe
    from world2.render.backend import CpuSplatRenderer

    class DrawnError(Exception):
        pass

    def no_draw(*args: Any, **kwargs: Any) -> Any:
        raise DrawnError

    room, assets, enc, model = _tiny_world()
    with monkeypatch.context() as mp:
        mp.setitem(stages.STAGE_POLICY_DEFAULTS, "blocked_correction", "maybe")
        with pytest.raises(ValueError, match="got 'maybe'"):
            pe.planning_success(room.program, assets, CpuSplatRenderer(), enc, model, None, n_goals=1)
        mp.setattr(pe, "sample_episodes", no_draw)
        with pytest.raises(DrawnError):  # passed in, the value is checked and used, and the episodes are drawn
            pe.planning_success(
                room.program, assets, CpuSplatRenderer(), enc, model, None, n_goals=1, blocked_correction="head"
            )


def test_planning_success_backs_off_at_the_stage_backoff_speed_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """[337] (a): ``planning_success`` without ``backoff_speed`` reverses at ``STAGE_POLICY_DEFAULTS["backoff_speed"]``,
    not at a second copy; a value passed in is used as given. The back-off scenario of ``test_jepa``: full speed
    into the table, reversing after 3 blocked steps; the first back-off step's override holds the speed."""
    from world2 import stages
    from world2.capture.synthetic import SimRoomSpec, make_simroom
    from world2.eval import planning_eval as pe
    from world2.jepa.encoder import TinyEncoder
    from world2.jepa.planner import CemConfig
    from world2.jepa.predictor import ActionConditionedPredictor, PredictorConfig
    from world2.render.backend import CpuSplatRenderer
    from world2.render.compositor import SceneAssets

    class BackedOffError(Exception):
        pass

    speeds: list[float] = []

    def spy(model: Any, z_ctx: Any, override: Any, *args: Any, **kwargs: Any) -> Any:
        speeds.append(float(override[0, 0]))
        raise BackedOffError

    monkeypatch.setattr(pe, "evaluate_sequence", spy)
    table = make_simroom(SimRoomSpec(spacing=0.25, image_w=32, image_h=24, n_ring=4, n_corner=0, objects=["table"]))
    t_assets = SceneAssets.from_program(table.program, table.gaussians, spacing=0.25)
    t_enc = TinyEncoder(latent_dim=8, size=16, tubelet=2, grid=(2, 2))
    t_model = ActionConditionedPredictor(PredictorConfig(latent_dim=8, n_tokens=4, d_model=32, n_layers=1, n_heads=4))
    full_speed = CemConfig(
        horizon=2,
        n_samples=4,
        n_elite=2,
        n_iter=1,
        action_low=[1.0, 0.0],
        action_high=[1.0, 0.0],
        pose_anchor="current",
    )
    common: dict[str, Any] = {
        "cem": full_speed,
        "max_steps": 12,
        "fps": 4,
        "image": (32, 24),
        "context": 2,
        "clip_len": 4,
        "yaw_noise": 0.0,
        "waypoints": False,
        "localization": "gt",
        "goals": [(np.array([-1.6, -0.4]), np.array([1.6, -0.4]))],  # straight through the table at the origin
        "backoff_after": 3,
    }
    monkeypatch.setitem(stages.STAGE_POLICY_DEFAULTS, "backoff_speed", -0.3)
    for given in ({}, {"backoff_speed": -0.7}):
        with pytest.raises(BackedOffError):
            pe.planning_success(table.program, t_assets, CpuSplatRenderer(), t_enc, t_model, None, **common, **given)
    assert speeds == pytest.approx([-0.3, -0.7])


def test_unfrozen_profile_raises_before_any_input(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import world2.common.paths as paths

    root = _tiny_root(tmp_path / "root")
    monkeypatch.setattr(paths, "repo_root", lambda: root)
    with pytest.raises(ValueError, match="frozen"):
        _run_empty(tmp_path / "ws", ["mode=eval"])
    assert not (tmp_path / "ws" / "artifacts" / "blocked_motion" / SCENE / "trace.npz").exists()


def test_plan_n_goals_rule() -> None:
    from world2.eval.blocked_motion import plan_n_goals, support_inputs

    kw = {"s_goal_arm": 1.0, "n_arms": 2, "bootstrap_s": 100.0, "margin_s": 300.0, "setup_s": 600.0}
    out = plan_n_goals(ppg=5.0, rpg=3.0, gpos=1.0, grev=0.5, remaining_s=10000, **kw)
    assert out == {"n_goals": 60, "need": 40.0, "cap": 4500, "capped": False}  # need = max(40, 10, 10, 10)
    out = plan_n_goals(ppg=5.0, rpg=3.0, gpos=1.0, grev=0.5, remaining_s=1100, **kw)
    assert out == {"n_goals": 40, "need": 40.0, "cap": 40, "capped": True}  # 100 s / 2 arm-s per goal = 50 -> 40
    out = plan_n_goals(ppg=0.0, rpg=3.0, gpos=1.0, grev=0.5, remaining_s=1100, **kw)
    assert out == {"n_goals": 40, "need": None, "cap": 40, "capped": True}  # no positives: need is infinite
    out = plan_n_goals(ppg=5.0, rpg=3.0, gpos=1.0, grev=0.5, remaining_s=1010, **kw)
    assert out["n_goals"] == 0 and out["cap"] == 0
    # 400 positives and 60 reverse positives, all on goal 0 of 20 tuning goals: gpos = grev = 1/20 -> need 200
    rows = [
        {
            "goal": g,
            "probe_classes": ["forward"] * 340 + ["reverse"] * 60,
            "probe_trace": [{"probe_blocked_frac": [1.0] * 400}],
        }
        if g == 0
        else {"goal": g}
        for g in range(20)
    ]
    sup = support_inputs(rows, 20)
    assert sup["gpos"] == sup["grev"] == 0.05
    out = plan_n_goals(**{k: sup[k] for k in ("ppg", "rpg", "gpos", "grev")}, remaining_s=10**6, **kw)
    assert out["need"] == pytest.approx(200.0) and out["n_goals"] == 260 and out["capped"] is False


def test_verify_identity_names_the_field(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from world2.common.io import sha256_bytes
    from world2.eval.blocked_motion import blank_profile, canonical_json, verify_identity
    from world2.jepa.splits import data_signature

    ck, prog = tmp_path / "predictor.pt", tmp_path / "scene_program.json"
    ck.write_bytes(b"checkpoint")
    prog.write_bytes(b"{}")
    clips = [(np.zeros((2, 3), np.float32),), (np.ones((2, 3), np.float32),)]
    names = ["r00000", "r00001"]
    prov = {
        "data_sha256": data_signature(clips, names),
        "train_rollouts": ["r00000"],
        "val_rollouts": ["r00001"],
        "normalization": "training_frames",
    }
    norm = {"mean": [0.0], "std": [1.0], "scope": "training_frames"}
    ds = SimpleNamespace(clips=clips, names=names)
    v = blank_profile(SCENE)
    v["identity"] = {
        "checkpoint_sha256": hashlib.sha256(b"checkpoint").hexdigest(),
        "program_sha256": hashlib.sha256(b"{}").hexdigest(),
        "split_provenance_sha256": sha256_bytes(canonical_json(prov)),
        "norm_sha256": sha256_bytes(canonical_json(norm)),
    }
    prof = SimpleNamespace(values=v)
    verify_identity(prof, ck, prog, ds, prov, norm)  # passes
    ck.write_bytes(b"checkpoinT")
    with pytest.raises(ValueError, match="checkpoint_sha256"):
        verify_identity(prof, ck, prog, ds, prov, norm)
    ck.write_bytes(b"checkpoint")
    with pytest.raises(ValueError, match="program_sha256"):
        prog.write_bytes(b"{ }")
        verify_identity(prof, ck, prog, ds, prov, norm)
    prog.write_bytes(b"{}")
    with pytest.raises(ValueError, match="norm_sha256"):
        verify_identity(prof, ck, prog, ds, prov, {**norm, "std": [2.0]})
    other = SimpleNamespace(clips=[clips[0], (np.full((2, 3), 2, np.float32),)], names=names)
    with pytest.raises(ValueError, match="data_sha256"):  # the features changed under the same names
        verify_identity(prof, ck, prog, other, prov, norm)
    bad = {**prov, "val_rollouts": ["r00000"]}
    v["identity"]["split_provenance_sha256"] = sha256_bytes(canonical_json(bad))
    with pytest.raises(ValueError, match="train_rollouts"):
        verify_identity(prof, ck, prog, ds, bad, norm)
    bad = {**prov, "normalization": "all_frames"}
    v["identity"]["split_provenance_sha256"] = sha256_bytes(canonical_json(bad))
    with pytest.raises(ValueError, match="normalization"):
        verify_identity(prof, ck, prog, ds, bad, norm)


@pytest.mark.slow
def test_freeze_writes_a_frozen_profile(frozen: Path, main_run: tuple[dict[str, Any], Path]) -> None:
    from world2.eval.blocked_motion import load_blocked_profile

    prof = load_blocked_profile(frozen)
    v = prof.values
    ev = json.loads((main_run[1] / "eval_result.json").read_text())
    assert v["frozen"] is True and v["scene"] == SCENE
    assert v["n_goals"] == v["plan"]["n_goals"] == 20
    # cap is exactly 20 unless the measured run is so fast that one second of --remaining-s is worth over 15 goals
    assert v["plan"]["cap"] == 20 or (
        v["plan"]["cap"] > 20 and _measured_plan_inputs(main_run[1])[1] < EXACT_CAP_PER_GOAL
    )
    assert v["tuning"] == {"seed": 0, "n_goals": 2} and v["tuning_episodes_sha256"] == ev["tuning_episodes_sha256"]
    assert v["identity"] == ev["identity"] and v["retire_candidate"] == ev["retire_candidate"]
    assert v["backoff_speed"] == ev["fix_d"]["backoff_speed_used"]
    if ev["retire_candidate"] == "posterior":
        assert v["posterior_margin"] == ev["fix_b"]["margin"] and "posterior" in v["arms"]
    assert v["launch"]["jepa_train"] == {"suffix": "-v4", "version": 4} and v["launch"]["kernel_suffix"] == "-eval1"
    assert str(frozen) not in (frozen / PROFILE).read_text()  # no absolute path


def _refused(capsys: pytest.CaptureFixture[str], args: list[str], reason: str) -> None:
    """``freeze`` with ``args`` exits 2 on the uniform refusal path and names ``reason``."""
    from world2.eval.blocked_motion import main

    assert main(["freeze", *args, *LAUNCH]) == 2
    out = capsys.readouterr().out
    assert out.startswith("freeze: refused: ") and reason in out, out


def _drop_file(src: Path, dst: Path, name: str) -> None:
    """Copy the pull ``src`` to ``dst`` without ``name``, and without its entry in ``artifact_hashes.json``."""
    shutil.copytree(src, dst)
    (dst / name).unlink()
    hashes = json.loads((dst / "artifact_hashes.json").read_text())
    del hashes[name]
    (dst / "artifact_hashes.json").write_text(json.dumps(hashes))


@pytest.mark.slow
def test_freeze_refusals(
    frozen: Path, main_run: tuple[dict[str, Any], Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import world2.common.paths as paths

    d = main_run[1]
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(paths, "repo_root", lambda: frozen)
        before = (frozen / PROFILE).read_bytes()
        _refused(capsys, _freeze_args(d), "is already frozen")  # a frozen profile is never overwritten
        assert (frozen / PROFILE).read_bytes() == before
    root = _tiny_root(tmp_path / "root")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(paths, "repo_root", lambda: root)
        args = _freeze_args(d)
        too_short = _freeze_args(d, _too_short_remaining(*_measured_plan_inputs(d)))
        _refused(capsys, too_short, "n_goals is 0")  # cap < 20, for any measured timing
        neg = [a if not a.startswith("--push-timeout-s") else "--push-timeout-s=10" for a in args]
        _refused(capsys, neg, "bootstrap_s = push_timeout_s - budget_timeout_s")  # negative
        bad = tmp_path / "pull"
        shutil.copytree(d, bad)
        (bad / "tuning_episodes.json").write_bytes(b"[]")
        _refused(capsys, ["--pull", str(bad), *args[2:]], "does not match artifact_hashes.json")
        for name in ("tuning_episodes.json", "grid.npz", "trace.npz"):  # [197] missing, and not in the hashes
            gone = tmp_path / f"no-{name}"
            _drop_file(d, gone, name)
            _refused(capsys, ["--pull", str(gone), *args[2:]], f"{name} is missing")
        nohash = tmp_path / "no-hashes"
        shutil.copytree(d, nohash)
        (nohash / "artifact_hashes.json").unlink()
        _refused(capsys, ["--pull", str(nohash), *args[2:]], "artifact_hashes.json is missing")
        assert b"frozen: false" in (root / PROFILE).read_bytes()


@pytest.mark.slow
@pytest.mark.timeout(EVAL_RUN_TIMEOUT_S)
def test_freeze_refuses_short_budget_and_eval_pulls(
    main_run: tuple[dict[str, Any], Path],
    eval_run: tuple[dict[str, Any], Path],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import world2.common.paths as paths
    from world2.eval import blocked_motion as bm

    root = _tiny_root(tmp_path / "root")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(paths, "repo_root", lambda: root)
        args = _freeze_args(main_run[1])
        _refused(capsys, ["--pull", str(eval_run[1]), *args[2:]], "mode is 'eval'")
        short = tmp_path / "short"
        shutil.copytree(main_run[1], short)
        ev = json.loads((short / "eval_result.json").read_text())
        ev["timing"]["budget_timeout_s"] = 600
        (short / "eval_result.json").write_text(json.dumps(ev))
        hashes = json.loads((short / "artifact_hashes.json").read_text())
        hashes["eval_result.json"] = _sha(short / "eval_result.json")
        (short / "artifact_hashes.json").write_text(json.dumps(hashes))
        _refused(capsys, ["--pull", str(short), *args[2:]], "timing.budget_timeout_s 600 must be set")
        ev["timing"]["budget_timeout_s"] = None
        (short / "eval_result.json").write_text(json.dumps(ev))
        hashes["eval_result.json"] = _sha(short / "eval_result.json")
        (short / "artifact_hashes.json").write_text(json.dumps(hashes))
        _refused(capsys, ["--pull", str(short), *args[2:]], "timing.budget_timeout_s None must be set")
        inc = tmp_path / "incomplete"
        shutil.copytree(main_run[1], inc)
        ev = json.loads((inc / "eval_result.json").read_text())
        for a in ev["arms"]:
            if a["arm"] == "head":
                a["complete"] = False
        (inc / "eval_result.json").write_text(json.dumps(ev))
        hashes = json.loads((inc / "artifact_hashes.json").read_text())
        hashes["eval_result.json"] = _sha(inc / "eval_result.json")
        (inc / "artifact_hashes.json").write_text(json.dumps(hashes))
        _refused(capsys, ["--pull", str(inc), *args[2:]], "are incomplete on tuning")
        real = bm.load_trace

        def no_goals(path: Path) -> dict[str, Any]:  # [198] every arm complete, none holds a goal
            t = real(path)
            for arm in t["arms"].values():
                arm["per_goal"] = []
            return t

        mp.setattr(bm, "load_trace", no_goals)
        _refused(capsys, args, "are complete but hold no goals")
    assert b"frozen: false" in (root / PROFILE).read_bytes()


def _rewrite_tuning_episodes(src: Path, dst: Path, mutate: Any, *, update_eval_hash: bool) -> str:
    """Copy the tuning pull ``src`` to ``dst``, rewrite ``tuning_episodes.json`` after ``mutate(rows)`` through the
    canonical form, keep ``artifact_hashes.json`` consistent, and (when asked) record the new file hash in
    ``eval_result.json``. Returns the new file hash."""
    shutil.copytree(src, dst)
    rows = json.loads((dst / "tuning_episodes.json").read_bytes())
    mutate(rows)
    (dst / "tuning_episodes.json").write_bytes(json.dumps(rows, sort_keys=True, separators=(",", ":")).encode())
    new = _sha(dst / "tuning_episodes.json")
    if update_eval_hash:
        ev = json.loads((dst / "eval_result.json").read_text())
        ev["tuning_episodes_sha256"] = new
        (dst / "eval_result.json").write_text(json.dumps(ev))
    hashes = json.loads((dst / "artifact_hashes.json").read_text())
    hashes["tuning_episodes.json"] = new
    hashes["eval_result.json"] = _sha(dst / "eval_result.json")
    (dst / "artifact_hashes.json").write_text(json.dumps(hashes))
    return new


def _one_ulp(rows: list[Any]) -> None:
    for r in rows:
        if r is not None:
            r["heading"] = math.nextafter(r["heading"], math.inf)
            r["yaw0"] = math.nextafter(r["yaw0"], math.inf)


@pytest.mark.slow
def test_freeze_accepts_a_pull_whose_angles_differ_in_the_last_bit(
    main_run: tuple[dict[str, Any], Path], tmp_path: Path
) -> None:
    import world2.common.paths as paths
    from world2.eval.blocked_motion import main

    root = _tiny_root(tmp_path / "root")
    pull = tmp_path / "pull"
    new = _rewrite_tuning_episodes(main_run[1], pull, _one_ulp, update_eval_hash=True)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(paths, "repo_root", lambda: root)
        assert main(["freeze", *_freeze_args(pull), *LAUNCH]) == 0
    assert f"tuning_episodes_sha256: {new}" in (root / PROFILE).read_text()


@pytest.mark.slow
def test_freeze_refuses_a_real_episode_difference_and_a_file_hash_mismatch(
    main_run: tuple[dict[str, Any], Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import world2.common.paths as paths

    def moved(rows: list[Any]) -> None:
        r = next(x for x in rows if x is not None)
        r["yaw0"] += 1e-6

    root = _tiny_root(tmp_path / "root")
    before = (root / PROFILE).read_bytes()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(paths, "repo_root", lambda: root)
        diff = tmp_path / "diff"
        _rewrite_tuning_episodes(main_run[1], diff, moved, update_eval_hash=True)
        _refused(capsys, _freeze_args(diff), "differ from the redraw")
        stale = tmp_path / "stale"
        _rewrite_tuning_episodes(main_run[1], stale, _one_ulp, update_eval_hash=False)
        _refused(capsys, _freeze_args(stale), "is not tuning_episodes_sha256")
    assert (root / PROFILE).read_bytes() == before


@pytest.mark.slow
def test_print_push_args(frozen: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    import world2.common.paths as paths
    from world2.eval.blocked_motion import main

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(paths, "repo_root", lambda: frozen)
        assert main(["print-push-args", "--src-version", "61"]) == 0
    out = capsys.readouterr().out
    assert "--stage blocked_motion" in out and f"--scene {SCENE}" in out and "--pin world2-src=61" in out
    assert "rollouts=-v6,jepa_features=-v3,jepa_train=-v4" in out and "--suffix -eval1" in out
    assert "-o mode=eval" in out and "--timeout " in out
    root = _tiny_root(tmp_path / "root")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(paths, "repo_root", lambda: root)
        assert main(["print-push-args", "--src-version", "61"]) == 2  # unfrozen


@pytest.mark.slow
@pytest.mark.timeout(EVAL_RUN_TIMEOUT_S)
def test_eval_mode_runs_from_the_profile(eval_run: tuple[dict[str, Any], Path], frozen: Path) -> None:
    from world2.eval.blocked_motion import load_blocked_profile

    metrics, d = eval_run
    prof = load_blocked_profile(frozen)
    ev = json.loads((d / "eval_result.json").read_text())
    assert set(ev) == EVAL_MODE_KEYS
    assert ev["mode"] == "eval" and ev["identity_ok"] is True
    assert ev["profile"] == {"path": PROFILE, "sha256": prof.sha256}
    assert ev["config_sha256"] == prof.sha256 != ev["resolved_config_sha256"]
    assert ev["resolved_config_sha256"] == hashlib.sha256(canonical(ev["config"])).hexdigest()
    assert ev["seed"] == 20261116 and ev["n_goals"] == prof.values["n_goals"] == 20
    assert [a["arm"] for a in ev["arms"]] == prof.values["arms"]
    assert ev["tuning_episodes_sha256"] == prof.values["tuning_episodes_sha256"]
    assert ev["evaluation_episodes_sha256"] == _sha(d / "evaluation_episodes.json")
    assert ev["retire_candidate"] == prof.values["retire_candidate"]
    assert ev["fix_b"]["source"] == ev["fix_d"]["source"] == "profile"
    assert ev["fix_d"]["backoff_speed_used"] == prof.values["backoff_speed"]
    for a in ev["arms"]:
        assert a["policy"]["backoff_speed"] == prof.values["backoff_speed"]
    t = ev["timing"]
    assert set(t) == TIMING_KEYS and t["fix_b_s"] is None and t["fix_d_s"] is None
    assert set(json.loads((d / "artifact_hashes.json").read_text())) == EVAL_HASHED
    man = json.loads((d / "manifest.json").read_text())
    assert man["status"] == "done" and man["metrics"]["config_sha256"] == prof.sha256
    assert man["metrics"]["profile_path"] == PROFILE and man["metrics"]["profile_sha256"] == prof.sha256
    assert man["metrics"]["resolved_config_sha256"] == ev["resolved_config_sha256"]
    # M1: the manifest names the values that ran (the profile's), beside the launched ``config`` it keeps
    assert man["config"]["mode"] == "eval"
    assert man["profile"] == {
        "path": PROFILE,
        "sha256": prof.sha256,
        "seed": 20261116,
        "n_goals": prof.values["n_goals"],
        "arms": prof.values["arms"],
        "retire_candidate": prof.values["retire_candidate"],
        "posterior_margin": prof.values["posterior_margin"],
        "backoff_speed": prof.values["backoff_speed"],
        "config": ev["config"],
    }


@pytest.mark.slow
def test_eval_mode_override_raises(upstream: Path, frozen: Path, tmp_path: Path) -> None:
    import world2.common.paths as paths

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(paths, "repo_root", lambda: frozen)
        with pytest.raises(ValueError, match="max_steps"):
            _run(upstream, tmp_path / "ws", [], launch=["mode=eval", "max_steps=7"])
        metrics, d = _run(upstream, tmp_path / "ws_b", [], launch=["mode=eval", "budget_s=0"])  # a launch key
    assert metrics["complete"] is False and all(a["skipped"] == "time_budget" for a in metrics["arms"].values())
    assert json.loads((d / "eval_result.json").read_text())["config"]["budget_s"] == 0  # the launched value is used


@pytest.mark.slow
def test_eval_mode_scene_mismatch_raises(frozen: Path, tmp_path: Path) -> None:
    import world2.common.paths as paths
    from world2.eval.blocked_motion import load_blocked_profile, render_profile

    root = tmp_path / "root"
    shutil.copytree(frozen, root)
    v = load_blocked_profile(frozen).values
    v["scene"] = "mipnerf360_room"
    (root / PROFILE).write_bytes(render_profile(v))
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(paths, "repo_root", lambda: root)
        with pytest.raises(ValueError, match="scene"):
            _run_empty(tmp_path / "ws", ["mode=eval"])  # never reaches the inputs: the workspace is empty


@pytest.mark.slow
def test_eval_mode_changed_tuning_seed_fails_the_hash(upstream: Path, frozen: Path, tmp_path: Path) -> None:
    import world2.common.paths as paths
    from world2.eval.blocked_motion import load_blocked_profile, render_profile

    root = tmp_path / "root"
    shutil.copytree(frozen, root)
    v = load_blocked_profile(frozen).values
    v["tuning"]["seed"] = 1
    (root / PROFILE).write_bytes(render_profile(v))
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(paths, "repo_root", lambda: root)
        with pytest.raises(ValueError, match="tuning_episodes_sha256"):
            _run(upstream, tmp_path / "ws", [], launch=["mode=eval"])
    man = json.loads((tmp_path / "ws" / "artifacts" / "blocked_motion" / SCENE / "manifest.json").read_text())
    assert man["status"] == "failed"
    assert not (tmp_path / "ws" / "artifacts" / "blocked_motion" / SCENE / "trace.npz").exists()


@pytest.mark.slow
def test_eval_mode_identity_mismatch_raises(upstream: Path, frozen: Path, tmp_path: Path) -> None:
    import world2.common.paths as paths
    from world2.eval.blocked_motion import load_blocked_profile, render_profile

    root = tmp_path / "root"
    shutil.copytree(frozen, root)
    v = load_blocked_profile(frozen).values
    v["identity"]["checkpoint_sha256"] = "0" * 64
    (root / PROFILE).write_bytes(render_profile(v))
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(paths, "repo_root", lambda: root)
        with pytest.raises(ValueError, match="checkpoint_sha256"):
            _run(upstream, tmp_path / "ws", [], launch=["mode=eval"])
    assert not (tmp_path / "ws" / "artifacts" / "blocked_motion" / SCENE / "trace.npz").exists()


@pytest.mark.slow
def test_eval_tuning_disjoint_raises(upstream: Path, frozen: Path, tmp_path: Path) -> None:
    """An evaluation draw that repeats a tuning (start, goal) pair raises (positions compared, not goal indices)."""
    import world2.common.paths as paths
    import world2.eval.planning_eval as pe

    orig = pe.sample_episodes

    def same(grid: Any, n_goals: int, seed: int, *a: Any, **k: Any) -> Any:
        k.pop("exclude", None)  # the fake ignores the exclusion: the draw stays the tuning draw
        if seed == 20261116:  # the evaluation draw: the tuning draw, padded to n_goals
            eps = orig(grid, 2, 0, *a, **k)
            return list(eps) + [None] * (n_goals - len(eps))
        return orig(grid, n_goals, seed, *a, **k)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(paths, "repo_root", lambda: frozen)
        mp.setattr(pe, "sample_episodes", same)
        with pytest.raises(ValueError, match="disjoint"):
            _run(upstream, tmp_path / "ws", [], launch=["mode=eval"])
    man = json.loads((tmp_path / "ws" / "artifacts" / "blocked_motion" / SCENE / "manifest.json").read_text())
    assert man["status"] == "failed"


def _colliding_evaluation_draw(pe: Any) -> Any:
    """``pe.sample_episodes`` wrapper whose evaluation draw (seed 20261116) uses the rng of the tuning seed 0, so the
    unfiltered evaluation draw starts with the tuning episodes; ``exclude`` is honoured by the real function."""
    orig = pe.sample_episodes

    def draw(grid: Any, n_goals: int, seed: int, *a: Any, **k: Any) -> Any:
        return orig(grid, n_goals, 0 if seed == 20261116 else seed, *a, **k)

    return draw


@pytest.mark.slow
def test_eval_mode_rejects_a_colliding_draw_inside_the_sampler(upstream: Path, frozen: Path, tmp_path: Path) -> None:
    """The evaluation draw that would repeat the tuning episodes without the exclusion: the stage succeeds, every
    arm is handed the one list that ``evaluation_episodes.json`` holds and no evaluation key is a tuning key.
    The arms run the first 3 episodes of that list only (the profile asks for 20 goals; the rows of those 3 are
    checked entry by entry), because 20 goals × 2 arms do not fit a test."""
    import world2.common.paths as paths
    import world2.eval.planning_eval as pe
    from world2 import stages

    handed: list[Any] = []
    real = stages.plan_protocol

    def spy(*a: Any, episodes: Any = None, **k: Any) -> Any:
        handed.append(episodes)
        return real(*a, episodes=episodes[:3], **k)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(paths, "repo_root", lambda: frozen)
        mp.setattr(pe, "sample_episodes", _colliding_evaluation_draw(pe))
        mp.setattr(stages, "plan_protocol", spy)
        metrics, d = _run(upstream, tmp_path / "ws", [], launch=["mode=eval"])
    from world2.eval.blocked_motion import episodes_json

    eps = json.loads((d / "evaluation_episodes.json").read_text())
    tun = json.loads((d / "tuning_episodes.json").read_text())
    assert len(eps) == 20 and len(handed) == len(metrics["arms"]) >= 2  # every arm is handed a list
    assert all(episodes_json(h) == (d / "evaluation_episodes.json").read_bytes() for h in handed)
    want = [(e["goal"], [float(v) for v in e["start"]], [float(v) for v in e["goal_xy"]]) for e in eps[:3] if e]
    assert len(want) == 3
    for name, a in metrics["arms"].items():
        got = [(r["goal"], list(r["start_full"]), list(r["goal_full"])) for r in a["per_goal"]]
        assert got == want, name

    def keys(rows: list[Any]) -> set[tuple[float, ...]]:
        return {(*map(float, e["start"]), *map(float, e["goal_xy"])) for e in rows if e}

    assert keys(tun) and not keys(eps) & keys(tun)


@pytest.mark.slow
def test_freeze_accepts_a_pull_whose_unfiltered_evaluation_draw_collides(
    main_run: tuple[dict[str, Any], Path], tmp_path: Path
) -> None:
    import world2.common.paths as paths
    import world2.eval.planning_eval as pe
    from world2.eval.blocked_motion import check_disjoint, main
    from world2.sim.occupancy import OccupancyGrid

    g = np.load(main_run[1] / "grid.npz")
    res = float(np.asarray(g["resolution"]).reshape(-1)[0])
    grid = OccupancyGrid(np.asarray(g["origin"], np.float64), res, np.asarray(g["occupied"], bool))
    draw = _colliding_evaluation_draw(pe)
    with pytest.raises(ValueError, match="disjoint"):  # the unfiltered evaluation draw repeats the tuning episodes
        check_disjoint(draw(grid, 2, 0, 0.8, 1.0, 3.0), draw(grid, 20, 20261116, 0.8, 1.0, 3.0))
    root = _tiny_root(tmp_path / "root")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(paths, "repo_root", lambda: root)
        mp.setattr(pe, "sample_episodes", _colliding_evaluation_draw(pe))
        assert main(["freeze", *_freeze_args(main_run[1]), *LAUNCH]) == 0
    assert b"frozen: true" in (root / PROFILE).read_bytes()
