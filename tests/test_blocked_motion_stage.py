"""Stage ``blocked_motion`` in tuning mode (S2 §6.3, plan Task 7): SimRoom runs at tiny settings.

One module fixture runs the SimRoom chain (proxy = ground truth, rollouts, jepa_features, jepa_train) once; each
stage run copies that workspace, so the runs do not share an output folder."""

from __future__ import annotations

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
}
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


def _run(upstream: Path, dest: Path, extra: list[str]) -> tuple[dict[str, Any], Path]:
    """``blocked_motion`` on a copy of the upstream workspace; returns the stage's metrics and its folder."""
    from world2 import stages
    from world2.common.budget import TimeBudget
    from world2.common.paths import Workspace

    shutil.copytree(upstream, dest)
    ws = Workspace(dest)
    cfg = stages.load_stage_config("blocked_motion", SCENE, [*TINY, *extra])
    metrics = stages.run("blocked_motion", SCENE, cfg, ws, TimeBudget.unlimited())
    return metrics, ws.stage_dir("blocked_motion", SCENE, create=False)


@pytest.fixture(scope="module")
def main_run(upstream: Path, tmp_path_factory: pytest.TempPathFactory) -> tuple[dict[str, Any], Path]:
    return _run(upstream, tmp_path_factory.mktemp("bm_main") / "ws", [])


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
    assert man["metrics"]["config_sha256"] == ev["config_sha256"]  # the only hash among the manifest's scalars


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
    eps = replay_episodes(d.parents[1] / "proxy" / SCENE, 0, 2, dict(DEFAULTS))
    assert episodes_json(eps) == raw == episodes_json(eps)


@pytest.mark.slow
def test_posterior_rows_carry_posterior_trace(main_run: tuple[dict[str, Any], Path]) -> None:
    metrics, _d = main_run
    post = metrics["arms"]["posterior"]
    if post.get("skipped") == "no_margin":
        pytest.skip("SimRoom's validation rollouts gave no margin; the no_margin path is tested below")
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


def test_mode_eval_raises(tmp_path: Path) -> None:
    with pytest.raises(NotImplementedError, match="Task 8"):
        _run_empty(tmp_path / "a", ["mode=eval"])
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
