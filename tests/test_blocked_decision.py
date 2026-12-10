"""S2 §6.6 decision (plan D11/D12, Task 9): ``decide`` on literal inputs, one test per D12 row and the missing-input
cases; the ``decide`` CLI on a tiny pull (hashes, recomputation, ``--dest``); ``retire_patch`` /
``print-retire-patch``; and the S2 ledger (push, settle, show; the 4.0 h ceiling)."""

from __future__ import annotations

import copy
import hashlib
import json
import shutil
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from world2.eval import blocked_ledger
from world2.eval import blocked_motion as bm
from world2.eval.reliability import probe_metrics

SHA = "c" * 64
SCENE = "mipnerf360_room"
PROFILE_REL = bm.PROFILE_PATH


def _profile(cand: str = "nohead", sha: str = SHA) -> bm.BlockedProfile:
    return bm.BlockedProfile(PROFILE_REL, sha, {"retire_candidate": cand, "support_minima": dict(bm.SUPPORT_MINIMA)})


def _arm(name: str, success: int, drift: float, complete: bool = True, n: int = 20) -> dict[str, Any]:
    return {
        "arm": name,
        "complete": complete,
        "success": success,
        "n_goals_done": n,
        "success_rate": success / n,
        "mean_drift_m": drift,
        "astar_success": 17,
    }


def _probe(status: str = "measured", rev_status: str = "measured", recall: Any = 0.85) -> dict[str, Any]:
    return {
        "status": status,
        "recall": recall,
        "precision": 0.90,
        "ci95": {"recall": [0.81, 0.90], "precision": [0.85, 0.95]},
        "by_class": {"reverse": {"status": rev_status, "recall": 0.70, "ci95": {"recall": [0.62, 0.80]}}},
    }


def _result(**over: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "n_goals": 20,
        "identity_ok": True,
        "config_sha256": SHA,
        "retire_candidate": "nohead",
        "arms": [_arm("head", 18, 0.10), _arm("nohead", 17, 0.11)],
        "probe": _probe(),
    }
    base.update(over)
    return base


EMPTY_TRACE: dict[str, Any] = {"arms": {}}


# --- the limits (ruling 6) ---


def test_decision_limits_are_the_spec_values() -> None:
    assert bm.DECISION_LIMITS == {
        "probe_recall_min": 0.80,
        "probe_precision_min": 0.80,
        "reverse_recall_min": 0.60,
        "drift_slack_m": 0.02,
        "retire_rate_min": 0.90,
        "retire_drift_max_m": 0.15,
    }
    assert bm.S2_CEILING_WALL_H == 4.0 and bm.LEDGER_GPUS == 2 and bm.LEDGER_STARTUP_H == 0.05
    d = bm.decide(_result(), EMPTY_TRACE, _profile(), 17)
    assert d["schema"] == "world2.blocked-decision/1" and d["adr"] == "ADR-035"
    assert d["limits"]["support_minima"] == bm.SUPPORT_MINIMA
    assert {k: d["limits"][k] for k in bm.DECISION_LIMITS} == bm.DECISION_LIMITS


# --- one literal case per D12 row ---


def test_row1_incomplete_arm_is_open_pending() -> None:
    d = bm.decide(_result(arms=[_arm("head", 18, 0.10, complete=False), _arm("nohead", 17, 0.11)]), {}, _profile(), 17)
    assert (d["exit"], d["closed"]) == ("open", None)
    assert d["missing"] == [] and d["rule"]["complete_all"] is False


def test_row2_keep() -> None:
    d = bm.decide(_result(), EMPTY_TRACE, _profile(), 17)
    assert (d["exit"], d["closed"]) == ("keep", True)
    assert d["probe_ok"] is True and d["missing"] == [] and d["retire_candidate"] == "nohead"
    assert d["config_sha256"] == SHA
    assert d["arms"]["head"] == {
        "complete": True,
        "success": 18,
        "n_goals": 20,
        "success_rate": 0.9,
        "mean_drift_m": 0.10,
        "astar_success": 17,
    }


def test_row3_retire() -> None:
    r = _result(probe=_probe(recall=0.50), arms=[_arm("head", 18, 0.10), _arm("nohead", 19, 0.11)])
    d = bm.decide(r, EMPTY_TRACE, _profile(), 17)
    assert (d["exit"], d["closed"]) == ("retire", True)
    assert d["rule"] == {**d["rule"], "keep": False, "retire_ok": True, "paired_ok": True, "retire": True}


def test_row4_pending_probe_without_retirement_is_open_null() -> None:
    r = _result(probe=_probe(status="pending", recall=None), arms=[_arm("head", 18, 0.10), _arm("nohead", 15, 0.11)])
    d = bm.decide(r, EMPTY_TRACE, _profile(), 17)
    assert (d["exit"], d["closed"]) == ("open", None)
    assert d["probe_ok"] is False and d["missing"] == []  # a null recall is not read under a pending probe


def test_row5_measured_probe_without_keep_or_retire_is_open_false() -> None:
    r = _result(probe=_probe(recall=0.50), arms=[_arm("head", 18, 0.10), _arm("nohead", 15, 0.11)])
    d = bm.decide(r, EMPTY_TRACE, _profile(), 17)
    assert (d["exit"], d["closed"]) == ("open", False)
    assert d["probe_ok"] is True and d["rule"]["retire_ok"] is False


# --- the paired condition and the missing inputs ---


def test_reverse_pending_and_candidate_worse_than_head_is_open_null() -> None:
    # pooled support measured, reverse pending; nohead passes retire_ok but has fewer successes than head
    r = _result(
        probe=_probe(rev_status="pending"),
        arms=[_arm("head", 19, 0.10), _arm("nohead", 18, 0.11)],
    )
    d = bm.decide(r, EMPTY_TRACE, _profile(), 17)
    assert (d["exit"], d["closed"]) == ("open", None)
    assert d["probe_ok"] is False
    assert d["rule"]["retire_ok"] is True and d["rule"]["paired_ok"] is False and d["rule"]["retire"] is False


def test_missing_required_arm_is_open_null() -> None:
    d = bm.decide(_result(arms=[_arm("head", 18, 0.10)]), EMPTY_TRACE, _profile(), 17)
    assert (d["exit"], d["closed"]) == ("open", None) and "arms.nohead" in d["missing"]
    # the posterior candidate is required too
    d = bm.decide(_result(retire_candidate="posterior"), EMPTY_TRACE, _profile("posterior"), 17)
    assert (d["exit"], d["closed"]) == ("open", None) and "arms.posterior" in d["missing"]


def test_missing_probe_block_is_open_null() -> None:
    r = _result()
    del r["probe"]
    d = bm.decide(r, EMPTY_TRACE, _profile(), 17)
    assert (d["exit"], d["closed"]) == ("open", None)
    assert {"probe.status", "probe.by_class.reverse.status"} <= set(d["missing"])


def test_null_metric_in_a_required_arm_is_open_null() -> None:
    r = _result(arms=[_arm("head", 18, 0.10), {**_arm("nohead", 17, 0.11), "mean_drift_m": None}])
    d = bm.decide(r, EMPTY_TRACE, _profile(), 17)
    assert (d["exit"], d["closed"]) == ("open", None) and d["missing"] == ["arms.nohead.mean_drift_m"]
    r = _result(probe=_probe(recall=None))  # probe_ok: the recall is then needed
    d = bm.decide(r, EMPTY_TRACE, _profile(), 17)
    assert (d["exit"], d["closed"]) == ("open", None) and d["missing"] == ["probe.recall"]


def test_astar_none_identity_and_config_hash() -> None:
    d = bm.decide(_result(), EMPTY_TRACE, _profile(), None)
    assert (d["exit"], d["closed"]) == ("open", None) and d["missing"] == ["astar"]
    d = bm.decide(_result(identity_ok=False), EMPTY_TRACE, _profile(), 17)
    assert (d["exit"], d["closed"]) == ("open", None) and "identity_ok:false" in d["rule"]["blockers"]
    d = bm.decide(_result(config_sha256="d" * 64), EMPTY_TRACE, _profile(), 17)
    assert (d["exit"], d["closed"]) == ("open", None) and "config_sha256:differs" in d["rule"]["blockers"]
    d = bm.decide(_result(retire_candidate="posterior"), EMPTY_TRACE, _profile(), 17)
    assert (d["exit"], d["closed"]) == ("open", None) and d["missing"] == ["mismatch:retire_candidate"]


def test_hash_problem_is_open_null() -> None:
    d = bm.decide(_result(), EMPTY_TRACE, _profile(), 17, problems=["hash:eval_result.json"])
    assert (d["exit"], d["closed"]) == ("open", None) and d["missing"] == ["hash:eval_result.json"]


@pytest.mark.parametrize(
    "result",
    [
        {},
        {"arms": "x", "probe": 3, "n_goals": "20", "identity_ok": "yes"},
        {"arms": [None, 1, {"arm": 5}, {"arm": "head", "complete": "true", "success": True}], "probe": {"by_class": 1}},
        _result(n_goals=0),
        _result(arms=[_arm("head", 18, float("nan")), _arm("nohead", 17, 0.11)]),
        _result(probe={**_probe("measured", "measured", 0.9), "extra": object()}),  # not JSON: open, probe dropped
    ],
)
def test_decide_is_total(result: dict[str, Any]) -> None:
    for trace in ({}, {"arms": 1}, {"arms": {"head": {"per_goal": [{"goal": "a"}]}}}):
        for prof in (_profile(), bm.BlockedProfile(PROFILE_REL, SHA, {"retire_candidate": None})):
            d = bm.decide(result, trace, prof, 17)
            assert (d["exit"], d["closed"]) == ("open", None) and d["missing"]
            json.dumps(d, allow_nan=False)


def test_non_json_fallback_nulls_the_rule_block() -> None:
    # [226]: an input value JSON cannot hold drops the probe and opens the exit; the rule block then carries no
    # computed value that contradicts the exit (its null form)
    d = bm.decide(_result(probe={**_probe(), "extra": object()}), EMPTY_TRACE, _profile(), 17)
    assert (d["exit"], d["closed"]) == ("open", None) and d["probe"] is None and d["missing"] == ["probe"]
    assert d["rule"] == {
        "complete_all": False,
        "keep": None,
        "retire_ok": None,
        "paired_ok": None,
        "retire": None,
        "blockers": [],
    }
    json.dumps(d, allow_nan=False)


def _rows(success: list[int], drift: list[float]) -> list[dict[str, Any]]:
    return [{"goal": g, "success": bool(s), "drift_m": x} for g, (s, x) in enumerate(zip(success, drift, strict=True))]


def test_paired_differences_and_flags_never_change_the_exit() -> None:
    trace = {
        "arms": {
            "head": {"complete": True, "per_goal": _rows([1, 0, 1, 1], [0.10, 0.30, 0.10, 0.10])},
            "nohead": {"complete": True, "per_goal": _rows([1, 1, 1, 1], [0.12, 0.10, 0.10, 0.12])},
        }
    }
    p = _probe()
    p["ci95"]["recall"] = [0.75, 0.90]  # lower bound under the 0.80 limit: flagged, the point (0.85) decides
    d = bm.decide(_result(probe=p), trace, _profile(), 17)
    assert (d["exit"], d["closed"]) == ("keep", True)
    assert "probe_recall_min" in d["flags"] and "probe_precision_min" not in d["flags"]
    s, dr = d["paired"]["success_diff"], d["paired"]["drift_diff_m"]
    assert s["value"] == 1 and dr["value"] == pytest.approx((0.44 - 0.60) / 4)
    assert s["n_invalid"] == 0 and len(s["ci95"]) == 2 and s["ci95"][0] <= 1 <= s["ci95"][1]
    assert d["paired"]["n_boot"] == 2000 and d["paired"]["seed"] == 0 and d["paired"]["n_goals"] == 4
    assert d == bm.decide(_result(probe=p), trace, _profile(), 17)  # seeded: the same file twice


def test_paired_drift_flag_has_its_own_name() -> None:
    # [227]: the paired drift interval over the slack is flagged as ``paired_drift_slack_m``; the limit keeps its
    # ``DECISION_LIMITS`` key ``drift_slack_m``
    trace = {
        "arms": {
            "head": {"complete": True, "per_goal": _rows([1, 1, 1, 1], [0.10, 0.10, 0.10, 0.10])},
            "nohead": {"complete": True, "per_goal": _rows([1, 1, 1, 1], [0.20, 0.20, 0.20, 0.20])},
        }
    }
    d = bm.decide(_result(), trace, _profile(), 17)
    assert d["paired"]["drift_diff_m"]["ci95"][0] > bm.DECISION_LIMITS["drift_slack_m"]
    assert "paired_drift_slack_m" in d["flags"] and "drift_slack_m" not in d["flags"]
    assert d["limits"]["drift_slack_m"] == 0.02


# --- the decide CLI on a tiny pull (numbers from arm_summary / probe_metrics, never typed) ---


def _goal_row(g: int, success: bool, drift: float, astar: bool, blocked: bool) -> dict[str, Any]:
    steps = [
        {"probe_p": [0.9 if blocked else 0.1, 0.2, 0.8], "probe_blocked_frac": [1.0 if blocked else 0.0, 0.0, 1.0]},
        {"probe_p": [0.3, 0.7, 0.4], "probe_blocked_frac": [0.0, 1.0, 0.0]},
    ]
    return {
        "goal": g,
        "success": success,
        "drift_m": drift,
        "astar_execution": {"success": astar},
        "n_est_blocked": g % 2,
        "seconds": 1.5,
        "probe_classes": ["forward", "turn", "reverse"],
        "probe_trace": steps,
    }


def _tiny_arms() -> dict[str, dict[str, Any]]:
    astar = [True, True, True, False]
    head = [_goal_row(g, g != 1, 0.05 + 0.01 * g, astar[g], g % 2 == 0) for g in range(4)]
    nohead = [_goal_row(g, True, 0.04 + 0.01 * g, astar[g], g % 2 == 1) for g in range(4)]
    return {"head": {"complete": True, "per_goal": head}, "nohead": {"complete": True, "per_goal": nohead}}


@pytest.fixture(scope="module")
def remote() -> dict[str, Any]:
    """The eval_result.json content of the tiny pull, computed once with the module's own functions."""
    arms = _tiny_arms()
    rows = [r for a in arms.values() for r in a["per_goal"]]
    return {
        "schema": bm.EVAL_RESULT_SCHEMA,
        "mode": "eval",
        "scene": SCENE,
        "n_goals": 4,
        "arms": [{"arm": a, "complete": True, **bm.arm_summary(v["per_goal"])} for a, v in arms.items()],
        "probe": bm.json_safe(probe_metrics(rows)),
        "pairing": "ok",  # the stage's verdict: two complete arms, ``check_pairing`` passed
        "identity_ok": True,
        "retire_candidate": "nohead",
    }


def _frozen_values(cand: str, backoff_speed: float = -0.5) -> dict[str, Any]:
    arms = ["head", "nohead"] + (["posterior"] if cand == "posterior" else [])
    v = bm.blank_profile(SCENE)
    v.update(
        frozen=True,
        config={
            "mode": "eval",
            "arms": arms,
            "seed": bm.SEEDS["evaluation"],
            "n_goals": 20,
            "backoff_speed": backoff_speed,
        },
        arms=arms,
        retire_candidate=cand,
        posterior_margin=0.05 if cand == "posterior" else None,
        backoff_speed=backoff_speed,
        n_goals=20,
        tuning={"seed": 0, "n_goals": 20},
        tuning_episodes_sha256="e" * 64,
        identity=dict.fromkeys(bm.IDENTITY_KEYS, "f" * 64),
        launch={**{k: {"suffix": "-t1", "version": 1} for k in bm.LAUNCH_UPSTREAM}, "kernel_suffix": "-e1"},
        plan={**dict.fromkeys(bm.PLAN_KEYS, 1), "need": None, "n_goals": 20, "capped": False},
    )
    return v


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A tiny repository root with a frozen profile (candidate nohead) and the planner's default config."""
    import world2.common.paths as paths

    real = paths.repo_root()
    root = tmp_path / "repo"
    (root / "configs" / "validation").mkdir(parents=True)
    (root / "configs" / "scene").mkdir()
    shutil.copy(real / "configs" / "jepa_plan_eval.yaml", root / "configs" / "jepa_plan_eval.yaml")
    shutil.copy(real / "configs" / "scene" / f"{SCENE}.yaml", root / "configs" / "scene" / f"{SCENE}.yaml")
    (root / PROFILE_REL).write_bytes(bm.render_profile(_frozen_values("nohead")))
    monkeypatch.setattr(paths, "repo_root", lambda: root)
    return root


def _episodes(goals: list[int | None]) -> bytes:
    """An episode list as the stage writes it (``bm.episodes_json``'s form); ``None``: a goal index without one."""
    rows = [
        None
        if g is None
        else {
            "goal": g,
            "start": [0.0, 0.5 * g],
            "goal_xy": [1.5, 0.5 * g],
            "path": [[0.0, 0.5 * g], [1.5, 0.5 * g]],
            "heading": 0.0,
            "yaw0": 0.1 * g,
        }
        for g in goals
    ]
    return bm.canonical_json(rows)


def _write_pull(pull: Path, ev: dict[str, Any], episodes: bytes | None = None) -> None:
    """A pull as the eval-mode stage writes it: ``trace.npz`` of ``_tiny_arms``, the episode list the arms ran
    (goals 0 … 3 unless ``episodes`` is given; ``ev`` gets its hash unless it names one) and
    ``artifact_hashes.json``."""
    from world2.common.io import sha256_file

    eps = _episodes([0, 1, 2, 3]) if episodes is None else episodes
    ev = {"evaluation_episodes_sha256": hashlib.sha256(eps).hexdigest(), **ev}
    pull.mkdir(parents=True)
    bm.write_trace(pull / "trace.npz", _tiny_arms())
    (pull / "evaluation_episodes.json").write_bytes(eps)
    (pull / "eval_result.json").write_text(json.dumps(ev, sort_keys=True, indent=1) + "\n")
    hashes = {n: sha256_file(pull / n) for n in ("eval_result.json", "evaluation_episodes.json", "trace.npz")}
    (pull / "artifact_hashes.json").write_text(json.dumps(hashes, sort_keys=True, indent=1) + "\n")


def _pull(tmp_path: Path, repo: Path, remote: dict[str, Any], **over: Any) -> Path:
    prof = bm.load_blocked_profile(repo)
    pull = tmp_path / "pull"
    _write_pull(pull, {**remote, "config_sha256": prof.sha256, **over})
    return pull


def _decide(pull: Path, dest: Path, capsys: pytest.CaptureFixture[str]) -> tuple[int, dict[str, Any] | None, str]:
    rc = bm.main(["decide", "--pull", str(pull), "--profile", PROFILE_REL, "--dest", str(dest)])
    out = capsys.readouterr().out
    f = dest / "blocked-decision.json"
    return rc, (json.loads(f.read_text()) if f.exists() else None), out


def test_cli_decide_writes_the_decision(
    tmp_path: Path, repo: Path, remote: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    pull = _pull(tmp_path, repo, remote)
    rc, d, out = _decide(pull, tmp_path / "s2" / "x-v1-decision", capsys)
    assert rc == 0 and d is not None and "exit retire" in out and "closed true" in out
    assert d["missing"] == [] and (d["exit"], d["closed"]) == ("retire", True)
    assert d["probe"] == remote["probe"]
    assert d["paired"]["n_goals"] == 4 and d["paired"]["success_diff"]["value"] == 1  # read from trace.npz
    assert d["config_sha256"] == bm.load_blocked_profile(repo).sha256
    assert d["inputs_sha256"] == {
        n: hashlib.sha256((pull / n).read_bytes()).hexdigest()
        for n in ("artifact_hashes.json", "eval_result.json", "trace.npz")
    }
    text = (tmp_path / "s2" / "x-v1-decision" / "blocked-decision.json").read_text()
    assert str(tmp_path) not in text and str(repo) not in text and "/Users/" not in text
    assert text.encode() == bm.canonical_json(d)


def test_resolve_pull_is_public_and_finds_the_one_result(tmp_path: Path) -> None:
    """[337] (c): the decide path imports the public ``resolve_pull``; the private name is gone."""
    from world2.eval import blocked_decision

    assert blocked_decision.resolve_pull is bm.resolve_pull
    assert not hasattr(bm, "_resolve_pull") and not hasattr(blocked_decision, "_resolve_pull")
    (tmp_path / "eval_result.json").write_text("{}")
    assert bm.resolve_pull(tmp_path) == tmp_path
    pulled = tmp_path / "pulled"
    inner = pulled / "artifacts" / "blocked_motion" / "room"
    inner.mkdir(parents=True)
    (inner / "eval_result.json").write_text("{}")
    assert bm.resolve_pull(pulled) == inner
    (pulled / "other").mkdir()
    (pulled / "other" / "eval_result.json").write_text("{}")
    with pytest.raises(ValueError, match=r"expected one eval_result\.json, found 2"):
        bm.resolve_pull(pulled)


def test_recompute_pools_every_complete_arm_in_arm_priority_order(repo: Path, remote: dict[str, Any]) -> None:
    # [225] (63559d3): the probe is pooled as the stage pools it — every complete arm of the trace, the profile's
    # arms or not, in ``ARM_PRIORITY`` order — whatever order the trace lists them in
    arms = _tiny_arms()
    astar = [True, True, True, False]
    extra = {"complete": True, "per_goal": [_goal_row(g, True, 0.03, astar[g], True) for g in range(4)]}
    pooled = [r for a in ("head", "nohead") for r in arms[a]["per_goal"]] + extra["per_goal"]
    ev = {
        **remote,
        "arms": [*remote["arms"], {"arm": "costonly", "complete": True, **bm.arm_summary(extra["per_goal"])}],
        "probe": bm.json_safe(probe_metrics(pooled)),
    }
    assert ev["probe"] != remote["probe"]  # the profile's arms alone (the code before 63559d3) give another probe
    trace = {"arms": {"costonly": extra, "nohead": arms["nohead"], "head": arms["head"]}}
    problems, probe, astar_n = bm._recompute(ev, trace, bm.load_blocked_profile(repo))
    assert problems == [] and astar_n == 3 and probe == ev["probe"]


def test_cli_decide_hash_mismatch_writes_open_null(
    tmp_path: Path, repo: Path, remote: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    pull = _pull(tmp_path, repo, remote)
    hashes = json.loads((pull / "artifact_hashes.json").read_text())
    hashes["eval_result.json"] = "0" * 64
    (pull / "artifact_hashes.json").write_text(json.dumps(hashes))
    rc, d, _ = _decide(pull, tmp_path / "dec", capsys)
    assert rc == 0 and d is not None
    assert (d["exit"], d["closed"]) == ("open", None) and d["missing"] == ["hash:eval_result.json"]


def test_cli_decide_missing_files(
    tmp_path: Path, repo: Path, remote: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    pull = _pull(tmp_path, repo, remote)
    (pull / "artifact_hashes.json").unlink()
    rc, d, _ = _decide(pull, tmp_path / "dec1", capsys)
    assert rc == 0 and d is not None and (d["exit"], d["closed"]) == ("open", None)
    assert "file:artifact_hashes.json" in d["missing"]
    (pull / "eval_result.json").unlink()
    rc, d, _ = _decide(pull, tmp_path / "dec2", capsys)
    assert rc == 0 and d is not None and (d["exit"], d["closed"]) == ("open", None)
    assert "file:eval_result.json" in d["missing"]


def test_cli_decide_refuses_arms_that_ran_another_episode_list(
    tmp_path: Path, repo: Path, remote: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    """S2 [336] follow-up: trace rows carry no episode keys, so ``decide`` reads the pull's episode list and refuses
    arms whose goals are not the ones it names, and a list that is missing or not the one ``eval_result.json``
    hashed. The list is not one of the decision's inputs; a matching one leaves the decision as it was
    (``test_cli_decide_writes_the_decision``)."""
    inputs = ["artifact_hashes.json", "eval_result.json", "trace.npz"]
    pull = tmp_path / "other-order"
    _write_pull(pull, {**remote, "config_sha256": bm.load_blocked_profile(repo).sha256}, _episodes([0, 1, 3, 2]))
    rc, d, _ = _decide(pull, tmp_path / "dec1", capsys)
    assert rc == 0 and d is not None and (d["exit"], d["closed"]) == ("open", None)
    assert d["missing"] == ["mismatch:episodes.head", "mismatch:episodes.nohead"]
    assert sorted(d["inputs_sha256"]) == inputs
    pull = _pull(tmp_path, repo, remote, evaluation_episodes_sha256="0" * 64)
    rc, d, _ = _decide(pull, tmp_path / "dec2", capsys)
    assert rc == 0 and d is not None and (d["exit"], d["closed"]) == ("open", None)
    assert d["missing"] == ["mismatch:evaluation_episodes_sha256"]
    (pull / "evaluation_episodes.json").unlink()
    rc, d, _ = _decide(pull, tmp_path / "dec3", capsys)
    assert rc == 0 and d is not None and (d["exit"], d["closed"]) == ("open", None)
    assert d["missing"] == ["hash:evaluation_episodes.json", "file:evaluation_episodes.json"]


def test_cli_decide_refuses_complete_arms_the_stage_did_not_pair(
    tmp_path: Path, repo: Path, remote: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    """S2 [336], review I1: goal ids bind the arms to the list, not to each other's starts, goal poses and yaw
    (``trace.npz`` holds none), so with two or more complete arms ``decide`` also requires the stage's own verdict
    ``pairing: ok`` (``check_pairing`` ran and passed). Any other value, or none, is ``mismatch:pairing``; the
    stage always writes the field. ``"ok"`` decides as before (``test_cli_decide_writes_the_decision``)."""
    absent = object()
    for i, value in enumerate(["not_checked", "failed", None, absent]):
        ev = {k: v for k, v in remote.items() if k != "pairing"}
        if value is not absent:
            ev["pairing"] = value
        pull = tmp_path / f"pull{i}"
        _write_pull(pull, {**ev, "config_sha256": bm.load_blocked_profile(repo).sha256})
        rc, d, _ = _decide(pull, tmp_path / f"dec{i}", capsys)
        assert rc == 0 and d is not None and (d["exit"], d["closed"]) == ("open", None), value
        assert d["missing"] == ["mismatch:pairing"], value
        assert sorted(d["inputs_sha256"]) == ["artifact_hashes.json", "eval_result.json", "trace.npz"]


def test_episode_problems_require_the_stage_pairing_only_for_two_complete_arms(tmp_path: Path) -> None:
    from world2.eval.blocked_decision import _episode_problems

    def trace(**arms: tuple[bool, list[Any]]) -> dict[str, Any]:
        return {"arms": {a: {"complete": c, "per_goal": [{"goal": g} for g in gs]} for a, (c, gs) in arms.items()}}

    eps = _episodes([0, 1, 2])
    (tmp_path / "evaluation_episodes.json").write_bytes(eps)
    ev = {"mode": "eval", "evaluation_episodes_sha256": hashlib.sha256(eps).hexdigest()}
    two = trace(head=(True, [0, 1, 2]), nohead=(True, [0, 1, 2]))
    assert _episode_problems(tmp_path, {**ev, "pairing": "ok"}, two) == []
    assert _episode_problems(tmp_path, {**ev, "pairing": "not_checked"}, two) == ["mismatch:pairing"]
    assert _episode_problems(tmp_path, ev, two) == ["mismatch:pairing"]  # the stage always writes it
    # one complete arm (the stage writes "not_checked"): nothing to pair, whatever the field holds
    one = trace(head=(True, [0, 1, 2]), nohead=(False, [0]))
    for single in ({**ev, "pairing": "not_checked"}, {**ev, "pairing": "ok"}, ev):
        assert _episode_problems(tmp_path, single, one) == []
        assert _episode_problems(tmp_path, single, trace(head=(True, [0, 1, 2]))) == []
    # named beside the list's own problems, after them
    (tmp_path / "evaluation_episodes.json").unlink()
    assert _episode_problems(tmp_path, ev, two) == ["file:evaluation_episodes.json", "mismatch:pairing"]
    assert _episode_problems(tmp_path, {**ev, "pairing": "ok"}, two) == ["file:evaluation_episodes.json"]


def test_episode_problems_hold_each_arm_to_the_list_it_ran(tmp_path: Path) -> None:
    from world2.eval.blocked_decision import _episode_problems

    def trace(**arms: tuple[bool, list[Any]]) -> dict[str, Any]:
        return {"arms": {a: {"complete": c, "per_goal": [{"goal": g} for g in gs]} for a, (c, gs) in arms.items()}}

    eps = _episodes([0, None, 2, 3])  # goal 1 drew no episode
    (tmp_path / "evaluation_episodes.json").write_bytes(eps)
    ev = {"mode": "eval", "evaluation_episodes_sha256": hashlib.sha256(eps).hexdigest()}
    ok = trace(head=(True, [0, 2, 3]), nohead=(False, [0, 2]))  # an incomplete arm ran a prefix
    assert _episode_problems(tmp_path, ev, ok) == []
    assert _episode_problems(tmp_path, ev, trace(head=(True, [0, 2]))) == ["mismatch:episodes.head"]
    assert _episode_problems(tmp_path, ev, trace(head=(True, [0, 1, 2, 3]))) == ["mismatch:episodes.head"]
    assert _episode_problems(tmp_path, ev, trace(nohead=(False, [0, 3]))) == ["mismatch:episodes.nohead"]
    assert _episode_problems(tmp_path, ev, trace(head=(True, [0, "2", 3]))) == ["mismatch:episodes.head"]
    assert _episode_problems(tmp_path, ev, {}) == []  # an unreadable trace is named elsewhere; the list alone
    assert _episode_problems(tmp_path, {}, ok) == []  # no eval_result.json: nothing names the list
    tune = {"mode": "tune", "tuning_episodes_sha256": ev["evaluation_episodes_sha256"]}
    assert _episode_problems(tmp_path, tune, ok) == ["file:tuning_episodes.json"]  # tune mode runs the tuning list
    (tmp_path / "tuning_episodes.json").write_bytes(eps)
    assert _episode_problems(tmp_path, tune, ok) == []
    bad_lists = [b"not json", b"{}", bm.canonical_json([{"goal": True}]), bm.canonical_json([{"start": [0.0, 0.0]}])]
    for bad in bad_lists:
        (tmp_path / "evaluation_episodes.json").write_bytes(bad)
        ev_bad = {**ev, "evaluation_episodes_sha256": hashlib.sha256(bad).hexdigest()}
        assert _episode_problems(tmp_path, ev_bad, ok) == ["file:evaluation_episodes.json"], bad


@pytest.mark.slow
def test_cli_decide_recompute_mismatch(
    tmp_path: Path, repo: Path, remote: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    ev = copy.deepcopy(remote)
    ev["arms"][0]["success"] += 1
    ev["probe"]["by_class"]["reverse"]["n_pos"] += 1
    ev["probe"]["recall"] += 2e-9  # beyond the 1e-9 tolerance
    pull = _pull(tmp_path, repo, ev)
    rc, d, _ = _decide(pull, tmp_path / "dec", capsys)
    assert rc == 0 and d is not None and (d["exit"], d["closed"]) == ("open", None)
    assert {"mismatch:arms.head.success", "mismatch:probe.by_class.reverse.n_pos", "mismatch:probe.recall"} <= set(
        d["missing"]
    )
    ev = copy.deepcopy(remote)
    ev["probe"]["recall"] += 5e-10  # inside it
    pull2 = tmp_path / "p2"
    _write_pull(pull2, {**ev, "config_sha256": bm.load_blocked_profile(repo).sha256})
    rc, d, _ = _decide(pull2, tmp_path / "dec2", capsys)
    assert rc == 0 and d is not None and d["missing"] == []


def test_cli_decide_existing_dest_is_refused(
    tmp_path: Path, repo: Path, remote: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    pull = _pull(tmp_path, repo, remote)
    dest = tmp_path / "dec"
    dest.mkdir()
    rc, d, out = _decide(pull, dest, capsys)
    assert rc == 2 and d is None and "refused" in out and list(dest.iterdir()) == []


# --- retire_patch / print-retire-patch (finding 2) ---


def _apply(cfg: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(cfg)
    for key, value in patch.items():
        node = out
        *parents, last = key.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[last] = value
    return out


@pytest.mark.parametrize(("cand", "speed"), [("nohead", -0.5), ("posterior", -0.5), ("nohead", -0.3)])
def test_retire_patch_installs_candidate(
    repo: Path, cand: str, speed: float, capsys: pytest.CaptureFixture[str]
) -> None:
    from world2.stages import load_stage_config

    (repo / PROFILE_REL).write_bytes(bm.render_profile(_frozen_values(cand, speed)))
    prof = bm.load_blocked_profile(repo)
    assert bm.main(["print-retire-patch", "--profile", PROFILE_REL]) == 0
    patch = json.loads(capsys.readouterr().out)
    assert patch == bm.retire_patch(prof)
    default = load_stage_config("jepa_plan_eval", SCENE)
    assert bm.default_policy_arm(_apply(default, patch), prof.values) == cand
    assert ("posterior_margin" in patch) == (cand == "posterior")
    assert ("backoff_speed" in patch) == (speed != float(default.get("backoff_speed", -0.5)))


def test_retire_patch_refuses_an_unfrozen_profile(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (repo / PROFILE_REL).write_bytes(bm.render_profile(bm.blank_profile(SCENE)))
    assert bm.main(["print-retire-patch", "--profile", PROFILE_REL]) == 2
    assert "refused" in capsys.readouterr().out


# --- the S2 ledger (§Budget) ---

T0 = datetime(2026, 11, 17, 12, 0, 0, tzinfo=UTC)


def _clock(minutes: int) -> Any:
    return lambda: T0 + timedelta(minutes=minutes)


def _log(pull: Path, slug: str, lines: list[str]) -> None:
    pull.mkdir(parents=True, exist_ok=True)
    rows = [{"stream_name": "stdout", "time": float(i), "data": s + "\n"} for i, s in enumerate(lines)]
    (pull / f"{slug}.log").write_text(json.dumps(rows))


def test_ledger_settles_from_the_log_line(tmp_path: Path) -> None:
    led = tmp_path / "ledger"
    bm.ledger_push(led, "world2-blocked-r1-v1", 3600, 0.86, version=1, now=_clock(0))
    _log(tmp_path / "pull", "world2-blocked-r1-v1", ["[run] gpu stack: ok", "[run] stage exit code 0 after 3090s"])
    row = bm.ledger_settle(led, "world2-blocked-r1-v1", 1, tmp_path / "pull", now=_clock(60))
    assert row["charged"] == "session" and row["session_s"] == 3090 + 180 and row["exit_code"] == 0
    tab = bm.ledger_table(led)
    assert len(tab) == 1 and tab[0]["charged"] == "session" and tab[0]["gpus"] == 2
    assert tab[0]["wall_h"] == pytest.approx(3270 / 3600) and tab[0]["allocated_h"] == pytest.approx(2 * 3270 / 3600)
    assert tab[0]["remaining_wall_h"] == pytest.approx(4.0 - 3270 / 3600)
    assert str(tmp_path) not in "".join(p.read_text() for p in led.iterdir())


def test_ledger_missing_log_line_charges_the_reserve(tmp_path: Path) -> None:
    led = tmp_path / "ledger"
    bm.ledger_push(led, "k-v1", 1800, 0.31, version=1, now=_clock(0))
    _log(tmp_path / "pull", "k-v1", ["[run] gpu stack: ok", "Traceback (most recent call last):"])
    row = bm.ledger_settle(led, "k-v1", 1, tmp_path / "pull", now=_clock(30))
    assert row["charged"] == "reserve" and row["session_s"] is None
    assert bm.ledger_table(led)[0]["wall_h"] == pytest.approx(1800 / 3600 + 0.05)
    bm.ledger_push(led, "k2-v1", 900, 0.08, now=_clock(40))
    row = bm.ledger_settle(led, "k2-v1", 1, tmp_path / "no-such-pull", now=_clock(50))  # no log at all
    assert row["charged"] == "reserve"
    with pytest.raises(ValueError, match="unsettled"):
        bm.ledger_settle(led, "k2-v1", 1, tmp_path / "pull", now=_clock(55))


def test_ledger_retry_adds_to_the_running_total(tmp_path: Path) -> None:
    led = tmp_path / "ledger"
    bm.ledger_push(led, "k-v1", 1800, 0.31, now=_clock(0))
    _log(tmp_path / "p1", "k-v1", ["[run] stage exit code 1 after 200s"])  # a failed launch still counts
    bm.ledger_settle(led, "k-v1", 1, tmp_path / "p1", now=_clock(10))
    bm.ledger_push(led, "k-v2", 1800, 0.31, now=_clock(20))
    tab = bm.ledger_table(led)
    assert [r["kernel"] for r in tab] == ["k-v1", "k-v2"]
    assert tab[1]["running_total_wall_h"] == pytest.approx(380 / 3600 + 1800 / 3600 + 0.05)
    assert tab[1]["charged"] == "reserve" and tab[1]["session_s"] is None


def test_ledger_over_budget_push_is_refused(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    led = tmp_path / "ledger"
    bm.ledger_push(led, "a-v1", 10800, 2.5, now=_clock(0))  # 3.05 h charged, 0.95 h remain
    before = sorted(p.name for p in led.iterdir())
    cap = 14400 - (10800 + 180) - 180  # floor((4.0 - used - 0.05) * 3600)
    with pytest.raises(ValueError, match="timeout"):
        bm.ledger_push(led, "b-v1", cap + 1, 0.5, now=_clock(1))
    with pytest.raises(ValueError, match="estimate"):
        bm.ledger_push(led, "b-v1", 1800, 0.96, now=_clock(2))
    assert sorted(p.name for p in led.iterdir()) == before
    bm.ledger_push(led, "b-v1", cap, 0.5, now=_clock(3))  # exactly at the cap: allowed; 0.05 h remain
    with pytest.raises(ValueError, match=r"0\.2"):
        bm.ledger_push(led, "c-v1", 60, 0.01, now=_clock(4))
    rc = bm.main(["ledger", "--dir", str(led), "push", "--kernel", "c-v1", "--timeout", "60", "--estimate-h", "0.01"])
    assert rc == 2 and "refused" in capsys.readouterr().out
    assert len(list(led.iterdir())) == 2


def test_ledger_files_are_never_rewritten_and_show_prints_the_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    led = tmp_path / "ledger"
    bm.ledger_push(led, "k-v1", 1200, 0.25, version=1, now=_clock(0))
    with pytest.raises(FileExistsError):
        bm.ledger_push(led, "k-v1", 1200, 0.25, version=1, now=_clock(0))
    monkeypatch.setattr(blocked_ledger, "_utcnow", _clock(5))
    assert bm.main(["ledger", "--dir", str(led), "show"]) == 0
    out = capsys.readouterr().out
    header = "| kernel | version | charged | session s | GPUs | wall h | allocated h | running total wall h |"
    assert header in out and "| k-v1 | 1 | reserve |" in out


def test_ledger_rows_carry_charged_seconds_and_settle_reconciles_the_version(tmp_path: Path) -> None:
    # [229]: a settle with another version than the push names is refused; a push without one gets it at settle.
    # [230]: every row carries its whole charged seconds.
    led = tmp_path / "ledger"
    bm.ledger_push(led, "k-v1", 1800, 0.31, version=2, now=_clock(0))
    _log(tmp_path / "p", "k-v1", ["[run] stage exit code 0 after 1000s"])
    with pytest.raises(ValueError, match=r"version 3.*version 2"):
        bm.ledger_settle(led, "k-v1", 3, tmp_path / "p", now=_clock(10))
    assert len(list(led.iterdir())) == 1
    row = bm.ledger_settle(led, "k-v1", 2, tmp_path / "p", now=_clock(10))
    assert row["version"] == row["push_version"] == 2
    bm.ledger_push(led, "k2-v1", 900, 0.1, now=_clock(20))
    row = bm.ledger_settle(led, "k2-v1", 4, tmp_path / "none", now=_clock(30))
    assert row["version"] == 4 and row["push_version"] is None
    tab = bm.ledger_table(led)
    assert [(r["version"], r["charged_s"]) for r in tab] == [(2, 1180), (4, 1080)]
    assert all(isinstance(r["charged_s"], int) for r in tab)


def test_ledger_push_sums_the_charged_seconds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # [230]: the budget check reads ``charged_s``, not seconds recomputed from the float hours
    used = 14400 - 700  # 700 s remain: under the 0.2 h (720 s) floor
    monkeypatch.setattr(blocked_ledger, "ledger_table", lambda _led: [{"charged_s": used, "wall_h": 0.0}])
    with pytest.raises(ValueError, match=r"0\.2"):
        bm.ledger_push(tmp_path / "ledger", "k-v1", 60, 0.01, now=_clock(0))
    assert not (tmp_path / "ledger").exists()
