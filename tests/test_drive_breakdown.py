"""The drive breakdown (ADR-048, C3 B): where a planning run's robot drove, against the default coverage cut.

An empty SimRoom (x -3 to 3 m) whose splat centres are dense for x < 0, 3 % of that density for 0 <= x < 1.5 and
1 % for x >= 1.5. The default cut (0.1) holds about x < 0.15 free for the robot; the run's cut (0.005) frees the
whole room. So a drive at x < -1 is on default floor, and a drive from x = -0.6 towards x = 1.2 crosses onto
added floor.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from world2.capture.synthetic import SimRoomSpec, simroom_program
from world2.common.io import sha256_file
from world2.eval.drive_breakdown import (
    PROXY_FILES,
    REPLAY_INPUTS,
    Bands,
    BreakdownRefusedError,
    breakdown,
    coverage_mask,
    main,
    replay_episode,
)
from world2.eval.planning_eval import planning_grid
from world2.kaggle.artifacts import manifest_scalars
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
DENSE = np.vstack([MEANS[:40000], MEANS[:40000] + np.array([3.0, 0.0, 0.0])])  # dense over the whole room


def _episode(
    goal_index: int,
    start: tuple[float, float],
    goal: tuple[float, float],
    yaw0: float = 0.0,
    actions: list[list[float]] = FORWARD,
) -> dict[str, Any]:
    """A stored episode as ``planning_success`` writes it, driven by ``actions`` (straight ahead) on the run's
    grid. The replay builds it, so it checks the bands and refusals, not the replay: the executor tests below do."""
    grid = planning_grid(PROGRAM, coverage_mask(PROGRAM, MEANS, RUN))
    rec: dict[str, Any] = {"goal": goal_index, "start_full": list(start), "goal_full": list(goal), "yaw0_full": yaw0}
    got = replay_episode(grid, {**rec, "action_trace": actions}, goal_radius=0.5, max_steps=40, fps=12, tubelet=2)
    return {
        **rec,
        "action_trace": actions[: got["n_actions"]],
        **{k: got[k] for k in ("steps", "success", "n_blocked_moves", "travelled_m", "final_dist", "closest")},
        "pose_final": [round(x, 4) for x in got["pose_final"]],
    }


def _block(*episodes: dict[str, Any]) -> dict[str, Any]:
    n = len(episodes)
    return {"per_goal": list(episodes), "n_goals": n, "success_rate": sum(e["success"] for e in episodes) / n}


ON_DEFAULT = _episode(0, (-2.0, 0.0), (-1.0, 0.0))
ONTO_ADDED = _episode(1, (-0.6, 0.0), (1.2, 0.0))
STILL = _episode(2, (-2.0, 0.0), (1.0, 0.0), actions=[[0.0, 0.0]] * 40)  # 40 actions, never moves


def _record(proxy_dir: Path | None = None, **change: Any) -> dict[str, Any]:
    """A ``replay_inputs`` record: the proxy files' own hashes (or placeholders), ``change`` on top."""
    hashes = {k: sha256_file(proxy_dir / name) if proxy_dir else "0" * 64 for k, name in PROXY_FILES.items()}
    return {"schema": REPLAY_INPUTS, "fps": 12, "tubelet": 2, "proxy": hashes, **change}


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


def test_a_recorded_null_cut_is_the_default_cut() -> None:
    """``coverage_min_frac: null`` in a run's config is the default cut, as in the stages that made the run."""
    run = {**RUN, "coverage_min_frac": None}
    out = breakdown(
        {"planning": _block(_episode(0, (-2.0, 0.0), (-1.0, 0.0)))}, run, PROGRAM, MEANS, default_cfg=DEFAULT
    )
    assert out["split"] == "trivial" and out["coverage_min_frac"] == {"run": 0.1, "default": 0.1}
    assert not Bands(PROGRAM, MEANS, RUN, {"coverage_mask": True, "coverage_min_frac": None}).trivial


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
    with pytest.raises(BreakdownRefusedError, match="replay does not give"):
        breakdown({**metrics, "replay_inputs": _record(tubelet=3)}, RUN, PROGRAM, MEANS, default_cfg=DEFAULT)
    with pytest.raises(BreakdownRefusedError, match="counts 2 completed goals"):
        breakdown({"planning": {**_block(ONTO_ADDED), "n_goals": 2}}, RUN, PROGRAM, MEANS, default_cfg=DEFAULT)
    with pytest.raises(BreakdownRefusedError, match="no 'planning' block"):
        breakdown({"planning_gt": _block(ONTO_ADDED)}, RUN, PROGRAM, MEANS, default_cfg=DEFAULT)


def test_a_stationary_episode_reads_the_recorded_tubelet_or_says_it_was_assumed() -> None:
    """The review's counterexample: 40 actions that never move replay alike at any tubelet."""
    legacy = {"planning": _block(STILL)}
    for tubelet, n_positions in ((2, 81), (3, 121)):
        out = breakdown(legacy, RUN, PROGRAM, MEANS, default_cfg=DEFAULT, tubelet=tubelet)
        assert out["blocks"]["planning"]["episodes"][0]["n_positions"] == n_positions
        assert out["verified"] == {"timing": False, "proxy_content": False}
        assert f"assumes fps 12 and tubelet {tubelet}" in out["caveats"][1]
        assert "cannot tell tubelets apart" in out["caveats"][2]
    recorded = {**legacy, "replay_inputs": _record()}
    with pytest.raises(BreakdownRefusedError, match="tubelet 3 was asked for; the run recorded tubelet 2"):
        breakdown(recorded, RUN, PROGRAM, MEANS, default_cfg=DEFAULT, tubelet=3)
    out = breakdown(recorded, RUN, PROGRAM, MEANS, default_cfg=DEFAULT)
    assert out["blocks"]["planning"]["episodes"][0]["n_positions"] == 81
    assert out["verified"] == {"timing": True, "proxy_content": False}
    assert out["caveats"] == ["no proxy file hashes were given, so the proxy content is not checked against the run"]
    out = breakdown({**legacy, "replay_inputs": _record(tubelet=3)}, RUN, PROGRAM, MEANS, default_cfg=DEFAULT)
    assert out["blocks"]["planning"]["episodes"][0]["n_positions"] == 121


@pytest.mark.parametrize(
    "change",
    [
        {"schema": "world2.replay-inputs/0"},
        {"fps": 0},
        {"tubelet": True},
        {"tubelet": 2.0},
        {"proxy": {"scene_program_sha256": "0" * 64}},
        {"proxy": {"scene_program_sha256": "0" * 64, "splats_sha256": "0" * 63}},
    ],
)
def test_a_malformed_record_is_refused(change: dict[str, Any]) -> None:
    with pytest.raises(BreakdownRefusedError, match=r"not a world2\.replay-inputs/1 record"):
        breakdown({"planning": _block(ON_DEFAULT), "replay_inputs": _record(**change)}, RUN, PROGRAM, MEANS)


def _save_means(proxy: Path, means: np.ndarray) -> None:
    torch.save({"tensors": {"means": torch.from_numpy(means).float()}, "meta": {}}, proxy / "splats.pt")


def _artifacts(
    root: Path,
    metrics: dict[str, Any],
    *,
    proxy_commit: str = "abc",
    recorded: bool = False,
    means: np.ndarray = MEANS,
    status: str | None = "done",
    bound: bool = True,
    copied: dict[str, Any] | None = None,
    proxy_status: str | None = "done",
) -> tuple[Path, Path]:
    """A pulled run and its proxy folder. The run ran on splat centres ``MEANS`` (``recorded``: its metrics carry
    ``replay_inputs`` with those files' hashes); the proxy folder holds ``means``, of the same commit. The run's
    record is as ``stages.run`` writes it: ``seconds`` in metrics.json, the manifest's scalar copy (``copied``
    replaces it) and, when ``bound``, metrics.json's sha256 (a manifest written before review finding 5 has none)."""
    run, proxy = root / "jepa_plan_eval" / "simroom", root / "proxy" / "simroom"
    run.mkdir(parents=True)
    proxy.mkdir(parents=True)
    PROGRAM.save(proxy / "scene_program.json")
    _save_means(proxy, MEANS)
    metrics = {**metrics, "seconds": 12.5}
    if recorded:
        metrics = {**metrics, "replay_inputs": _record(proxy)}
    if means is not MEANS:
        _save_means(proxy, means)
    proxy_manifest = {"stage": "proxy", "scene": "simroom", "commit": "abc", "status": proxy_status}
    (proxy / "manifest.json").write_text(json.dumps(proxy_manifest))
    (run / "metrics.json").write_text(json.dumps(metrics))
    manifest = {
        "stage": "jepa_plan_eval",
        "scene": "simroom",
        "commit": "def",
        "status": status,
        "config": RUN,
        "inputs": [{"stage": "proxy", "scene": "simroom", "commit": proxy_commit}],
        "metrics": manifest_scalars(metrics) if copied is None else copied,
    }
    if bound:
        manifest["metrics_sha256"] = sha256_file(run / "metrics.json")
    (run / "manifest.json").write_text(json.dumps(manifest))
    return run, proxy


def test_the_cli_reads_pulled_folders_and_writes_strict_json(tmp_path: Path, capsys: Any) -> None:
    run, proxy = _artifacts(tmp_path / "a", {"planning": _block(ON_DEFAULT, ONTO_ADDED)})
    out = tmp_path / "breakdown.json"
    assert main(["--run", str(run), "--proxy", str(proxy), "--out", str(out)]) == 0
    report = json.loads(out.read_text())
    assert report["schema"] == "world2.drive-breakdown/2" and report["scene"] == "simroom"
    assert report["run_status"] == "done" and report["complete"] is True
    assert report["inputs"]["proxy_commit"] == "abc" and len(report["inputs"]["splats_sha256"]) == 64
    assert report["blocks"]["planning"]["added_floor"]["n_episodes"] == 1
    # a run that stores no replay_inputs (every stored run): read as before, and it says what it assumed
    assert report["verified"] == {
        "metrics_sha256": True,
        "metrics_scalars": True,
        "timing": False,
        "proxy_content": False,
    }
    assert len(report["caveats"]) == 3 and "matched by commit and scene only" in report["caveats"][0]
    assert report["inputs"]["run_metrics_sha256"] == sha256_file(run / "metrics.json")
    # the run read another proxy: refused, exit 2, nothing written
    run, proxy = _artifacts(tmp_path / "b", {"planning": _block(ON_DEFAULT)}, proxy_commit="other")
    assert main(["--run", str(run), "--proxy", str(proxy), "--out", str(tmp_path / "no.json")]) == 2
    assert "refused" in capsys.readouterr().err and not (tmp_path / "no.json").exists()


def test_a_recorded_run_refuses_other_proxy_content_of_its_commit(tmp_path: Path, capsys: Any) -> None:
    """The review's case: a proxy of the run's commit and scene with other splats (dense over the whole room)."""
    metrics = {"planning": _block(ON_DEFAULT, ONTO_ADDED)}
    out = tmp_path / "breakdown.json"
    run, proxy = _artifacts(tmp_path / "a", metrics, recorded=True)
    assert main(["--run", str(run), "--proxy", str(proxy), "--out", str(out)]) == 0
    report = json.loads(out.read_text())
    assert all(report["verified"].values()) and len(report["verified"]) == 4 and report["caveats"] == []
    assert report["blocks"]["planning"]["episodes"][1]["default_free_step_frac"] < 1.0
    run, proxy = _artifacts(tmp_path / "b", metrics, recorded=True, means=DENSE)
    assert main(["--run", str(run), "--proxy", str(proxy), "--out", str(tmp_path / "no.json")]) == 2
    assert "splats.pt is not what the run loaded" in capsys.readouterr().err
    assert not (tmp_path / "no.json").exists()
    # with no record the other content is read, and the result moves: the caveat is all that marks it
    run, proxy = _artifacts(tmp_path / "c", metrics, means=DENSE)
    assert main(["--run", str(run), "--proxy", str(proxy), "--out", str(out)]) == 0
    report = json.loads(out.read_text())
    assert report["verified"]["timing"] is False and report["verified"]["proxy_content"] is False
    assert report["caveats"][0] == "the run records no proxy hashes, so the proxy is matched by commit and scene only"
    assert report["blocks"]["planning"]["episodes"][1]["default_free_step_frac"] == 1.0


def test_a_recorded_run_refuses_a_conflicting_tubelet(tmp_path: Path, capsys: Any) -> None:
    run, proxy = _artifacts(tmp_path, {"planning": _block(STILL)}, recorded=True)
    assert main(["--run", str(run), "--proxy", str(proxy), "--tubelet", "3", "--out", str(tmp_path / "no.json")]) == 2
    assert "tubelet 3 was asked for; the run recorded tubelet 2" in capsys.readouterr().err
    assert main(["--run", str(run), "--proxy", str(proxy), "--tubelet", "2", "--out", str(tmp_path / "ok.json")]) == 0


@pytest.mark.parametrize("status", ["failed", "running", None])
def test_a_folder_without_a_finished_run_is_refused_and_nothing_is_written(
    tmp_path: Path, capsys: Any, status: str | None
) -> None:
    """A manifest that is not done or partial: a rerun that failed, one killed or still going, or no status. Its
    config is another run's than the metrics.json beside it may be."""
    run, proxy = _artifacts(tmp_path, {"planning": _block(ON_DEFAULT)}, status=status)
    out = tmp_path / "no.json"
    assert main(["--run", str(run), "--proxy", str(proxy), "--out", str(out)]) == 2
    err = capsys.readouterr().err
    assert f"status {status!r}" in err and "nothing was written" in err and not out.exists()


def _refusal(run: Path, proxy: Path, capsys: Any, out: Path) -> str:
    assert main(["--run", str(run), "--proxy", str(proxy), "--out", str(out)]) == 2
    assert not out.exists()
    return str(capsys.readouterr().err)


def test_metrics_that_are_not_the_runs_own_are_refused(tmp_path: Path, capsys: Any) -> None:
    """The defect's shape: one run's manifest beside another run's metrics.json."""
    other = json.dumps({"planning": _block(ONTO_ADDED), "seconds": 3.0})
    out = tmp_path / "no.json"
    run, proxy = _artifacts(tmp_path / "a", {"planning": _block(ON_DEFAULT)})
    (run / "metrics.json").write_text(other)
    assert "it is not the file this run wrote" in _refusal(run, proxy, capsys, out)
    # a manifest from before the hash: its scalar copy does not match
    run, proxy = _artifacts(tmp_path / "b", {"planning": _block(ON_DEFAULT)}, bound=False)
    (run / "metrics.json").write_text(other)
    assert "disagrees with the manifest's copy of ['seconds']" in _refusal(run, proxy, capsys, out)
    # nothing ties them: no hash and no scalar copied
    run, proxy = _artifacts(tmp_path / "c", {"planning": _block(ON_DEFAULT)}, bound=False, copied={})
    assert "neither the sha256 of metrics.json nor any scalar" in _refusal(run, proxy, capsys, out)
    # a finished manifest with no metrics.json
    run, proxy = _artifacts(tmp_path / "d", {"planning": _block(ON_DEFAULT)})
    (run / "metrics.json").unlink()
    assert "there is no metrics.json" in _refusal(run, proxy, capsys, out)
    # a proxy folder whose own run did not finish
    run, proxy = _artifacts(tmp_path / "e", {"planning": _block(ON_DEFAULT)}, proxy_status="failed")
    assert "the proxy's manifest reads status 'failed'" in _refusal(run, proxy, capsys, out)
    # a proxy folder pulled without its splats (the stored living_room proxy-v3)
    run, proxy = _artifacts(tmp_path / "f", {"planning": _block(ON_DEFAULT)})
    (proxy / "splats.pt").unlink()
    assert "has no splats.pt, which the replay reads" in _refusal(run, proxy, capsys, out)


@pytest.mark.parametrize("text", ['{"stage": "jepa_plan_eval", "sta', "[1, 2]", ""])
def test_a_malformed_run_manifest_is_refused_without_a_traceback(tmp_path: Path, capsys: Any, text: str) -> None:
    """A manifest cut short (a copy or a pull broken off) or not a JSON object: exit 2, a reason, nothing written."""
    run, proxy = _artifacts(tmp_path, {"planning": _block(ON_DEFAULT)})
    (run / "manifest.json").write_text(text)
    err = _refusal(run, proxy, capsys, tmp_path / "no.json")
    assert "manifest.json is not" in err and "Traceback" not in err


def test_the_legacy_tie_counts_only_the_scalars_a_manifest_copies(tmp_path: Path, capsys: Any) -> None:
    """``manifest_scalars`` copies only top-level numbers, strings and booleans; a manifest whose ``metrics`` holds
    nothing else (a list, a dict) ties no value of metrics.json, so with no hash it is refused, not read as legacy."""
    metrics = {"planning": _block(ON_DEFAULT), "tags": ["a"]}
    for i, copied in enumerate(({"tags": ["a"]}, {"planning": metrics["planning"]})):
        run, proxy = _artifacts(tmp_path / str(i), metrics, bound=False, copied=copied)
        assert "neither the sha256 of metrics.json nor any scalar" in _refusal(run, proxy, capsys, tmp_path / "no.json")


@pytest.mark.parametrize("recorded", ["abc", "A" * 64, 5, None, ["0" * 64]])
def test_a_malformed_metrics_sha256_is_refused_not_read_as_legacy(
    tmp_path: Path, capsys: Any, recorded: object
) -> None:
    run, proxy = _artifacts(tmp_path, {"planning": _block(ON_DEFAULT)})
    manifest = json.loads((run / "manifest.json").read_text())
    (run / "manifest.json").write_text(json.dumps({**manifest, "metrics_sha256": recorded}))
    assert "metrics_sha256" in (err := _refusal(run, proxy, capsys, tmp_path / "no.json"))
    assert "is not a sha256" in err


def test_out_may_not_name_a_file_the_breakdown_reads(tmp_path: Path, capsys: Any) -> None:
    """``--out`` inside the run folder, the proxy folder or any ``_history`` folder: exit 2, every file as it was."""
    run, proxy = _artifacts(tmp_path, {"planning": _block(ON_DEFAULT)})
    (run / "_history" / "0001").mkdir(parents=True)
    (run / "_history" / "0001" / "metrics.json").write_text("{}")
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    for out in (
        run / "metrics.json",
        run / "manifest.json",
        run / "breakdown.json",
        proxy / "x" / "breakdown.json",
        run / "_history" / "0001" / "metrics.json",
        tmp_path / "elsewhere" / "_history" / "breakdown.json",
        run.parent / "simroom" / ".." / "simroom" / "breakdown.json",
    ):
        args = ["--run", str(run), "--proxy", str(proxy), "--out", str(out)]
        assert main(args) == 2, out
        err = capsys.readouterr().err
        assert "--out" in err and "nothing was written" in err
        assert {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()} == before
    # a run read from its history: the stage folder above it holds the record of a later run
    entry = run / "_history" / "0001"
    for name in ("manifest.json", "metrics.json"):
        (entry / name).write_bytes((run / name).read_bytes())
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    assert main(["--run", str(entry), "--proxy", str(proxy), "--out", str(run / "metrics.json")]) == 2
    assert "--out" in capsys.readouterr().err
    assert {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()} == before
    assert main(["--run", str(run), "--proxy", str(proxy), "--out", str(tmp_path / "breakdown.json")]) == 0


def test_out_spelled_through_the_run_folder_lands_where_it_points(tmp_path: Path, capsys: Any) -> None:
    """``run/../breakdown.json`` is the file ``breakdown.json`` beside the run folder, which the breakdown may write.
    The same spelling back into the run folder, or through a linked name of it into a folder it reads, is refused."""
    run, proxy = _artifacts(tmp_path, {"planning": _block(ON_DEFAULT)})
    (tmp_path / "linked").symlink_to(run, target_is_directory=True)
    before = _tree(tmp_path)
    for out in (run / ".." / run.name / "breakdown.json", tmp_path / "linked" / ".." / run.name / "b.json"):
        _out_refused(run, proxy, out, capsys)
        assert _tree(tmp_path) == before
    out = run / ".." / "breakdown.json"
    assert main(["--run", str(run), "--proxy", str(proxy), "--out", str(out)]) == 0
    assert (run.parent / "breakdown.json").is_file()
    assert {k: v for k, v in _tree(tmp_path).items() if not k.endswith("/breakdown.json")} == before
    # review of the fix wave, P3: a spelling through folders that do not exist made them, inside the run folder
    (run.parent / "breakdown.json").unlink()
    out = run / "_history" / "0777" / ".." / ".." / ".." / "breakdown.json"
    assert main(["--run", str(run), "--proxy", str(proxy), "--out", str(out)]) == 0
    assert (run.parent / "breakdown.json").is_file()
    assert {k: v for k, v in _tree(tmp_path).items() if not k.endswith("/breakdown.json")} == before


def _tree(root: Path) -> dict[str, object]:
    """Every entry under ``root`` as it stands: a link by its target (never followed), a file by its bytes."""
    seen: dict[str, object] = {}
    for top, dirs, files in os.walk(root):
        for name in [*dirs, *files]:
            p = Path(top) / name
            seen[p.relative_to(root).as_posix()] = (
                os.readlink(p) if p.is_symlink() else p.read_bytes() if p.is_file() else "folder"
            )
    return seen


def _out_refused(run: Path, proxy: Path, out: Path, capsys: Any) -> None:
    assert main(["--run", str(run), "--proxy", str(proxy), "--out", str(out)]) == 2, out
    err = capsys.readouterr().err
    assert "--out" in err and "nothing was written" in err, err


def test_out_may_not_reach_an_input_folder_by_another_case(tmp_path: Path, capsys: Any) -> None:
    """Codex round 2, P1: on a case-insensitive volume (APFS and NTFS by default) ``JEPA_PLAN_EVAL/SimRoom`` is the
    run folder and ``_HISTORY`` its history folder. The guard compares folders by what they are, not by spelling."""
    run, proxy = _artifacts(tmp_path, {"planning": _block(ON_DEFAULT)})
    entry = run / "_history" / "0001"
    entry.mkdir(parents=True)
    for name in ("manifest.json", "metrics.json"):
        (entry / name).write_bytes((run / name).read_bytes())
    alias = tmp_path / "JEPA_PLAN_EVAL" / "SimRoom"
    if not alias.is_dir():
        pytest.skip("this volume is case-sensitive: no folder answers to another case")
    before = _tree(tmp_path)
    for out in (alias / "metrics.json", alias / "breakdown.json", tmp_path / "PROXY" / "simroom" / "b.json"):
        _out_refused(run, proxy, out, capsys)
        assert _tree(tmp_path) == before
    # a run read from its history under another case: the stage folder above it is still held
    _out_refused(run / "_HISTORY" / "0001", proxy, run / "metrics.json", capsys)
    assert _tree(tmp_path) == before


def test_out_may_not_lie_in_a_history_folder_of_any_case(tmp_path: Path, capsys: Any) -> None:
    run, proxy = _artifacts(tmp_path / "in", {"planning": _block(ON_DEFAULT)})
    before = _tree(tmp_path)
    for out in (tmp_path / "out" / "_History" / "breakdown.json", tmp_path / "out" / "_HISTORY" / "1" / "b.json"):
        _out_refused(run, proxy, out, capsys)
        assert _tree(tmp_path) == before


def test_out_may_not_be_a_link_or_another_name_of_an_input(tmp_path: Path, capsys: Any) -> None:
    """Codex round 2, P1: an ``--out`` that is a symbolic link (to a file elsewhere, to nothing, to an input or to
    the run folder), one under a linked folder, and one that is a hard link to a file the breakdown reads: exit 2,
    every file and link as it was.

    Review of the second wave, P2 4: the same links spelled through a folder that does not exist
    (``missing/../to_file.json``). As spelled nothing is there, and the disk leads to the link all the same."""
    run, proxy = _artifacts(tmp_path / "in", {"planning": _block(ON_DEFAULT)})
    side = tmp_path / "side"
    side.mkdir()
    (side / "old.json").write_text("{}")
    links = {"file": side / "old.json", "nothing": side / "gone.json", "metrics": run / "metrics.json", "run": run}
    for name, target in links.items():
        (side / f"to_{name}.json").symlink_to(target)
    (side / "linked").symlink_to(run, target_is_directory=True)
    os.link(run / "metrics.json", side / "same_as_metrics.json")
    os.link(proxy / "scene_program.json", side / "same_as_program.json")
    before = _tree(tmp_path)
    outs = [*(side / f"to_{name}.json" for name in links), side / "linked" / "breakdown.json"]
    outs += [side / "same_as_metrics.json", side / "same_as_program.json"]
    for out in [*outs, *(side / "missing" / ".." / out.relative_to(side) for out in outs)]:
        _out_refused(run, proxy, out, capsys)
        assert _tree(tmp_path) == before
    assert main(["--run", str(run), "--proxy", str(proxy), "--out", str(side / "missing" / ".." / "fresh.json")]) == 0
    assert (side / "fresh.json").is_file() and not (side / "missing").exists()


def test_out_that_names_a_folder_is_refused(tmp_path: Path, capsys: Any) -> None:
    """An ``--out`` that is a folder, as spelled or through ``..``, is refused like any other: exit 2, a reason, and
    nothing written (before, the write failed with an uncaught error after the whole replay)."""
    run, proxy = _artifacts(tmp_path / "in", {"planning": _block(ON_DEFAULT)})
    side = tmp_path / "side"
    (side / "sub").mkdir(parents=True)
    before = _tree(tmp_path)
    for out in (side, side / "sub", side / "sub" / "..", side / "missing" / ".." / "sub"):
        _out_refused(run, proxy, out, capsys)
        assert _tree(tmp_path) == before


@pytest.mark.parametrize("name", ["splats.pt", "scene_program.json", "manifest.json"])
def test_a_proxy_file_replaced_while_the_breakdown_reads_it_is_refused(
    tmp_path: Path, capsys: Any, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    """Codex round 2, P2: ``verified.proxy_content`` is about the bytes the replay used. A proxy file replaced after
    it is hashed (here as the splats load: other splats, the program's bytes, the manifest's commit) is refused and
    nothing is written."""
    run, proxy = _artifacts(tmp_path, {"planning": _block(ON_DEFAULT, ONTO_ADDED)}, recorded=True)
    manifest = json.loads((proxy / "manifest.json").read_text())
    replace = {
        "splats.pt": lambda: _save_means(proxy, DENSE),
        "scene_program.json": lambda: (proxy / name).write_bytes((proxy / name).read_bytes() + b" "),
        "manifest.json": lambda: (proxy / name).write_text(json.dumps({**manifest, "commit": "other"})),
    }[name]
    real = torch.load

    def load(*args: Any, **kw: Any) -> Any:
        monkeypatch.setattr(torch, "load", real)
        replace()
        return real(*args, **kw)

    monkeypatch.setattr(torch, "load", load)
    err = _refusal(run, proxy, capsys, tmp_path / "no.json")
    assert f"{name} changed while the breakdown read it" in err


NO_CONFIG = object()


@pytest.mark.parametrize("config", [NO_CONFIG, None, [], "coverage", 5], ids=["absent", "null", "list", "str", "int"])
def test_a_run_manifest_without_a_config_object_is_refused(tmp_path: Path, capsys: Any, config: object) -> None:
    """Codex round 2: a run manifest whose ``config`` is missing or not an object gives no settings for the replay;
    reading it as the defaults (coverage 0.1 among them) would replay another run than the one recorded."""
    run, proxy = _artifacts(tmp_path, {"planning": _block(ON_DEFAULT)})
    manifest = json.loads((run / "manifest.json").read_text())
    if config is NO_CONFIG:
        del manifest["config"]
    else:
        manifest["config"] = config
    (run / "manifest.json").write_text(json.dumps(manifest))
    err = _refusal(run, proxy, capsys, tmp_path / "no.json")
    assert "config" in err and "the replay would use the defaults" in err


@pytest.mark.parametrize(("status", "complete"), [("done", False), ("partial", True), ("partial", None)])
def test_a_status_that_contradicts_complete_is_refused(
    tmp_path: Path, capsys: Any, status: str, complete: bool | None
) -> None:
    """``run`` writes ``partial`` exactly when metrics.json reads ``complete: false``. A record that reads otherwise
    is not one run's whole record, and the report's ``complete`` would take one side of it: refused, both named."""
    metrics = {"planning": _block(ON_DEFAULT), **({} if complete is None else {"complete": complete})}
    run, proxy = _artifacts(tmp_path, metrics, status=status)
    err = _refusal(run, proxy, capsys, tmp_path / "no.json")
    shown = "absent" if complete is None else repr(complete)
    assert f"status {status!r}" in err and f"complete {shown}" in err and "contradict" in err


def test_a_legacy_or_partial_run_is_read_and_says_how_far_it_is_checked(tmp_path: Path) -> None:
    out = tmp_path / "breakdown.json"
    # written before the hash (the stored runs): tied by the scalars the manifest copied, which match
    run, proxy = _artifacts(tmp_path / "a", {"planning": _block(ON_DEFAULT)}, bound=False)
    assert main(["--run", str(run), "--proxy", str(proxy), "--out", str(out)]) == 0
    report = json.loads(out.read_text())
    assert report["verified"]["metrics_sha256"] is False and report["verified"]["metrics_scalars"] is True
    assert report["caveats"][0].startswith("the manifest records no sha256 of metrics.json")
    assert "only by the 1 scalars it copied" in report["caveats"][0] and report["complete"] is True
    # a partial run: read as itself, and marked incomplete
    block = {**_block(ON_DEFAULT), "n_budget_unexecuted_goals": 3}
    run, proxy = _artifacts(tmp_path / "b", {"planning": block, "complete": False}, status="partial")
    assert main(["--run", str(run), "--proxy", str(proxy), "--out", str(out)]) == 0
    report = json.loads(out.read_text())
    assert report["run_status"] == "partial" and report["complete"] is False
    assert report["caveats"][0].startswith("the run is incomplete (status 'partial')")
    assert report["blocks"]["planning"]["n_budget_unexecuted_goals"] == 3


def _plan(goals: list[tuple[np.ndarray, np.ndarray]], cem: Any, **kw: Any) -> dict[str, Any]:
    """The executor itself, ``planning_success``, on SimRoom with the run's coverage mask, its own fps and a
    TinyEncoder of tubelet 2."""
    from world2.capture.synthetic import make_simroom
    from world2.eval.planning_eval import planning_success
    from world2.jepa.encoder import TinyEncoder
    from world2.jepa.predictor import ActionConditionedPredictor, PredictorConfig
    from world2.render.backend import CpuSplatRenderer
    from world2.render.compositor import SceneAssets

    room = make_simroom(SimRoomSpec(objects=[], spacing=0.5, image_w=16, image_h=12, n_ring=4, n_corner=0))
    assert room.program.model_dump() == PROGRAM.model_dump()
    torch.manual_seed(0)
    return planning_success(
        room.program,
        SceneAssets.from_program(room.program, room.gaussians, spacing=0.5),
        CpuSplatRenderer(),
        TinyEncoder(latent_dim=8, size=16, tubelet=2, grid=(2, 2)),
        ActionConditionedPredictor(PredictorConfig(latent_dim=8, n_tokens=4, d_model=16, n_layers=1, n_heads=2)),
        None,
        goals=goals,
        **{"max_steps": 12, "context": 1, "clip_len": 2, "image": (16, 12), **kw},
        blocked=coverage_mask(PROGRAM, MEANS, RUN),
        cem=cem,
    )


def test_the_replay_gives_what_planning_success_stored() -> None:
    """The executor's stored traces: the breakdown's replay gives the stored steps, success, blocked moves,
    distances and final pose (else it refuses). One call plans freely from default floor onto added floor; one is
    held to a tight left circle by the wall, so some sub-steps are blocked."""
    from world2.jepa.planner import CemConfig

    free = _plan(
        [(np.array([-0.6, 0.5]), np.array([1.2, 0.5]))], CemConfig(horizon=1, n_samples=4, n_elite=2, n_iter=1)
    )
    circle = _plan(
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


SUB_STEP_M = 0.8 / 12  # one sub-step at full speed: DiffDriveController's max_v over the executor's fps


@pytest.mark.parametrize(
    ("d0", "max_steps", "steps", "n_actions"),
    [
        # 13 sub-steps leave 0.533 m, 14 leave 0.467 m: the goal is reached as action 7 ends, and the check at
        # step 8 stops the episode
        (1.40, 12, 8, 7),
        # 14 sub-steps leave 0.517 m, 15 leave 0.450 m: reached on the first sub-step of action 8, whose second
        # sub-step still runs; the check at step 9 stops it
        (1.45, 12, 9, 8),
        # the same goal with 8 steps allowed: reached on the final allowed action, and no check step follows
        (1.45, 8, 8, 8),
    ],
    ids=["end_of_tubelet", "mid_tubelet", "final_allowed_action"],
)
def test_a_successful_stop_replays_as_the_executor_counted_it(
    d0: float, max_steps: int, steps: int, n_actions: int
) -> None:
    """Full speed straight at a goal ``d0`` ahead (goal radius 0.5 m, tubelet 2): the executor's ``steps`` and the
    distances against numbers worked out by hand, then the breakdown's replay of that record."""
    from world2.jepa.planner import CemConfig

    forward = CemConfig(horizon=1, n_samples=2, n_elite=2, n_iter=1, action_low=[1, 0], action_high=[1, 0])
    start = np.array([-2.4, 0.0])
    stored = _plan([(start, start + [d0, 0.0])], forward, max_steps=max_steps, yaw_noise=0.0)["per_goal"]
    (rec,) = stored
    assert rec["success"] and rec["steps"] == steps and len(rec["action_trace"]) == n_actions
    assert rec["travelled_m"] == pytest.approx(2 * n_actions * SUB_STEP_M, abs=1e-9)
    assert rec["final_dist"] == pytest.approx(d0 - 2 * n_actions * SUB_STEP_M, abs=1e-9)
    block = breakdown(
        {"planning": {"per_goal": stored, "n_goals": 1}},
        {**RUN, "max_steps": max_steps},
        PROGRAM,
        MEANS,
        default_cfg=DEFAULT,
    )["blocks"]["planning"]
    assert block["default_floor"] == {"n_episodes": 1, "n_success": 1, "success_rate": 1.0}
    assert block["episodes"][0]["n_positions"] == 1 + 2 * n_actions


# ---- the stage lifecycle (review finding 5): a finished run, then a rerun of another config ----------------------

PLAN = ["n_goals=2", "max_steps=4", "image=[64,48]", "cem.horizon=3", "cem.n_samples=16", "cem.n_elite=4"]
PLAN += ["cem.n_iter=1", "clip_len=8"]


@pytest.fixture(scope="module")
def planned(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """SimRoom's proxy and upstream stages at tiny settings (as ``test_planning_validity``), then a finished
    ``jepa_plan_eval`` at coverage cut 0.1."""
    import s2_golden as golden

    from world2 import stages
    from world2.common.budget import TimeBudget
    from world2.common.paths import Workspace

    root = tmp_path_factory.mktemp("breakdown_lifecycle")
    ws = Workspace(root)
    golden._write_proxy(ws, "simroom")
    overrides = {
        "rollouts": ["n_rollouts=4", "duration_s=1.5", "image_w=64", "image_h=48"],
        "jepa_features": [],
        "jepa_train": ["train.steps=20", "train.checkpoint_every=20", "train.log_every=10"],
        "jepa_plan_eval": [*PLAN, "coverage_min_frac=0.1"],
    }
    for st, ov in overrides.items():
        stages.run(st, "simroom", stages.load_stage_config(st, "simroom", ov), ws, TimeBudget.unlimited())
    return root


class _Killed(BaseException):
    """What the stage cannot catch: Ctrl-C, or the session's end."""


def _rerun(root: Path, monkeypatch: pytest.MonkeyPatch, plan_protocol: Any) -> tuple[Path, Path, dict[str, bytes]]:
    """``jepa_plan_eval`` again at cut 0.005 on a copy of ``planned``, with ``plan_protocol`` in place of the
    stage's; (run dir, proxy dir, the first run's record files as they were)."""
    from world2 import stages
    from world2.common.budget import TimeBudget
    from world2.common.paths import Workspace

    ws = Workspace(root)
    run, proxy = ws.stage_dir("jepa_plan_eval", "simroom", create=False), ws.stage_dir("proxy", "simroom", create=False)
    before = {name: (run / name).read_bytes() for name in ("manifest.json", "metrics.json")}
    monkeypatch.setattr(stages, "plan_protocol", plan_protocol)
    cfg = stages.load_stage_config("jepa_plan_eval", "simroom", [*PLAN, "coverage_min_frac=0.005"])
    stages.run("jepa_plan_eval", "simroom", cfg, ws, TimeBudget.unlimited())
    return run, proxy, before


@pytest.mark.slow
@pytest.mark.parametrize(
    ("crash", "status"), [(RuntimeError("planner crashed"), "failed"), (_Killed(), "running")], ids=["fails", "killed"]
)
def test_a_rerun_that_dies_is_refused_and_keeps_the_run_before_it(
    planned: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: Any,
    crash: BaseException,
    status: str,
) -> None:
    import shutil

    from world2.kaggle.artifacts import read_manifest

    def die(*args: Any, **kwargs: Any) -> Any:
        raise crash

    root = Path(shutil.copytree(planned, tmp_path / "ws"))
    with pytest.raises(type(crash)):
        _rerun(root, monkeypatch, die)
    run = root / "artifacts" / "jepa_plan_eval" / "simroom"
    proxy = root / "artifacts" / "proxy" / "simroom"
    manifest = read_manifest(run)
    assert manifest is not None and manifest["status"] == status
    assert manifest["config"]["coverage_min_frac"] == 0.005
    out = tmp_path / "breakdown.json"
    # the folder's manifest is the dead rerun's: no breakdown, nothing written
    assert main(["--run", str(run), "--proxy", str(proxy), "--out", str(out)]) == 2
    assert f"status '{status}'" in capsys.readouterr().err and not out.exists()
    # the finished run is kept whole, apart, and still reads as itself
    (kept,) = sorted((run / "_history").iterdir())
    assert {p.name: p.read_bytes() for p in kept.iterdir()} == {
        "manifest.json": (planned / "artifacts" / "jepa_plan_eval" / "simroom" / "manifest.json").read_bytes(),
        "metrics.json": (planned / "artifacts" / "jepa_plan_eval" / "simroom" / "metrics.json").read_bytes(),
    }
    assert main(["--run", str(kept), "--proxy", str(proxy), "--out", str(out)]) == 0
    report = json.loads(out.read_text())
    assert report["schema"] == "world2.drive-breakdown/2"
    assert report["coverage_min_frac"]["run"] == 0.1 and report["run_status"] == "done" and report["complete"]
    assert report["verified"]["metrics_sha256"] is True and report["verified"]["metrics_scalars"] is True


@pytest.mark.slow
def test_a_partial_rerun_reads_as_itself_and_says_it_is_incomplete(
    planned: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import shutil

    from world2 import stages

    orig = stages.plan_protocol
    root = Path(shutil.copytree(planned, tmp_path / "ws"))
    run, proxy, before = _rerun(root, monkeypatch, lambda *a, **k: orig(*a, **{**k, "should_stop": lambda: True}))
    out = tmp_path / "breakdown.json"
    assert main(["--run", str(run), "--proxy", str(proxy), "--out", str(out)]) == 0
    report = json.loads(out.read_text())
    assert report["coverage_min_frac"]["run"] == 0.005
    assert report["run_status"] == "partial" and report["complete"] is False
    assert any("incomplete" in c for c in report["caveats"])
    assert report["verified"]["metrics_sha256"] is True
    (kept,) = sorted((run / "_history").iterdir())
    assert {p.name: p.read_bytes() for p in kept.iterdir()} == before
