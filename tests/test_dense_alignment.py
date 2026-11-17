"""The committed dense depth profile, its runner and stage, and the profile rule (spec S1 §5.2, §6.2; ADR-024)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from world2.common.paths import Workspace
from world2.eval import acceptance_report as ar
from world2.eval import dense_alignment as da
from world2.eval.gates import load_exceptions, load_register, profile_problem, sha256_file

ROOT = Path(__file__).resolve().parents[1]
CLEAN = {"commit": "abc123", "when": "2026-11-16T00:00:00+00:00", "dirty": False}
PROFILE = "configs/validation/synthetic-dense.yaml"
SOURCE = "kaggle/synthetic_dense_alignment/simroom/artifacts/synthetic_dense_alignment/simroom/metrics.json"

# A tiny profile of the same shape: small image, coarse spacing, one view per pose group.
TINY: dict[str, Any] = {
    "schema": "world2.dense_profile/1",
    "name": "tiny",
    "scene": "simroom",
    "simroom": {"width": 6.0, "depth": 5.0, "height": 2.8, "image_w": 32, "image_h": 24, "fov_x_deg": 70.0,
                "n_ring": 12, "n_corner": 4, "objects": None, "layout": "room"},
    "remove_robots": True,
    "spacing": 0.3,
    "textured": False,
    "renderer_eps2d": 0.05,
    "views": [
        {"pose": "original", "camera_stride": 16, "moved_objects": []},
        {"pose": "moved", "camera_stride": 16,
         "moved_objects": [{"id": 2, "pos": [1.5, 0.7, 0.45], "quat": [1.0, 0.0, 0.0, 0.0]}]},
    ],
    "n_views": 2,
    "depth_gate_m": 0.02,
}  # fmt: skip


def _tiny_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    (repo / "configs" / "validation").mkdir(parents=True)
    (repo / PROFILE).write_text(yaml.safe_dump(TINY, sort_keys=False))
    return repo


# --- the committed profile ----------------------------------------------------------------------------


def test_committed_profile_parses_and_has_the_twenty_recorded_views() -> None:
    profile = da.load_profile(ROOT)
    assert profile.path == PROFILE
    assert profile.sha256 == sha256_file(ROOT / PROFILE)
    values = profile.values
    assert values["spacing"] == 0.03 and values["renderer_eps2d"] == 0.05 and values["textured"] is False
    assert values["remove_robots"] is True and values["depth_gate_m"] == 0.02
    assert (values["simroom"]["image_w"], values["simroom"]["image_h"]) == (256, 192)
    views = da.profile_views(values)
    assert len(views) == values["n_views"] == 20
    names = [(pose, cam.name) for pose, cam, _ in views]
    assert names[:16] == [("original", f"ring_{i:02d}") for i in range(12)] + [
        ("original", f"corner_{i:02d}") for i in range(4)
    ]
    assert names[16:] == [("moved", "ring_00"), ("moved", "ring_04"), ("moved", "ring_08"), ("moved", "corner_00")]
    assert all(moved == {} for pose, _, moved in views if pose == "original")
    for _, cam, moved in views[16:]:
        assert set(moved) == {2}
        assert moved[2][0].tolist() == [1.5, 0.7, 0.45] and moved[2][1].tolist() == [1.0, 0.0, 0.0, 0.0]
        assert (cam.w, cam.h) == (256, 192)


def test_a_profile_with_an_unknown_or_missing_key_is_refused(tmp_path: Path) -> None:
    repo = _tiny_repo(tmp_path)
    (repo / PROFILE).write_text(yaml.safe_dump({**TINY, "extra": 1}))
    with pytest.raises(ValueError, match="extra"):
        da.load_profile(repo)
    (repo / PROFILE).write_text(yaml.safe_dump({k: v for k, v in TINY.items() if k != "spacing"}))
    with pytest.raises(ValueError, match="spacing"):
        da.load_profile(repo)
    (repo / PROFILE).write_text(yaml.safe_dump({**TINY, "n_views": 3}))
    with pytest.raises(ValueError, match="n_views"):
        da.load_profile(repo)


# --- the runner -----------------------------------------------------------------------------------------


def test_runner_on_a_tiny_profile_writes_every_field(tmp_path: Path) -> None:
    repo = _tiny_repo(tmp_path)
    out = tmp_path / "out"
    metrics = da.run_dense_alignment(out, repo, renderer_kind="cpu")
    written = json.loads((out / "metrics.json").read_text())
    assert written == json.loads(json.dumps(metrics))
    assert written["profile"] == {"path": PROFILE, "sha256": sha256_file(repo / PROFILE), "values": TINY}
    assert written["overrides"] == []
    assert isinstance(written["commit"], str) and written["commit"]
    assert written["renderer"] == {"class": "CpuSplatRenderer", "kind": "cpu"}
    assert written["device"] == "cpu"
    assert set(written["versions"]) == {"torch", "numpy", "gsplat"}
    assert written["n_views"] == 2
    assert written["default"]["eps2d"] == 0.3  # the renderer's own default
    assert written["dense"]["eps2d"] == 0.05
    for block in ("default", "dense"):
        result = written[block]
        assert set(result) == {"eps2d", "pass_views", "worst_view_median_m", "min_object_iou", "per_view"}
        assert len(result["per_view"]) == 2
        assert [(v["pose"], v["camera"]) for v in result["per_view"]] == [("original", "ring_00"), ("moved", "ring_00")]
        for view in result["per_view"]:
            assert {"median_depth_error_m", "depth_coverage", "object_iou", "seg_pixel_agreement", "pass"} <= set(view)
        medians = [v["median_depth_error_m"] for v in result["per_view"]]
        if all(m is not None for m in medians):
            assert result["worst_view_median_m"] == max(medians)
        else:
            assert result["worst_view_median_m"] is None
        assert result["pass_views"] == sum(v["pass"] for v in result["per_view"])
        ious = [iou for v in result["per_view"] for iou in v["object_iou"].values()]
        assert result["min_object_iou"] == (min(ious) if ious else None)


@pytest.mark.parametrize("override", ["renderer_eps2d=0.3", "spacing=0.1", "simroom.image_w=64", "views=[]"])
def test_an_override_naming_a_profile_key_fails_the_stage_before_it_renders(tmp_path: Path, override: str) -> None:
    from world2 import stages

    key = override.split("=")[0].split(".")[-1]
    cfg = stages.load_stage_config("synthetic_dense_alignment", "simroom", [override])
    ws = Workspace(tmp_path / "ws")
    with pytest.raises(ValueError, match=key):
        stages.run("synthetic_dense_alignment", "simroom", cfg, ws, _budget())
    assert not (ws.stage_dir("synthetic_dense_alignment", "simroom") / "metrics.json").exists()


def test_check_overrides_names_the_profile_key() -> None:
    da.check_overrides({"renderer": "cpu"}, {"spacing", "renderer_eps2d"})
    with pytest.raises(ValueError, match="renderer_eps2d"):
        da.check_overrides({"renderer_eps2d": 0.3}, {"spacing", "renderer_eps2d"})
    with pytest.raises(ValueError, match="image_w"):
        da.check_overrides({"simroom": {"image_w": 64}}, {"simroom", "image_w"})


def _budget() -> Any:
    from world2.common.budget import TimeBudget

    return TimeBudget.from_timeout(None, 0)


# --- the profile rule (spec §5.2) -------------------------------------------------------------------------


def test_profile_problem_accepts_only_the_committed_hash_and_no_override() -> None:
    good = {"profile": {"path": PROFILE, "sha256": "a" * 64}, "overrides": [], "device": "cuda"}
    assert profile_problem(good, "a" * 64) is None
    assert "sha256" in str(profile_problem({**good, "profile": {"sha256": "b" * 64}}, "a" * 64))
    assert "override" in str(profile_problem({**good, "overrides": ["spacing=0.1"]}, "a" * 64))
    assert "override" in str(profile_problem({"profile": good["profile"]}, "a" * 64))
    assert profile_problem([], "a" * 64) is not None


def _depth_gate(tmp_path: Path, metrics: dict[str, Any]) -> dict[str, Any]:
    """M3.depth_alignment from the committed register, exceptions and simroom map over fixture evidence."""
    evidence = tmp_path / "out"
    (evidence / SOURCE).parent.mkdir(parents=True)
    (evidence / SOURCE).write_text(json.dumps(metrics))
    register = load_register(ROOT / "configs" / "gates.yaml")
    gates = [g for g in register if g.id == "M3.depth_alignment"]
    exceptions = load_exceptions(ROOT / "configs" / "gate_exceptions.yaml", register)
    emap = ar.load_evidence_map(ROOT / "configs" / "evidence" / "simroom.yaml", {g.id for g in register})
    context = ar.Context(evidence_root=evidence, repo_root=ROOT, attestations=[], attestations_path="a.yaml")
    report = ar.build_report(gates, exceptions, emap, context, generated=CLEAN)
    (gate,) = report["gates"]
    return dict(gate)


def _run_metrics(sha: str, overrides: list[str], **changes: Any) -> dict[str, Any]:
    # Fixture numbers for the rule only; they are not the evidence of any run. The committed profile names 20 views.
    views = changes.pop("views", 20)
    return {
        "profile": {"path": PROFILE, "sha256": sha, "values": {}},
        "overrides": overrides,
        "device": "cuda",
        "n_views": 20,
        "default": {"worst_view_median_m": 0.03, "per_view": [{"pass": False}] * 20},
        "dense": {"worst_view_median_m": 0.01, "per_view": [{"pass": True}] * views},
        **changes,
    }


def test_profile_problem_requires_the_gpu_and_every_view_of_the_profile() -> None:
    """A16 (`renderer: auto` may fall back to the CPU) and A8 (ADR-024 compares all 20 views)."""
    good = _run_metrics("a" * 64, [])
    assert profile_problem(good, "a" * 64, n_views=20) is None
    assert "device" in str(profile_problem({**good, "device": "cpu"}, "a" * 64, n_views=20))
    assert "device" in str(profile_problem(_without_key(good, "device"), "a" * 64))
    assert "n_views" in str(profile_problem({**good, "n_views": 19}, "a" * 64, n_views=20))
    assert "n_views" in str(profile_problem(_without_key(good, "n_views"), "a" * 64, n_views=20))
    short = _run_metrics("a" * 64, [], views=19)
    assert "dense.per_view" in str(profile_problem(short, "a" * 64, n_views=20))
    no_list = {**good, "dense": {"worst_view_median_m": 0.01}}
    assert "dense.per_view" in str(profile_problem(no_list, "a" * 64, n_views=20))


def _without_key(data: dict[str, Any], key: str) -> dict[str, Any]:
    return {k: v for k, v in data.items() if k != key}


@pytest.mark.parametrize(
    ("changes", "word"),
    [({"device": "cpu"}, "device"), ({"n_views": 19}, "n_views"), ({"views": 19}, "per_view")],
)
def test_a_cpu_run_or_a_run_short_of_views_is_not_an_exception(
    tmp_path: Path, changes: dict[str, Any], word: str
) -> None:
    gate = _depth_gate(tmp_path, _run_metrics(sha256_file(ROOT / PROFILE), [], **changes))
    assert gate["status"] == "pending"
    assert gate["exception"]["value"] is None and word in gate["exception"]["reason"]


def test_matching_profile_hash_and_no_override_is_an_exception(tmp_path: Path) -> None:
    gate = _depth_gate(tmp_path, _run_metrics(sha256_file(ROOT / PROFILE), []))
    assert gate["status"] == "exception"
    assert gate["default"]["value"] == 0.03 and gate["default"]["passes"] is False
    assert gate["exception"]["adr"] == "ADR-024" and gate["exception"]["value"] == 0.01
    assert gate["exception"]["profile"] == PROFILE
    assert gate["exception"]["profile_sha256"] == sha256_file(ROOT / PROFILE)


def test_a_changed_profile_hash_is_not_an_exception(tmp_path: Path) -> None:
    gate = _depth_gate(tmp_path, _run_metrics("0" * 64, []))
    assert gate["status"] == "pending"
    assert gate["exception"]["value"] is None and "sha256" in gate["exception"]["reason"]


def test_an_override_is_not_an_exception(tmp_path: Path) -> None:
    gate = _depth_gate(tmp_path, _run_metrics(sha256_file(ROOT / PROFILE), ["renderer=cpu"]))
    assert gate["status"] == "pending"
    assert gate["exception"]["value"] is None and "override" in gate["exception"]["reason"]


def test_without_the_run_the_depth_gate_is_pending(tmp_path: Path) -> None:
    register = load_register(ROOT / "configs" / "gates.yaml")
    gates = [g for g in register if g.id == "M3.depth_alignment"]
    exceptions = load_exceptions(ROOT / "configs" / "gate_exceptions.yaml", register)
    emap = ar.load_evidence_map(ROOT / "configs" / "evidence" / "simroom.yaml", {g.id for g in register})
    context = ar.Context(evidence_root=tmp_path, repo_root=ROOT, attestations=[], attestations_path="a.yaml")
    (gate,) = ar.build_report(gates, exceptions, emap, context, generated=CLEAN)["gates"]
    assert gate["status"] == "pending"
    assert gate["default"]["evidence"]["key"] == "default.worst_view_median_m"
    assert gate["exception"]["evidence"]["key"] == "dense.worst_view_median_m"


def test_a_profile_path_must_stay_in_the_repository(tmp_path: Path) -> None:
    from world2.eval.gates import GateRegisterError

    register = load_register(ROOT / "configs" / "gates.yaml")
    entry = {"gate": "M3.depth_alignment", "adr": "ADR-024", "protocol": "dense-profile",
             "profile": "/abs/synthetic-dense.yaml",
             "evidence": {"source": "synthetic_dense_alignment", "key": "dense.worst_view_median_m"},
             "comparator": "<", "threshold": 0.02}  # fmt: skip
    path = tmp_path / "gate_exceptions.yaml"
    path.write_text(yaml.safe_dump([entry]))
    with pytest.raises(GateRegisterError, match="profile"):
        load_exceptions(path, register)
    path.write_text(yaml.safe_dump([{**entry, "profile": "../outside.yaml"}]))
    with pytest.raises(GateRegisterError, match="profile"):
        load_exceptions(path, register)


def test_the_stage_records_every_config_change_as_an_override() -> None:
    from world2 import stages

    committed = stages.load_stage_config("synthetic_dense_alignment", "simroom")
    assert stages._changed_keys(committed, committed) == []
    changed = stages.load_stage_config("synthetic_dense_alignment", "simroom", ["renderer=cpu", "extra.a=1"])
    assert stages._changed_keys(committed, changed) == ["extra", "renderer"]
