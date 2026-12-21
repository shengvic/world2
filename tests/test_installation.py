"""S6-A11/A14. The candidate never gets to write an active reference."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from pydantic import ValidationError
from s6_handoff import bind_review, build_site, survey
from s6_site import SCENE

from world2.common.io import load_json, save_json, sha256_file


@pytest.fixture(scope="module")
def dist(tmp_path_factory: pytest.TempPathFactory) -> Path:
    # The unit suite needs no Node build. Browser rehearsal uses the real viewer/dist.
    root = tmp_path_factory.mktemp("static")
    (root / "index.html").write_text('<!doctype html><script type="module" src="./assets/viewer.js"></script>')
    (root / "assets").mkdir()
    (root / "assets/viewer.js").write_text('document.title = "Fixture";')
    save_json(root / "build-info.json", {"commit": "a" * 40, "dirty": False, "lock_sha256": "c" * 64})
    return root


@pytest.fixture(scope="module")
def site(tmp_path_factory: pytest.TempPathFactory, dist: Path) -> Path:
    root = tmp_path_factory.mktemp("synthetic") / "site"
    build_site(root, dist)
    save_json(root / "active.json", {"revision": "prior"})
    return root


@pytest.fixture
def candidate(site: Path, tmp_path: Path) -> Path:
    return shutil.copytree(site, tmp_path / "copy")


def check(root: Path, record: dict | None = None):
    from world2.installation import SiteRevision, validate_revision

    active = root / "active.json"
    before = (active.read_bytes(), active.stat().st_mtime_ns) if active.exists() else None
    revision = (
        SiteRevision.read(root / "revision.json")
        if record is None
        else SiteRevision.model_validate_json(json.dumps(record))
    )
    result = validate_revision(revision, root)
    assert before == ((active.read_bytes(), active.stat().st_mtime_ns) if active.exists() else None)
    return result


@pytest.mark.slow
def test_verified_fixture_preserves_omissions_and_effort(site: Path) -> None:
    result = check(site)
    assert result.ok and result.status == "verified_fixture" and not result.issues
    assert result.requested_area_m2 == 6.0 and result.approved_area_m2 == 2.0 and result.omitted_area_m2 == 4.0
    assert result.areas_m2 == dict(observed=3.0, masked=1.0, inaccessible=1.0, unknown=1.0)
    assert result.operator_minutes == 27.0 and result.retakes == result.return_visits == 1
    assert result.cost_minor == 1400 and result.currency == "USD"
    assert result.opening_errors_m == {"private-opening": pytest.approx(0.01)}
    assert result.replays == 2 and result.reference_m == 0.5
    assert not result.field_approved and not result.physical_clearance


@pytest.mark.slow
def test_valid_capped_replay(candidate: Path, dist: Path) -> None:
    from world2.common.paths import Workspace
    from world2.viewer.bundle import export_bundle

    replay = candidate / "replay"
    replay.rename(candidate / "full")
    export_bundle(SCENE, Workspace(candidate), replay, viewer_dist=dist, max_gaussians=4000, media=False, rollouts=1)
    bundle = load_json(replay / "bundle.json")
    assert bundle["splat"]["count"] == 4000 < bundle["splat"]["source_count"]
    record = load_json(candidate / "revision.json")
    record["artifacts"]["bundle_sha256"] = sha256_file(replay / "bundle.json")
    bind_review(record)
    result = check(candidate, record)
    assert result.ok and result.replays == 1


@pytest.mark.slow
def test_cpu_stages_feed_the_handoff(tmp_path: Path, dist: Path) -> None:
    """Exercise the downstream contracts with actual stage output, including optional missing metrics."""
    root = tmp_path / "cpu"
    build_site(root, dist, cpu_stages=True)
    result = check(root)
    assert result.ok and result.status == "verified_fixture" and result.replays == 2
    assert not result.field_approved and not result.physical_clearance
    out = root / "artifacts" / "eval" / SCENE
    summary = load_json(out / "installation.json")
    assert summary["synthetic"] and summary["status"] == "ready_for_review"
    assert summary["timing_basis"] == "cpu_fixture" and summary["gpu_hours"] is None
    assert summary["scale_status"] == "pass" and summary["estimated_m"] == pytest.approx(0.5, abs=0.01)
    assert summary["n_views"] == 3 and summary["n_rollouts"] == 4
    assert summary["n_completed_goals"] == summary["n_requested_goals"] == 2
    assert "CPU rehearsal" in (out / "installation.md").read_text()


@pytest.mark.slow
@pytest.mark.parametrize(
    "bad",
    [
        "program",
        "other_revision",
        "different_scene",
        "swapped_track",
        "wrong_track_binding",
        "stale_rollout",
        "changed_piece",
        "changed_viewer",
        "missing_viewer",
        "missing_script",
        "replaced_script",
        "extra_media",
        "listed_private_media",
        "swapped_piece_ids",
        "wrong_display_name",
        "wrong_mobility",
        "viewer_media",
        "rehashed_equal_size_pieces",
        "wrong_source_splats",
        "invalid_piece_count",
        "reassigned_piece",
        "foreign_manifest",
        "no_tracks",
        "mismatched_labels",
        "duplicate_key",
        "escape",
        "symlink",
    ],
)
def test_wrong_replay_rejected(candidate: Path, bad: str) -> None:
    base = candidate / "replay"
    record = load_json(candidate / "revision.json")
    path = base / "bundle.json"
    bundle = load_json(path)
    first, second = bundle["rollouts"]
    if bad == "program":
        bundle["program_sha"] = "a" * 64
    elif bad == "other_revision":
        record["revision_id"] = "r02"
    elif bad == "different_scene":
        bundle["scene"] = "another"
    elif bad == "swapped_track":
        shutil.copyfile(base / second["file"], base / first["file"])
        bundle["files"][first["file"]] = sha256_file(base / first["file"])
    elif bad == "wrong_track_binding":
        first["program_sha_recorded"] = "c" * 64
    elif bad == "stale_rollout":
        folder = candidate / "artifacts" / "rollouts" / SCENE / "rollouts"
        shutil.copyfile(folder / second["name"] / "rollout.npz", folder / first["name"] / "rollout.npz")
    elif bad == "changed_piece":
        (base / bundle["pieces"][0]["file"]).write_bytes(b"replacement")
    elif bad == "changed_viewer":
        (base / "index.html").write_text("changed")
    elif bad == "missing_viewer":
        bundle["viewer"] = None
    elif bad == "missing_script":
        (base / "assets/viewer.js").unlink()
        del bundle["viewer"]["files"]["assets/viewer.js"]
    elif bad == "replaced_script":
        script = base / "assets/viewer.js"
        script.write_text("// Missing viewer")
        bundle["viewer"]["files"]["assets/viewer.js"] = sha256_file(script)
    elif bad == "extra_media":
        (base / "private.jpg").write_bytes(b"unlisted")
    elif bad == "listed_private_media":
        (base / "private.jpg").write_bytes(b"unrelated")
        bundle["files"]["private.jpg"] = sha256_file(base / "private.jpg")
    elif bad == "swapped_piece_ids":
        a, b = bundle["pieces"][1:3]
        a["id"], b["id"] = b["id"], a["id"]
    elif bad == "wrong_display_name":
        bundle["objects"][0]["name"] = "wrong"
    elif bad == "wrong_mobility":
        bundle["objects"][0]["mobility"] = "wrong"
    elif bad == "viewer_media":
        (base / "private.jpg").write_bytes(b"unrelated")
        bundle["viewer"]["files"]["private.jpg"] = sha256_file(base / "private.jpg")
    elif bad == "rehashed_equal_size_pieces":
        a, b = bundle["pieces"][-2:]
        left, right = base / a["file"], base / b["file"]
        assert a["count"] == b["count"] and left.read_bytes() != right.read_bytes()
        original = left.read_bytes()
        left.write_bytes(right.read_bytes())
        right.write_bytes(original)
        for piece in (a, b):
            bundle["files"][piece["file"]] = sha256_file(base / piece["file"])
    elif bad == "wrong_source_splats":
        (candidate / "artifacts" / "proxy" / SCENE / "splats.pt").write_bytes(b"stale")
    elif bad == "invalid_piece_count":
        bundle["pieces"][0]["count"] += 1
        bundle["splat"]["count"] += 1
        bundle["splat"]["source_count"] += 1
    elif bad == "reassigned_piece":
        a, b = bundle["pieces"][1:3]
        a["file"], b["file"] = b["file"], a["file"]
    elif bad == "foreign_manifest":
        bundle["source"]["rollouts_manifest_sha"] = "1" * 64
    elif bad == "no_tracks":
        bundle["rollouts"].clear()
    elif bad == "mismatched_labels":
        bundle["labels"]["labels_program_sha"] = "1" * 64
    elif bad == "escape":
        bundle["files"]["../survey.json"] = sha256_file(candidate / "survey.json")
    elif bad == "symlink":
        original = base / first["file"]
        outside = candidate / "outside"
        original.rename(outside)
        original.symlink_to(outside)
    save_json(path, bundle)
    if bad == "duplicate_key":
        path.write_text('{"scene":"hidden",' + path.read_text()[1:])
    # Even re-hashing the altered inventory and recording another decision cannot validate a different replay.
    record["artifacts"]["bundle_sha256"] = sha256_file(path)
    bind_review(record)
    result = check(candidate, record)
    assert not result.ok and result.issues


@pytest.mark.slow
@pytest.mark.parametrize("change", ["arrays", "folder"])
def test_source_swap_before_stock_reexport_is_rejected(candidate: Path, dist: Path, change: str) -> None:
    from world2.common.paths import Workspace
    from world2.viewer.bundle import export_bundle

    root = candidate / "artifacts" / "rollouts" / SCENE / "rollouts"
    first, second = root / "r00000", root / "r00001"
    if change == "arrays":
        before = (first / "rollout.npz").read_bytes()
        shutil.copyfile(second / "rollout.npz", first / "rollout.npz")
        (second / "rollout.npz").write_bytes(before)
    else:
        shutil.copytree(second, first, dirs_exist_ok=True)
    replay = candidate / "replay"
    replay.rename(candidate / "original")
    export_bundle(SCENE, Workspace(candidate), replay, viewer_dist=dist, media=False, rollouts=2)
    record = load_json(candidate / "revision.json")
    record["artifacts"]["bundle_sha256"] = sha256_file(replay / "bundle.json")
    bind_review(record)
    assert not check(candidate, record).ok


def test_viewer_build_must_contain_its_entry_script(tmp_path: Path, dist: Path) -> None:
    incomplete = shutil.copytree(dist, tmp_path / "incomplete")
    (incomplete / "assets/viewer.js").unlink()
    with pytest.raises(ValueError, match="viewer"):
        build_site(tmp_path / "site", incomplete)


@pytest.mark.slow
@pytest.mark.parametrize("change", ["mirror", "stages", "scale_status", "unresolved_openings"])
def test_rehashed_eval_metrics_need_independent_support(candidate: Path, change: str) -> None:
    folder = candidate / "artifacts" / "eval" / SCENE
    manifest, metrics = load_json(folder / "manifest.json"), load_json(folder / "metrics.json")
    if change == "mirror":
        metrics.update(seconds=0.0, n_stages=0, scale_status="miss")
    elif change == "stages":
        metrics["stages"][0] = "another_stage"
    else:
        manifest["metrics"][change] = metrics[change] = "miss" if change == "scale_status" else 9
    save_json(folder / "metrics.json", metrics)
    manifest["metrics_sha256"] = sha256_file(folder / "metrics.json")
    save_json(folder / "manifest.json", manifest)
    record = load_json(candidate / "revision.json")
    record["artifacts"]["manifests"]["eval"] = sha256_file(folder / "manifest.json")
    bind_review(record)
    assert not check(candidate, record).ok


@pytest.mark.slow
@pytest.mark.parametrize("role", ["unauthorized visitor", "trained_operator"])
def test_declared_operator_must_be_authorized_for_this_capture(site: Path, role: str) -> None:
    record = load_json(site / "revision.json")
    record["capture"]["operator_role"] = role
    bind_review(record)
    assert not check(site, record).ok


@pytest.mark.slow
def test_invalid_private_opening_is_a_sanitized_cli_rejection(candidate: Path) -> None:
    from typer.testing import CliRunner

    from world2.cli import app

    path = candidate / "artifacts" / "eval" / SCENE / "manifest.json"
    manifest = load_json(path)
    manifest["config"]["opening_checks"][0]["name"] = None
    save_json(path, manifest)
    record = load_json(candidate / "revision.json")
    record["artifacts"]["manifests"]["eval"] = sha256_file(path)
    bind_review(record)
    save_json(candidate / "revision.json", record)
    result = CliRunner().invoke(app, ["check-installation", "--root", str(candidate)])
    assert result.exit_code == 2 and json.loads(result.output)["status"] == "rejected"
    assert str(candidate) not in result.output and "Traceback" not in result.output


@pytest.mark.slow
@pytest.mark.parametrize(
    "bad",
    [
        "missing_cell",
        "repeat",
        "no_reason",
        "no_action",
        "no_view",
        "unposed",
        "unknown_object",
        "unknown_as_observed",
        "shrink",
        "lost_opening",
        "no_omission",
        "repeat_approved",
    ],
)
def test_coverage_cannot_shrink_silently(candidate: Path, bad: str) -> None:
    root = candidate
    sheet = survey()
    cells = sheet["cells"]
    if bad == "missing_cell":
        cells.pop()
    elif bad == "repeat":
        cells[-1] = cells[0]
    elif bad == "no_reason":
        del cells[3]["reason"]
    elif bad == "no_action":
        del cells[2]["next_action"]
    elif bad == "no_view":
        cells[0]["views"] = []
    elif bad == "unposed":
        cells[0]["views"] = ["p000040_v00.jpg"]
    elif bad == "unknown_object":
        cells[2]["uncertain_objects"] = [40000]
    elif bad == "lost_opening":
        del cells[1]["openings"]
    # The geometry and rollouts are unchanged. Pin each survey in its own copy of the eval inputs.
    record = load_json(root / "revision.json")
    save_json(root / "survey.json", sheet)
    record["survey_sha256"] = sha256_file(root / "survey.json")
    path = root / "artifacts" / "eval" / SCENE / "manifest.json"
    evaluation = load_json(path)
    evaluation["config"]["installation"]["survey_sha256"] = record["survey_sha256"]
    save_json(path, evaluation)
    record["artifacts"]["manifests"]["eval"] = sha256_file(path)
    if bad == "unknown_as_observed":
        record["approved_cells"].append(cells[-1]["xy"])
        record["omitted_area_m2"] = 3.0
    elif bad == "shrink":
        sheet["requested"].pop()
        cells.pop()
        save_json(root / "survey.json", sheet)
        record["survey_sha256"] = sha256_file(root / "survey.json")
        record["omitted_area_m2"] = 3.0
    elif bad == "no_omission":
        record["omitted_area_m2"] = 0.0
    elif bad == "repeat_approved":
        record["approved_cells"].append([0, 0])
        record["omitted_area_m2"] = 3.0
    bind_review(record)
    assert not check(root, record).ok


@pytest.mark.slow
@pytest.mark.parametrize(
    "bad",
    [
        "rights",
        "unauthorized",
        "visible_operator",
        "expired",
        "revoked",
        "scope",
        "late_rights",
        "not_reviewed",
        "not_opened",
        "pre_capture",
        "unreviewed_page",
        "effort",
        "cost",
        "no_time",
        "retake_reason",
        "missing_attempt_cost",
        "retake_time",
        "lost_visit",
        "wrong_program",
        "wrong_export",
        "manifest",
        "missing_opening",
        "not_synthetic",
        "moved_measurement",
        "old_decision",
    ],
)
def test_review_limits(site: Path, bad: str) -> None:
    record = load_json(site / "revision.json")
    permission, review, effort = (record[k] for k in ("permission", "review", "effort"))
    if bad == "rights":
        record["permission"] = None
    elif bad == "unauthorized":
        review["reviewer"] = "visitor"
    elif bad == "visible_operator":
        review["operator_visible"] = True
    elif bad == "expired":
        permission["retain_until"] = "2025-01-03T00:00:00Z"
    elif bad == "revoked":
        permission["withdrawn"] = True
    elif bad == "scope":
        permission["scope"].remove("record")
    elif bad == "late_rights":
        permission["valid_from"] = "2025-01-02T11:00:00Z"
    elif bad == "not_reviewed":
        review["decision"] = "pending"
    elif bad == "not_opened":
        review["replay_opened"] = False
    elif bad == "pre_capture":
        review["at"] = "2025-01-01T15:00:00Z"
    elif bad == "unreviewed_page":
        review["privacy_checked"] = False
    elif bad == "effort":
        record["effort"] = None
    elif bad == "cost":
        effort["cost"] = None
    elif bad == "no_time":
        effort["minutes_by_stage"] = {}
    elif bad == "retake_reason":
        effort["retakes"][0]["reason"] = " "
    elif bad == "missing_attempt_cost":
        effort["cost"]["total_minor"] = 1200
    elif bad == "retake_time":
        effort["total_minutes"] = 24.0
    elif bad == "lost_visit":
        effort["return_visits"] = 0
    elif bad == "wrong_program":
        record["artifacts"]["program_sha256"] = "1" * 64
    elif bad == "wrong_export":
        record["capture"]["export_sha256"] = "1" * 64
    elif bad == "manifest":
        del record["artifacts"]["manifests"]["jepa_features"]
    elif bad == "missing_opening":
        record["opening_decisions"] = {}
    elif bad == "not_synthetic":
        record["synthetic"] = False
    elif bad == "moved_measurement":
        record["capture"]["camera_height_m"] = 2.0
    elif bad == "old_decision":
        record["capture"]["camera"] = "shifted"
    if bad != "old_decision":
        bind_review(record)
    assert not check(site, record).ok


@pytest.mark.slow
def test_scale_pass_cannot_authorize_bad_opening(tmp_path: Path, dist: Path) -> None:
    root = tmp_path / "gap"
    record = build_site(root, dist, opening_m=1.05)
    measurements = load_json(root / "artifacts" / "eval" / SCENE / "scale_check.json")
    assert measurements["length"]["status"] == "pass"
    assert measurements["openings"][0]["status"] == "unresolved"
    assert not check(root, record).ok
    record["opening_decisions"]["private-opening"] = "unresolved"
    bind_review(record)
    result = check(root, record)
    assert result.ok and result.unresolved_openings == 1 and not result.physical_clearance


def test_missed_scale_blocks_even_with_clearance_withheld(tmp_path: Path, dist: Path) -> None:
    root = tmp_path / "wrong-length"
    record = build_site(root, dist, tape_m=1.0)
    record["opening_decisions"]["private-opening"] = "unresolved"
    bind_review(record)
    assert not check(root, record).ok


@pytest.mark.slow
@pytest.mark.parametrize("bad", ["support", "page", "measurement", "summary", "views", "manifest", "symlink", "digest"])
def test_rehashed_private_evidence_is_checked(candidate: Path, bad: str) -> None:
    record = load_json(candidate / "revision.json")
    artifacts = candidate / "artifacts"
    out = artifacts / "eval" / SCENE
    pins = record["artifacts"]
    if bad == "support":
        path = artifacts / "capture" / SCENE / "frames" / "masks" / "p000000_v00.png"
        path.write_bytes(b"bad")
    elif bad == "page":
        page = out / "installation.md"
        page.write_text(page.read_text() + "\n![still](location.jpg)\n")
        pins["page_sha256"] = sha256_file(page)
    elif bad == "measurement":
        src = out / "scale_check.json"
        data = load_json(src)
        data["length"]["status"] = "pending"
        save_json(src, data)
        pins["measurements_sha256"] = sha256_file(src)
    elif bad == "summary":
        src = out / "installation.json"
        save_json(src, {**load_json(src), "note": "private identifier"})
        pins["summary_sha256"] = sha256_file(src)
    elif bad == "views":
        src = artifacts / "capture" / SCENE / "views.json"
        src.write_bytes(src.read_bytes() + b"\n")
        record["capture"]["views_sha256"] = sha256_file(src)
    elif bad == "manifest":
        src = artifacts / "proxy" / SCENE / "manifest.json"
        data = load_json(src)
        data["diagnostics"]["height_scale"]["source"] = "default"
        save_json(src, data)
        pins["manifests"]["proxy"] = sha256_file(src)
    elif bad == "symlink":
        out.rename(candidate / "elsewhere")
        out.symlink_to(candidate / "elsewhere", target_is_directory=True)
    elif bad == "digest":
        pins["summary_sha256"] = "d" * 64
    bind_review(record)
    assert not check(candidate, record).ok


@pytest.mark.slow
def test_strict_revision_input(site: Path, tmp_path: Path) -> None:
    from world2.installation import SiteRevision

    record = load_json(site / "revision.json")
    for change in (
        {"scene": "../a"},
        {"parent": "prior"},
        {"physical_clearance": True},
        {"omitted_area_m2": -1.0},
        {"omitted_area_m2": float("nan")},
    ):
        with pytest.raises(ValidationError):
            SiteRevision.model_validate_json(json.dumps({**record, **change}))
    path = tmp_path / "ambiguous.json"
    path.write_text('{"scene":"other",' + (site / "revision.json").read_text()[1:])
    with pytest.raises(ValueError):
        SiteRevision.read(path)


@pytest.mark.slow
def test_private_review_cli_exposes_only_aggregates(candidate: Path) -> None:
    from typer.testing import CliRunner

    from world2.cli import app

    runner = CliRunner()
    args = ["check-installation", "--root", str(candidate)]
    clean = runner.invoke(app, args)
    assert clean.exit_code == 0
    assert json.loads(clean.output)["status"] == "verified_fixture"
    (candidate / "replay" / "index.html").unlink()
    invalid = runner.invoke(app, args)
    assert invalid.exit_code == 2 and json.loads(invalid.output)["status"] == "rejected"
    (candidate / "revision.json").write_text('{"secret": "sensitive label"}')
    malformed = runner.invoke(app, args)
    assert malformed.exit_code == 2 and json.loads(malformed.output)["status"] == "rejected"
    for run in (clean, invalid, malformed):
        assert all(
            word not in run.output for word in (str(candidate), "reviewer-a", "private-opening", "sensitive label")
        )
