"""Offline tests for the downloaded campaign evidence. No Kaggle access is needed."""

from pathlib import Path

import pytest

from world2.common.io import load_json, save_json, sha256_file


def test_download_requires_source_private_metadata_hardware_and_all_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from experiments.phone_audit import verify_files

    run = tmp_path / "remote/build"
    pull = tmp_path / "jobs-test/provenance/build"
    pull.mkdir(parents=True)
    (pull / "download.py").write_text("print('fixture')\n")
    meta = {
        "id": "owner/build",
        "is_private": True,
        "enable_gpu": True,
        "machine_shape": "NvidiaTeslaT4",
        "kernel_sources": [],
        "dataset_sources": ["owner/frozen"],
        "code_file": "download.py",
    }
    save_json(pull / "kernel-metadata.json", meta)
    inv = {
        "metadata": {"build": {**meta, "dataset_sources": ["owner/frozen/1"]}},
        "scripts": {"build": sha256_file(pull / "download.py")},
        "files": {"source.payload": "1" * 64},
        "source": "frozen",
    }
    save_json(tmp_path / "jobs-test/inventory.json", inv)
    save_json(run / "cuda-sh.json", {"result": 0})
    job = {
        "role": "build",
        "source": "frozen",
        "inputs": inv["files"],
        "devices": ["Tesla T4"],
        "outputs": {"cuda-sh.json": sha256_file(run / "cuda-sh.json")},
        "seconds": 125,
    }
    save_json(run / "job-evidence.json", job)
    assert verify_files(tmp_path, "test", "build", {"cuda-sh.json"}) == job
    with pytest.raises(ValueError, match="missing"):
        verify_files(tmp_path, "test", "build", {"phone-colour.json"})
    for key, value in [("devices", ["other"]), ("source", "other"), ("inputs", {}), ("role", "report")]:
        save_json(run / "job-evidence.json", {**job, key: value})
        with pytest.raises(ValueError):
            verify_files(tmp_path, "test", "build", {"cuda-sh.json"})
    save_json(run / "job-evidence.json", job)
    save_json(pull / "kernel-metadata.json", {**meta, "is_private": False})
    with pytest.raises(ValueError, match="private"):
        verify_files(tmp_path, "test", "build", {"cuda-sh.json"})
    save_json(pull / "kernel-metadata.json", meta)
    save_json(run / "cuda-sh.json", {"result": 1})
    with pytest.raises(ValueError, match="digest"):
        verify_files(tmp_path, "test", "build", {"cuda-sh.json"})
    save_json(run / "job-evidence.json", {**job, "outputs": {"../../escape": "a" * 64}})
    with pytest.raises(ValueError, match="unsafe"):
        verify_files(tmp_path, "test", "build", set())


def test_separate_map_never_reuses_superseded_phone_sources(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from experiments.phone_audit import comparison_map
    from experiments.phone_campaign import metadata

    jobs = metadata("user", "test", "private")
    save_json(tmp_path / "jobs-test/inventory.json", {"metadata": jobs})
    result = comparison_map(tmp_path, "test", tmp_path.parent)
    sources = result["sources"]
    for source, data in sources.items():
        if source not in {"check_record", "smoke_metrics"}:
            assert data["path"].startswith(tmp_path.name + "/")
    assert sources["gpu_diagnostic_audit"] == sources["recon_resume"]
    assert sources["recon_ply"]["path"].endswith("remote/build/artifacts/recon/living_room/splats.ply")
    assert sources["rollouts_metrics"]["kernel"] == jobs["learn"]["id"]
    assert sources["throughput_verification"]["kernel"] == jobs["budget"]["id"]
    assert sources["jepa_metrics"]["split_key"] == "split"
    assert sources["jepa_plan_eval"]["split_key"] == "held_out.trained_split"
    assert "refiner_eval" not in result["stages"]
    assert load_json(tmp_path / "jobs-test/inventory.json")["metadata"] == jobs


def test_report_checks_undefined_scores_against_their_exact_null_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from experiments.phone_audit import JOB_STAGES, validate_report
    from experiments.phone_campaign import metadata
    from world2.eval.report import collect_capture, collect_real_reloc

    root = tmp_path / "run"
    jobs = metadata("user", "test", "private")
    save_json(root / "jobs-test/inventory.json", {"metadata": jobs})
    scene = "living_room"
    capture = root / "phone/artifacts"
    learn = root / "remote/learn/artifacts"
    save_json(capture / "capture" / scene / "manifest.json", {"metrics": {"registered_frac": 0.93}})
    save_json(learn / "reloc_real" / scene / "real-reloc.json", {"status": "done", "n_frames": 40})
    stages, sources = {}, {}
    for role in ("build", "names", "learn"):
        for stage in JOB_STAGES[role]:
            directory = root / f"remote/{role}/artifacts" / stage / scene
            manifest = {"commit": "frozen", "status": "done", "finished": "today"}
            save_json(directory / "manifest.json", manifest)
            save_json(directory / "metrics.json", {"seconds": 1.0})
            sources[stage] = {**manifest, "version": 1, "kernel": jobs[role]["id"]}
            stages[stage] = {"seconds": 1.0}
    report = {
        "scene": scene,
        "private": True,
        "gpu_hours": {"missing": [], "chain": ["capture", *stages, "eval"]},
        "sources": sources,
        "stages": stages,
        "capture": collect_capture(capture, scene),
        "real_reloc": collect_real_reloc(learn, scene),
    }
    path = root / "remote/report/artifacts/eval" / scene / "report.json"
    monkeypatch.setattr("experiments.phone_audit.comparison_map", lambda *_: {"stages": report["gpu_hours"]["chain"]})
    save_json(path, report)
    validate_report(root, "test")
    for key in ("capture", "real_reloc"):
        save_json(path, {**report, key: {}})
        with pytest.raises(ValueError, match=key):
            validate_report(root, "test")

    # A true-pose drive with no blocked steps has no positive class for AUROC.
    metrics = learn / "jepa_plan_eval" / scene / "metrics.json"
    save_json(metrics, {"planning_gt": {"blocked_head": {"auroc": float("nan"), "n": 370}}})
    stages["jepa_plan_eval"] = {"planning_gt": {"blocked_head": {"auroc": None, "n": 370}}}
    field = "stages.jepa_plan_eval.planning_gt.blocked_head.auroc"
    save_json(path, {**report, "nonfinite_nulls": [field]})
    validate_report(root, "test")
    for invalid in ({}, {"nonfinite_nulls": [field + ".other"]}, {"nonfinite_nulls": [field, field]}):
        save_json(path, {**report, **invalid})
        with pytest.raises(ValueError, match="nonfinite_nulls"):
            validate_report(root, "test")
    for changed in ({"auroc": 0.0, "n": 370}, {"auroc": None, "n": 369}, {"n": 370}):
        stages["jepa_plan_eval"] = {"planning_gt": {"blocked_head": changed}}
        save_json(path, {**report, "nonfinite_nulls": [field]})
        with pytest.raises(ValueError, match="metrics differ for jepa_plan_eval"):
            validate_report(root, "test")


def test_comparison_is_a_complete_set_of_maps_for_the_acceptance_reader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from experiments.phone_audit import write_maps
    from experiments.phone_campaign import metadata
    from world2.eval.acceptance_report import check_attestations, load_attestations, load_evidence_map
    from world2.eval.gates import load_register

    save_json(tmp_path / "jobs-test/inventory.json", {"metadata": metadata("user", "test", "private")})
    result = write_maps(tmp_path, "test", tmp_path.parent)
    ids = {g.id for g in load_register(Path("configs/gates.yaml"))}
    current = load_evidence_map(result, ids)
    assert current.scene == "living_room" and result.name == "living_room.yaml"
    assert load_evidence_map(result.parent / f"{current.synthetic}.yaml", ids).kind == "synthetic"
    check_attestations(load_attestations(Path("configs/attestations.yaml")), ids, result.parent)
    assert current.sources["recon_ply"].kernel == "user/world2-recon-living-room-test"
    records = result.parent / "attestations.yaml"
    assert all((a.gate, a.scene) != ("M1.ply_opens", "living_room") for a in load_attestations(records))
    records.write_text("# Keep a candidate-specific record intact.\n[]\n")
    write_maps(tmp_path, "test", tmp_path.parent)
    assert records.read_text().startswith("# Keep")


def test_receipt_cannot_join_a_different_local_capture_or_source_tree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import hashlib
    import json
    import tarfile

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from experiments.phone_audit import verify_snapshot

    job = tmp_path / "jobs-test"
    inputs = job / "remote-input"
    inputs.mkdir(parents=True)
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    code = snapshot / "entry.py"
    code.write_text("abc")
    files = {"entry.py": sha256_file(code)}
    digest = hashlib.sha256(json.dumps(files, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    source = "head+worktree." + digest[:16]
    capture = tmp_path / "phone/artifacts/capture/living_room"
    save_json(capture / "manifest.json", {"commit": source, "scene": "living_room", "status": "done"})
    with tarfile.open(inputs / "source.payload", "w:gz") as archive:
        archive.add(code, arcname="world2/entry.py")
    with tarfile.open(inputs / "capture.payload", "w") as archive:
        archive.add(capture / "manifest.json", arcname="manifest.json")
    inputs_sha = {p.name: sha256_file(p) for p in inputs.iterdir()}
    save_json(job / "inventory.json", {"source": source, "files": inputs_sha})
    save_json(inputs / "dataset-metadata.json", {"info": {"isPrivate": True}})
    save_json(
        tmp_path / "freeze.json",
        {"files": files, "source": source, "sha256": digest, "archive": inputs_sha["source.payload"]},
    )
    assert verify_snapshot(tmp_path, "test")["source"] == source
    code.write_text("changed")
    with pytest.raises(ValueError, match="snapshot"):
        verify_snapshot(tmp_path, "test")
    code.write_text("abc")
    save_json(capture / "manifest.json", {"commit": source, "scene": "living_room", "status": "failed"})
    with pytest.raises(ValueError, match="capture"):
        verify_snapshot(tmp_path, "test")


def test_progress_counts_shared_evidence_once_and_requires_all_scene_results(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from experiments.acceptance_progress import summarise

    scopes = {"M0.x": "repo", "M2.y": "synthetic", "M3.z": "scene", "M4.u": "scene"}
    shared = {"id": "M0.x", "status": "pass", "binding": True}
    synthetic = {"id": "M2.y", "status": "exception", "binding": True}
    room = {"id": "M3.z", "status": "pass", "binding": True}
    skipped = {"id": "S4.w", "status": "fail", "binding": False}
    pending = {"id": "M4.u", "status": "pending", "binding": True}
    rows = {
        "sim": [synthetic],
        "room": [shared, {**synthetic, "reference": "sim"}, room, pending, skipped],
        "phone": [shared, {**synthetic, "reference": "sim"}, {**room, "status": "fail"}, {**pending, "status": "pass"}],
    }
    totals = summarise(scopes, rows)
    assert totals["by_id"] == {"pass": 1, "exception": 1, "pending": 1, "fail": 1}
    assert totals["by_scope"] == {"pass": 3, "exception": 1, "pending": 1, "fail": 1}
    with pytest.raises(ValueError, match="absent"):
        summarise({**scopes, "M5.other": "scene"}, rows)
    with pytest.raises(ValueError, match="disagree"):
        summarise(scopes, {**rows, "third": [{**shared, "status": "fail"}]})
    with pytest.raises(ValueError, match="disagree"):
        summarise(scopes, {**rows, "third": [{**shared, "default": {"value": 999}}]})
