"""Check that reviewed labels and attestations still describe the committed evidence."""

from pathlib import Path

import numpy as np
import yaml

from world2.common.io import load_json, sha256_file, sha256_json

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs"


def test_room_refiner_rollout_label_belongs_to_the_audited_run() -> None:
    scene = "mipnerf360_room"
    source = yaml.safe_load((CONFIG / "evidence" / f"{scene}.yaml").read_text())["sources"]["refiner_eval"]
    report = load_json(ROOT / source["path"])
    assert source["base"] == "repo" and source["split"] == "rollout"
    train, evaluation = (report["stages"][name] for name in ("refiner_train", "refiner_eval"))
    t, e, r = (report["sources"][name] for name in ("refiner_train", "refiner_eval", "rollouts"))
    # A replacement producer needs its own check of split construction, checkpoint and selected clips.
    assert (t["commit"], e["commit"]) == (
        "2fc1a502edefba6b15af07deb2d7e2bf15ac1a6a",
        "fd19f2871da66c8831b8135ac76af0a58d3f31ca",
    )
    assert t["version"] == e["version"] == 1 and r["version"] == 2
    assert source["kernel"] == e["kernel"]
    assert "/" + t["kernel"].split("/")[-1] + "/" in evaluation["checkpoint"]
    assert train["step"] == evaluation["train_step"] == 2781
    data = train["data"]
    sig = data["signature"]
    assert sig["source"] == f"{scene}@{r['commit'][:12]}/{r['finished']}"
    assert "/" + r["kernel"].split("/")[-1] + "/" in data["source"]
    assert sig["clips_per_rollout"] == 1 and sig["val_split_every"] == 10
    assert data["n_train"] + data["n_val"] == data["n_rollouts"] == 300
    assert data["val_rollouts"] == [f"r{i:05d}" for i in range(9, 300, 10)]
    assert data["n_val"] == evaluation["n_clips"] == 30


def test_direct_simroom_evidence_backs_any_silhouette_approval() -> None:
    name = "M3.silhouette_alignment"
    gate = next(g for g in yaml.safe_load((CONFIG / "gates.yaml").read_text()) if g["id"] == name)
    assert gate["binding"] and gate["scope"] == "synthetic" and gate["evidence"]["source"] == "attestations"
    source = yaml.safe_load((CONFIG / "evidence/simroom.yaml").read_text())["sources"]["silhouette_review"]
    assert source["base"] == "repo"
    path = ROOT / source["path"]
    report = load_json(path)
    assert report["schema"] == "world2.silhouette-review/1" and report["scene"] == "simroom"
    assert report["frames"] == sum(run["frames"] for run in report["runs"]) > 0
    for run in report["runs"]:
        assert {"seg.npz", "proxy.mp4", "cameras.json", "rollout.npz"} <= run["sha256"].keys()
        assert len(run["proxy_mae"]) == run["frames"]
        assert np.isfinite(run["proxy_mae"]).all()
        keys = {(x["frame"], x["id"]) for x in run["counts"]}
        assert len(keys) == len(run["counts"])
        assert all(0 <= frame < run["frames"] and oid >= 0 for frame, oid in keys)
    rows = [x for run in report["runs"] for x in run["counts"]]
    assert report["object_frames"] == len(rows) > 0
    assert all(r["saved"] + r["proxy"] - r["intersection"] == r["union"] > 0 for r in rows)
    assert report["pooled_iou"] == sum(r["intersection"] for r in rows) / sum(r["union"] for r in rows)
    assert report["median_iou"] == np.median([r["intersection"] / r["union"] for r in rows])
    assert report["missed"] == sum(r["saved"] == 0 for r in rows)
    assert report["spurious"] == sum(r["proxy"] == 0 for r in rows)
    for a in yaml.safe_load((CONFIG / "attestations.yaml").read_text()):
        if a["gate"] == name:
            assert a["scene"] == "simroom" and a["source"] == "silhouette_review"
            assert a["sha256"] == sha256_file(path)


def test_simroom_surface_controls_refer_to_the_two_distinct_reviews() -> None:
    from world2.eval.silhouette_alignment import _summary

    results = ROOT / "docs/results"
    prior = load_json(results / "simroom.silhouette.json")
    direct = results / "simroom.silhouette-surfaces.json"
    latest = load_json(direct)
    replay = load_json(results / "simroom.surfaces-controls.json")
    paired = load_json(results / "simroom.surfaces-comparison.json")
    assert sha256_file(direct) == replay["review_sha256"] == paired["after_review_sha256"]
    # A reserialized .pt can differ. Every original run, including its saved inputs
    # and count rows, must match the archived reference.
    assert paired["before_runs_sha256"] == sha256_json(prior["runs"])
    assert paired["before_program_sha256"] == prior["sha256"]["scene_program.json"]
    assert replay["replayed_frames_exact"] == latest["frames"] == 64
    assert replay["variants"]["same_boxes"]["pooled_iou"] == 1.0
    for review, report in ((prior, paired["original_poses"]["results"]["original"]), (latest, paired["fresh"])):
        rows = [r for run in review["runs"] for r in run["counts"]]
        assert _summary(rows).items() <= report.items()
        assert report["mask_errors"] == sum(r["union"] - r["intersection"] for r in rows)
    own = paired["ownership"]
    for key in ("before", "after"):
        scores = own[key]
        assert sum(obj[f"{key}_correct"] for obj in own["objects"].values()) == scores["correct"]
        assert scores["correct"] + scores["unassigned"] + scores["wrong_object"] == own["object_samples"]
    assert own["after"]["architecture_assigned"] == 0
    assert own["after"]["correct"] == own["object_samples"]


def test_reconstruction_and_box_repairs_use_matching_inputs_and_scores() -> None:
    """Bind numeric-only evidence to the frozen campaign and to the actual new reconstruction."""
    results = ROOT / "docs/results"
    archived = results / "living_room.campaign.json"
    old = load_json(archived)
    restart = load_json(results / "living_room.restart.json")
    boxes = load_json(results / "living_room.boxes.json")
    assert restart["f1214"]["comparison_sha256"] == sha256_file(archived)
    assert restart["source_archive_sha256"] == old["source_archive_sha256"]
    assert old["support"]["input_sha256"].items() <= boxes["inputs_sha256"].items()
    original, new = boxes["f1214_reconstruction"], boxes["ordered_reconstruction"]
    assert original["all"]["legacy_fit"]["median"] == old["support"]["before_median"]
    assert original["all"]["legacy_export"]["median"] == old["support"]["exported_median"]
    outputs = restart["jobs"]["sample"]["verified_sha256"]
    assert new["recon_sha256"] == outputs["artifacts/recon/living_room/splats.pt"]
    gates = restart["component_gate_checks"]
    assert new["all"]["bounded_fit"]["median"] == gates["M2.mask_iou"]["value"]
    for comparison in (original, new):
        assert comparison["geometry_comparison"]["max_abs_tensor_delta"]["object_ids"] == 0
        columns = dict(zip(boxes["per_object_columns"], zip(*comparison["per_object"], strict=True), strict=True))
        assert list(columns.pop("object_id")) == list(range(len(comparison["per_object"])))
        for name, scores in columns.items():
            summary = comparison["all"][name]
            assert np.median(scores) == summary["median"]
            assert sum(v >= 0.5 for v in scores) == summary["at_least_half"]
        for key in ("all", "held_out"):
            summary = comparison[key]
            assert summary["fit_cameras"] == (120 if key == "all" else 96)
            assert summary["score_cameras"] == (120 if key == "all" else 24)
            assert summary["guarded_export"]["median"] >= gates["M2.mask_iou"]["threshold"]
            assert summary["guarded_sanity"]["ok"] and summary["guarded_sanity"]["n_dynamic"] > 0

    roles = ("full", "resume-a", "resume-b")
    for role in roles[1:]:
        assert restart["restore_state_reports"][role]["exact"]
        assert restart["copies"][role] == restart["shared_prefix_sha256_verified"]
    workers = restart["workers"]
    assert {w["steps"] for w in workers.values()} == {restart["steps_all"]} == {7000}
    for i, a in enumerate(roles):
        for b in roles[i + 1 :]:
            expected = abs(workers[a]["psnr"] - workers[b]["psnr"])
            assert (
                restart["paired_psnr_differences_db"][f"{a}_vs_{b}"] == expected <= gates["M1.resume_psnr"]["threshold"]
            )
    assert restart["same_eval_cameras_and_configs"] and restart["same_views_as_f1214"]
    assert restart["evaluation"]["all_five_per_view_results_equal"]
    views = restart["evaluation"]["per_view_in_order"]
    assert len(views) == 8 and sum(v["psnr"] for v in views) / 8 == workers["full"]["psnr"]


def test_locality_replay_keeps_the_recorded_miss_and_all_cameras() -> None:
    results = ROOT / "docs/results"
    stage = load_json(results / "mipnerf360_room.json")["stages"]["edit"]
    original = stage["edits"]["demo"]["metrics"]["locality_psnr_db"]
    audit = load_json(results / "mipnerf360_room.locality.json")
    assert audit["locality_psnr_db"] == original
    assert audit["views"] == len(original["per_view"]) == 24
    failed = [i for i, score in enumerate(original["per_view"]) if score < original["threshold_db"]]
    assert [row["view"] for row in audit["failed_views"]] == failed == [0, 2, 8]
    assert not original["pass"] and original["worst_view"] == 8
    for control in audit["controls_same_mask"].values():
        assert len(control["per_view"]) == audit["views"]
        assert control["threshold_db"] == original["threshold_db"]
    assert (
        audit["refit_diagnostic"]["before_sha"]
        != load_json(results / "mipnerf360_room.edit-comparison.json")["worlds"]["before"]["program_sha"]
    )


def test_simroom_recovery_and_direct_review_use_the_same_proxy() -> None:
    mapping = yaml.safe_load((CONFIG / "evidence/simroom.yaml").read_text())
    # The older 52-view COLMAP control remains independent of the saved rollout cameras.
    assert mapping["sources"]["synthetic_acceptance"]["path"] == "validation/synthetic-acceptance.json"
    assert not {"M1.colmap_position", "M1.colmap_rotation"} & mapping["overrides"].keys()
    ref = mapping["overrides"]["M2.simroom_recovery"]
    source = mapping["sources"][ref["source"]]
    assert source["base"] == "repo" and ref["key"] == "proxy.after.recovered_frac"
    pair = load_json(ROOT / source["path"])
    direct = ROOT / mapping["sources"]["silhouette_review"]["path"]
    assert pair["after_review_sha256"] == sha256_file(direct)
    objects = pair["ownership"]["objects"]
    assert len(objects) == len({o["id"] for o in objects.values()}) == 8
    assert min(o["after_iou_3d"] for o in objects.values()) >= 0.5
    assert pair["proxy"]["before"]["recovered_frac"] == 7 / 8
    assert pair["proxy"]["after"]["recovered_frac"] == 8 / 8
