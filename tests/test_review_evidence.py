"""Check that reviewed labels and attestations still describe the committed evidence."""

from pathlib import Path

import numpy as np
import yaml

from world2.common.io import load_json, sha256_file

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
