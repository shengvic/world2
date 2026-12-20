"""S6-A5. Hold out source panoramas, including across order, filtering and restart changes."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
from s6_inputs import posed_export

from world2.capture import views
from world2.capture.panorama import MaskSettings, ViewLayout
from world2.common.camera import Camera, load_cameras, save_cameras
from world2.common.io import load_json
from world2.recon.dataset import ColmapDataset


def ordered_index() -> views.ViewIndex:
    layout = ViewLayout(size=32)
    source = views.ViewSource(
        width=128,
        height=64,
        frame_count=480,
        decoder="fixture",
        export_sha256="a" * 64,
        original_sha256="b" * 64,
        note="test",
        target_frames=120,
        min_sharpness=0.0,
    )
    frames = {
        f"p{s:06d}_v{v:02d}.jpg": views.Frame(
            panorama=f"p{s:06d}",
            view=v,
            yaw_deg=yaw,
            pitch_deg=pitch,
            masked_frac=0.0,
            sha256="c" * 64,
            mask_sha256="f" * 64,
        )
        for s in range(120)
        for v, (yaw, pitch) in enumerate(layout.angles())
    }
    return views.ViewIndex(
        schema="world2.views/1",
        projection="equirectangular",
        source=source,
        layout=layout,
        mask=MaskSettings(nadir_deg=0),
        intrinsics=views.Intrinsics.for_layout(layout),
        frames=frames,
        panoramas=[views.Panorama(frame_index=4 * s, status="retained") for s in range(120)],
        skipped={},
    )


def test_whole_panorama_split(tmp_path: Path) -> None:
    index = ordered_index()
    cam = Camera.look_at("c", [1, 0, 0], [0, 0, 0], 32, 32, 90)
    cameras = [replace(cam, name=Path(name).stem) for name in index.frames]

    def old_groups(side: str) -> set[tuple[str, int]]:
        ds = ColmapDataset(tmp_path / "flat.json", tmp_path, side, cameras=cameras)
        return {index.group(c.name + ".jpg") for c in ds.cameras}

    assert len(old_groups("train") & old_groups("val")) == 120
    split = views.split_views(index, 8)
    assert (len(split.train), len(split.val)) == (1260, 180)
    assert (len(split.train_groups), len(split.val_groups)) == (105, 15)
    assert split.train_groups.isdisjoint(split.val_groups)
    assert split.val_groups == {("a" * 64, n) for n in range(0, 480, 32)}
    assert split.val[12] == "p000008_v00.jpg"
    index = index.model_copy(update={"frames": dict(reversed(index.frames.items()))})
    assert views.split_views(index, 8) == split


def test_dataset_is_independent_of_camera_order_and_registration(tmp_path: Path) -> None:
    cap = tmp_path / "capture"
    posed_export(cap, count=10)
    cameras = load_cameras(cap / "cameras.json")
    save_cameras(cap / "cameras.json", list(reversed(cameras[1:15] + cameras[16:])))
    train, val = (ColmapDataset(cap / "cameras.json", cap / "frames/images", s) for s in ("train", "val"))
    assert [c.name for c in val.cameras] == ["p000000_v01", "p000008_v00", "p000008_v01"]
    assert len(train) == 15
    assert train.view_split == val.view_split
    assert {c.name.split("_")[0] for c in val.cameras}.isdisjoint({c.name.split("_")[0] for c in train.cameras})


@pytest.mark.parametrize("missing", ["index", "mask", "all-sidecars"])
def test_declared_sphere_cannot_fall_back_to_image_split(tmp_path: Path, missing: str) -> None:
    cap = tmp_path / "capture"
    posed_export(cap)
    if missing != "mask":
        (cap / "views.json").unlink()
    if missing != "index":
        for path in (cap / "frames/masks").iterdir():
            path.unlink()
        (cap / "frames/masks").rmdir()
    with pytest.raises(ValueError, match=r"views\.json|masks"):
        ColmapDataset(cap / "cameras.json", cap / "frames/images", "val")


def test_reject_planted_overlap() -> None:
    index = ordered_index()
    with pytest.raises(ValueError, match="overlap"):
        views.validate_split(index, ["p000003_v00.jpg"], ["p000003_v01.jpg"])


@pytest.mark.parametrize(
    "corruption", ["source", "parent", "missing", "unknown", "duplicate", "no-val", "no-train", "stride"]
)
def test_bad_split_is_rejected(corruption: str) -> None:
    index = ordered_index()
    selection = list(index.frames)
    if corruption == "source":
        index.panoramas[2] = index.panoramas[1]
    elif corruption == "parent":
        index.frames["p000000_v00.jpg"] = index.frames["p000001_v00.jpg"]
    elif corruption == "missing":
        index.frames.pop(selection[2])
    elif corruption == "unknown":
        selection[-1] = "p000121_v00.jpg"
    elif corruption == "duplicate":
        selection[1] = selection[0]
    elif corruption == "no-val":
        selection = selection[12:36]
    elif corruption == "no-train":
        selection = selection[:12]
    with pytest.raises(ValueError):
        views.split_views(index, 0 if corruption == "stride" else 8, registered=selection)


def test_count_masked_parent_and_keep_original_phase() -> None:
    index = ordered_index()
    index.panoramas[0] = views.Panorama(frame_index=0, status="masked")
    for name in list(index.frames)[:12]:
        index.frames.pop(name)
        index.skipped[name] = views.Skipped(reason="masked", masked_frac=1.0)
    split = views.split_views(index, 8)
    assert len(split.val_groups) == 14 and split.val[0] == "p000008_v00.jpg"
    assert split.sampled == 120 and split.skipped == 12
    assert len(split.train_groups) == 105 and split.train[0] == "p000001_v00.jpg"


def test_split_digest_tracks_identity_and_selected_files() -> None:
    index = ordered_index()
    split = views.split_views(index, 8)
    assert len(split.digest) == 64
    changed = index.model_copy(update={"source": index.source.model_copy(update={"export_sha256": "2" * 64})})
    assert not (split.train_groups & views.split_views(changed, 8).train_groups)
    assert views.split_views(changed, 8).digest != split.digest
    assert views.split_views(index, 9).digest != split.digest
    subset = list(index.frames)[1:]
    assert views.split_views(index, 8, registered=subset).digest != split.digest
    assert views.split_views(index, 8, registered=subset) == views.split_views(index, 8, registered=reversed(subset))
    index.frames[subset[0]] = index.frames[subset[0]].model_copy(update={"mask_sha256": "5" * 64})
    assert views.split_views(index, 8).digest != split.digest


@pytest.mark.parametrize("problem", ["duplicate", "unmapped", "size"])
def test_reject_ambiguous_cameras(tmp_path: Path, problem: str) -> None:
    cap = tmp_path / "capture"
    posed_export(cap)
    cams = load_cameras(cap / "cameras.json")
    if problem == "duplicate":
        cams.append(cams[0])
    elif problem == "unmapped":
        cams[0] = replace(cams[0], name="p000999_v00")
    else:
        cams[0] = cams[0].resized(0.5)
    with pytest.raises(ValueError):
        ColmapDataset(cap / "cameras.json", cap / "frames/images", "val", cameras=cams)


def test_reconstruction_records_and_checks_source_split(tmp_path: Path) -> None:
    from world2 import stages
    from world2.common.budget import TimeBudget
    from world2.common.paths import Workspace

    ws = Workspace(tmp_path)
    cap = ws.stage_dir("capture", "sphere")
    posed_export(cap)
    cfg = {"max_steps": 2, "backend": "cpu", "renderer": "cpu", "val_every": 2, "max_val_views": 20, "sh_degree": 0}
    metrics = stages.run("recon", "sphere", cfg, ws, TimeBudget.unlimited())
    rec = ws.stage_dir("recon", "sphere")
    assert metrics["n_views"] == 6
    expected = [f"p{s:06d}_v{v:02d}" for s in (0, 2, 4) for v in range(2)]
    assert [row["view"] for row in metrics["per_view"]] == expected
    evidence = load_json(rec / "manifest.json")["view_split"]
    assert evidence["val"] == [name + ".jpg" for name in expected]
    assert evidence["val_every"] == 2 and evidence["sampled"] == 5 and evidence["skipped"] == 0
    assert len(evidence["digest"]) == 64 and evidence["digest"] == load_json(rec / "run/state.json")["split_sha256"]
    same = stages.run("recon", "sphere", cfg, ws, TimeBudget.unlimited())
    assert metrics["psnr"] == same["psnr"]
    for key, change in [("val_every", 3), ("max_image_side", 24)]:
        with pytest.raises(ValueError, match=r"split|inputs"):
            stages.run("recon", "sphere", {**cfg, key: change}, ws, TimeBudget.unlimited())
    cams = load_cameras(cap / "cameras.json")
    save_cameras(cap / "cameras.json", cams[:-1])
    with pytest.raises(ValueError, match=r"split|inputs"):
        stages.run("recon", "sphere", cfg, ws, TimeBudget.unlimited())


def test_cannot_score_training_views_or_wrong_model(tmp_path: Path) -> None:
    from world2.recon.dataset import reconstruction_sets
    from world2.recon.eval import evaluate_nvs
    from world2.recon.init import init_random
    from world2.render.backend import CpuSplatRenderer

    cap = tmp_path / "capture"
    posed_export(cap)
    train, val = reconstruction_sets(cap)
    model = init_random(train.centre(), train.scene_scale(), n=12, sh_degree=0)
    model.meta.update(train.checkpoint_meta)
    renderer = CpuSplatRenderer()
    assert evaluate_nvs(model, val, renderer)["n_views"] == 2
    with pytest.raises(ValueError, match="held-out"):
        evaluate_nvs(model, train, renderer)
    model.meta["split_sha256"] = "1" * 64
    with pytest.raises(ValueError, match="split"):
        evaluate_nvs(model, val, renderer)
    model.meta.clear()
    with pytest.raises(ValueError, match="split"):
        evaluate_nvs(model, val, renderer)


def test_relocalization_checks_the_producing_schedule(tmp_path: Path) -> None:
    from world2 import stages
    from world2.common.budget import TimeBudget
    from world2.common.io import save_json
    from world2.common.paths import Workspace

    ws = Workspace(tmp_path)
    cap = ws.stage_dir("capture", "sphere")
    posed_export(cap)
    manifest = ws.stage_dir("recon", "sphere") / "manifest.json"
    save_json(ws.stage_dir("proxy", "sphere") / "manifest.json", {"status": "done"})
    ds = ColmapDataset(cap / "cameras.json", cap / "frames/images", "val", val_every=2)
    record = {"config": {"val_every": 2}, "status": "done", "view_split": ds.split_record}
    ds.require_reconstruction(record)
    record["config"]["val_every"] = 3
    save_json(manifest, record)
    with pytest.raises(ValueError, match="split"):
        stages.run("reloc_real", "sphere", {}, ws, TimeBudget.unlimited())


@pytest.mark.slow
def test_process_restart_with_panorama_split(tmp_path: Path) -> None:
    from world2.eval.recon_resume import validate_resume

    cap = tmp_path / "capture"
    index = posed_export(cap)
    result = validate_resume(cap, tmp_path / "audit", steps=4, interrupt_at=2, backend="cpu")
    assert result["view_split"]["digest"] == views.split_views(index, 8).digest
    assert result["view_split"]["val"] == ["p000000_v00.jpg", "p000000_v01.jpg"]
    assert result["gate_ok"] and result["psnr_delta_db"] < 0.001
