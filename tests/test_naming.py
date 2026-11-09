"""Object naming (ADR-015) on CPU: mask crops from the SimRoom views, the colour-lookup stand-in
scorer recovers the known classes, the decision rule keeps object_<id> below the thresholds, the
name_objects stage runs on a proxy output and the kernel renders as a CPU kernel."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from world2.common.budget import TimeBudget
from world2.common.io import load_json
from world2.common.paths import Workspace
from world2.proxy.naming import (
    VOCABULARY,
    ColourLookupScorer,
    class_probabilities,
    name_objects,
    naming_summary,
    object_crops,
    prompts_for,
    write_crop_sheet,
)

SIM_VOCAB = {
    "bed": ["bed"],
    "desk": ["desk"],
    "chair": ["chair"],
    "cabinet": ["cabinet"],
    "table": ["table"],
    "sofa": ["sofa"],
    "trash_bin": ["trash bin"],
    "box": ["cardboard box"],
    "other": ["object"],
}


def _sim_colours(room) -> dict[str, tuple[float, float, float]]:  # type: ignore[no-untyped-def]
    nouns = {"trash_bin": "trash bin", "box": "cardboard box"}
    return {nouns.get(o.cls, o.cls): tuple(o.color) for o in room.program.objects}


def test_crops_and_colour_naming_on_simroom(rendered, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    room = rendered.room
    # the proxy stage's situation: boxes without names
    anon = room.program.copy_with(
        objects=[
            o.model_copy(update={"cls": "object", "name": f"object_{o.id}", "cls_source": "prior"})
            for o in room.program.objects
        ]
    )
    means = room.gaussians.means.numpy()
    ids = room.gaussians.object_ids.numpy()
    images = {c.name: rgb for c, rgb in zip(room.cameras, rendered.rgbs, strict=True)}
    crops = object_crops(anon, means, ids, rendered.views, room.cameras, images, n_views=4, margin=0.05)
    assert set(crops) == {o.id for o in anon.objects}
    for oc in crops.values():
        assert 1 <= len(oc.crops) <= 4 and all(c.dtype == np.uint8 and c.ndim == 3 for c in oc.crops)
        assert oc.areas == sorted(oc.areas, reverse=True) and not oc.fallback
    scorer = ColourLookupScorer(_sim_colours(room))
    named, rows = name_objects(anon, crops, scorer, vocab=SIM_VOCAB, min_confidence=0.3, min_agreement=0.5)
    truth = {o.id: o.cls for o in room.program.objects}
    correct = sum(1 for o in named.objects if o.cls == truth[o.id])
    assert correct >= 6, [(o.id, o.cls, truth[o.id]) for o in named.objects]
    for o in named.objects:
        if o.cls != "object":
            assert o.name == f"{o.cls}_{o.id}" and o.cls_source == "clip" and o.cls_confidence is not None
    summary = naming_summary(rows)
    assert summary["n_named"] == sum(1 for o in named.objects if o.cls != "object") >= 6
    assert set(summary["classes"]) <= set(SIM_VOCAB) and rows[0]["top3"][0][0] == named.objects[0].cls
    sheet = write_crop_sheet(tmp_path / "sheet.png", crops, rows, tile=32, max_views=4)
    img = __import__("imageio.v3", fromlist=["imread"]).imread(sheet)
    assert img.shape == (len(crops) * 32, (3 + 4) * 32, 3)
    # Mundo export carries the names; the physics was not touched
    geo = named.to_mundo_geometry()
    assert {g["category"] for g in geo if g["layer"] == "objects"} == {o.cls for o in named.objects}
    assert [o.mass for o in named.objects] == [o.mass for o in anon.objects]
    # thresholds: an impossible confidence keeps every object_<id>; "other" never names
    kept, rows2 = name_objects(anon, crops, scorer, vocab=SIM_VOCAB, min_confidence=1.01)
    assert all(o.cls == "object" for o in kept.objects) and all(not r["named"] for r in rows2)
    only_other = name_objects(anon, crops, scorer, vocab={"other": ["bed", "desk", "sofa"]}, min_confidence=0.0)[0]
    assert all(o.cls == "object" for o in only_other.objects)


def test_crops_follow_masks_at_another_image_size(rendered) -> None:  # type: ignore[no-untyped-def]
    """Masks made at a smaller image cap than the frames (garden): projections are rescaled to
    the label map and the boxes back to the image, so the crops land on the same pixels."""
    import cv2

    room = rendered.room
    means, ids = room.gaussians.means.numpy(), room.gaussians.object_ids.numpy()
    images = {c.name: rgb for c, rgb in zip(room.cameras, rendered.rgbs, strict=True)}
    ref = object_crops(room.program, means, ids, rendered.views, room.cameras, images, n_views=2, margin=0.05)
    small = [
        type(v)(
            v.name,
            cv2.resize(v.labels, (v.labels.shape[1] // 2, v.labels.shape[0] // 2), interpolation=cv2.INTER_NEAREST),
        )
        for v in rendered.views
    ]
    got = object_crops(room.program, means, ids, small, room.cameras, images, n_views=2, margin=0.05)
    for oid, oc in ref.items():
        assert got[oid].views == oc.views or len(got[oid].crops) == len(oc.crops)
        for a, b in zip(got[oid].crops, oc.crops, strict=True):
            # mask-edge quantisation at half size moves a box edge by ≤ 2 label px = 4 image px per side
            assert abs(a.shape[0] - b.shape[0]) <= 8 and abs(a.shape[1] - b.shape[1]) <= 8
    from types import SimpleNamespace

    import torch

    from world2.proxy.naming import clip_features

    t = torch.ones(2, 3)
    assert clip_features(t) is t and clip_features(SimpleNamespace(pooler_output=t)) is t and clip_features((t,)) is t


def test_class_probabilities_and_vocabulary() -> None:
    prompts, classes = prompts_for({"a": ["x", "y"], "b": ["z"]}, ("p {}", "q {}"))
    assert prompts == ["p x", "q x", "p y", "q y", "p z", "q z"] and classes == ["a"] * 4 + ["b"] * 2
    logits = np.array([[5.0, 5.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 9.0, 0.0]])
    cls, p = class_probabilities(logits, classes)
    assert cls == ["a", "b"] and p.shape == (2, 2) and np.allclose(p.sum(1), 1.0)
    assert p[0, 0] > 0.95 and p[1, 1] > 0.95
    assert "other" in VOCABULARY and {"sofa", "table", "tree", "bench"} <= set(VOCABULARY)
    full, full_cls = prompts_for(VOCABULARY)
    assert len(full) == len(full_cls) and len(set(full_cls)) == len(VOCABULARY)


def test_name_objects_stage_and_kernel(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from world2 import stages
    from world2.capture.synthetic import SIMROOM_OBJECTS
    from world2.kaggle.cli import render_kernel

    ws = Workspace(tmp_path / "ws")
    stages.run(
        "capture",
        "simroom",
        {
            "source": {"kind": "simroom", "spacing": 0.25, "image_w": 64, "image_h": 48, "n_ring": 8, "n_corner": 0},
            "renderer": "cpu",
        },
        ws,
        TimeBudget.unlimited(),
    )
    stages.run(
        "recon",
        "simroom",
        {"backend": "cpu", "max_steps": 5, "checkpoint_every": 5, "init": "gt", "sh_degree": 0, "max_val_views": 1},
        ws,
        TimeBudget.unlimited(),
    )
    prox = stages.run(
        "proxy",
        "simroom",
        {"segmenter": "synthetic", "refine": False, "n_render_views": 1, "renderer": "cpu"},
        ws,
        TimeBudget.unlimited(),
    )
    assert prox["n_objects"] >= 3 and "naming" not in prox
    colours = {
        {"trash_bin": "trash bin", "box": "cardboard box"}.get(cls, cls): list(col)
        for _n, cls, _s, _xy, _yaw, _m, col, _mass in SIMROOM_OBJECTS
    }
    cfg = {"scorer": "colour", "colours": colours, "vocabulary": SIM_VOCAB, "n_views": 3, "min_confidence": 0.3}
    m = stages.run("name_objects", "simroom", cfg, ws, TimeBudget.unlimited())
    out = ws.stage_dir("name_objects", "simroom")
    assert m["status"] == "ok" and m["n_objects"] == prox["n_objects"] and m["n_named"] >= 1 and m["n_views"] == 8
    assert m["program_sha"] != m["source_program_sha"] and m["scorer"] == "colour-lookup"
    assert (out / "naming_sheet.png").exists() and len(load_json(out / "naming.json")) == prox["n_objects"]
    from world2.proxy.program import SceneProgram

    named = SceneProgram.load(out / "scene_program.json")
    assert sum(o.cls_source == "clip" for o in named.objects) == m["n_named"]
    geo = load_json(out / "geometry.json")
    assert {g["category"] for g in geo if g["layer"] == "objects"} == {o.cls for o in named.objects}
    man = load_json(out / "manifest.json")
    assert man["status"] == "done" and sorted(i["stage"] for i in man["inputs"]) == ["capture", "proxy"]
    # the proxy stage can name in place with the same config block
    prox2 = stages.run(
        "proxy",
        "simroom",
        {
            "segmenter": "synthetic",
            "refine": False,
            "n_render_views": 1,
            "renderer": "cpu",
            "naming": {"enabled": True, **cfg},
        },
        Workspace(tmp_path / "ws"),
        TimeBudget.unlimited(),
    )
    assert prox2["n_named"] >= 1 and prox2["naming"]["status"] == "ok" and "naming_s" in prox2["timings"]
    # no scorer available → skipped, program untouched
    skipped = stages.run(
        "name_objects", "simroom", {"scorer": "auto", "clip_model": "nonexistent/model"}, ws, TimeBudget.unlimited()
    )
    assert skipped["status"].startswith("skipped") and skipped["n_named"] == 0
    # kernel: CPU, transformers only, mounts capture + proxy
    monkeypatch.setenv("WORLD2_KAGGLE_USER", "tester")
    f = render_kernel("name_objects", "mipnerf360_garden", out_root=tmp_path)
    meta = json.loads((f / "kernel-metadata.json").read_text())
    assert meta["enable_gpu"] == "false" and meta["machine_shape"] == ""
    assert meta["kernel_sources"] == [
        "tester/world2-capture-mipnerf360-garden",
        "tester/world2-proxy-mipnerf360-garden",
    ]
    script = (f / "run.py").read_text()
    assert "NEEDS_GPU_STACK = False" in script and "transformers" in script
    compile(script, "run.py", "exec")
    f2 = render_kernel("fetch_models", "simroom", out_root=tmp_path)
    assert "fetch_models" in (f2 / "run.py").read_text()


def test_mask_only_crops_size_prior_and_min_views(rendered) -> None:  # type: ignore[no-untyped-def]
    """Part H fixes for the garden names: mask-only crops grey out everything outside the segment,
    the size prior drops classes a box cannot be, and objects with too few segment views stay unnamed."""
    from world2.proxy.naming import BACKGROUND_GREY, SIZE_PRIORS, grey_outside_mask, size_compatible

    room = rendered.room
    anon = room.program.copy_with(
        objects=[o.model_copy(update={"cls": "object", "name": f"object_{o.id}"}) for o in room.program.objects]
    )
    means, ids = room.gaussians.means.numpy(), room.gaussians.object_ids.numpy()
    images = {c.name: rgb for c, rgb in zip(room.cameras, rendered.rgbs, strict=True)}
    plain = object_crops(anon, means, ids, rendered.views, room.cameras, images, n_views=3, margin=0.3)
    masked = object_crops(anon, means, ids, rendered.views, room.cameras, images, n_views=3, margin=0.3, mask_only=True)
    grey = np.array([BACKGROUND_GREY] * 3, np.uint8)
    n_grey = 0
    for oid, oc in masked.items():
        assert oc.mask_only and oc.n_mask_views == len(oc.crops) and not oc.fallback
        for a, b in zip(oc.crops, plain[oid].crops, strict=True):
            assert a.shape == b.shape
            is_grey = np.all(a == grey, axis=-1)
            n_grey += int(is_grey.sum())
            assert np.array_equal(a[~is_grey], b[~is_grey])  # inside the segment the pixels are untouched
    assert n_grey > 0  # a padded box always holds some background
    m = grey_outside_mask(np.full((4, 6, 3), 200, np.uint8), np.array([[True, False], [False, True]]))
    assert m.shape == (4, 6, 3) and (m[:2, :3] == 200).all() and (m[:2, 3:] == BACKGROUND_GREY).all()
    # the colour stand-in ignores the greyed background, so the masked crops still name the boxes
    scorer = ColourLookupScorer(_sim_colours(room))
    named, rows = name_objects(anon, masked, scorer, vocab=SIM_VOCAB, min_confidence=0.3, min_agreement=0.5)
    truth = {o.id: o.cls for o in room.program.objects}
    assert sum(1 for o in named.objects if o.cls == truth[o.id]) >= 6
    assert all(r["mask_only"] and r["n_mask_views"] == r["n_views"] for r in rows)
    # size prior: a class whose range excludes the box's longest side is dropped from the decision
    assert size_compatible("garden_table", 1.2) and not size_compatible("garden_table", 0.3)
    assert not size_compatible("garden_table", 7.7) and size_compatible("bush", 7.7) and size_compatible("unknown", 9)
    assert SIZE_PRIORS["garden_table"][0] == 0.6 and not size_compatible("garden_table", 0.59)  # vase-sized boxes
    big = {"bed": (10.0, 20.0), "desk": (10.0, 20.0), "sofa": (10.0, 20.0)}  # nothing in SimRoom is that large
    _p, rows2 = name_objects(
        anon, masked, scorer, vocab=SIM_VOCAB, min_confidence=0.0, size_prior=True, size_priors=big
    )
    assert all({"bed", "desk", "sofa"} <= set(r["size_excluded"]) for r in rows2)
    assert not any(r["cls"] in ("bed", "desk", "sofa") for r in rows2 if r["named"])
    assert any(r["named"] for r in rows2)
    # minimum number of segment views
    _p, rows3 = name_objects(anon, masked, scorer, vocab=SIM_VOCAB, min_confidence=0.0, min_views=99)
    assert all(not r["named"] and r["reason"] == "too few mask views" for r in rows3)
    assert naming_summary(rows3)["n_too_few_views"] == len(rows3)


def test_both_crop_mode_averages_padded_and_masked_crops(rendered) -> None:  # type: ignore[no-untyped-def]
    from world2.proxy.naming import _mask_mode

    room = rendered.room
    anon = room.program.copy_with(
        objects=[o.model_copy(update={"cls": "object", "name": f"object_{o.id}"}) for o in room.program.objects]
    )
    means, ids = room.gaussians.means.numpy(), room.gaussians.object_ids.numpy()
    images = {c.name: rgb for c, rgb in zip(room.cameras, rendered.rgbs, strict=True)}
    both = object_crops(anon, means, ids, rendered.views, room.cameras, images, n_views=3, margin=0.3, mask_only="both")
    plain = object_crops(anon, means, ids, rendered.views, room.cameras, images, n_views=3, margin=0.3)
    for oid, oc in both.items():
        assert not oc.mask_only and len(oc.crops_masked) == len(oc.crops) == len(plain[oid].crops)
        assert all(np.array_equal(a, b) for a, b in zip(oc.crops, plain[oid].crops, strict=True))
        assert any(not np.array_equal(a, b) for a, b in zip(oc.crops_masked, oc.crops, strict=True))
    scorer = ColourLookupScorer(_sim_colours(room))
    named, rows = name_objects(anon, both, scorer, vocab=SIM_VOCAB, min_confidence=0.3)
    truth = {o.id: o.cls for o in room.program.objects}
    assert sum(1 for o in named.objects if o.cls == truth[o.id]) >= 5 and all(r["mask_only"] == "both" for r in rows)
    assert _mask_mode("both") == "both" and _mask_mode(True) is True and _mask_mode("false") is False
