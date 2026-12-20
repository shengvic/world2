"""S6-A6. Poison the excluded part of a real cut view, including after preprocessing."""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from s6_inputs import posed_export

from world2.capture import panorama
from world2.capture.panorama import MaskSettings
from world2.common.io import read_image
from world2.recon import losses
from world2.recon.dataset import reconstruction_sets
from world2.recon.eval import evaluate_nvs
from world2.recon.init import init_random
from world2.recon.train import ReconConfig, train_cpu
from world2.render.backend import CpuSplatRenderer


def test_mask_policy() -> None:
    sector = (179.0, 40.0)
    for orientation in ({}, {"yaw_stable": False}, {"yaw_stable": "yes"}):
        with pytest.raises(ValueError, match="yaw_stable"):
            MaskSettings(operator_yaw_deg=sector, **orientation)
    mask = MaskSettings(operator_yaw_deg=sector, yaw_stable=True)
    assert mask.nadir_deg == 35 and mask.skip_view_above == 0.5
    assert "yaw_stable" not in MaskSettings().model_dump()  # keep v1 cone-only files readable
    rays = np.array([[[0, 0, 1], [0, 1, 0], [0, -1, 0], [-0.1, 0, -1], [0.1, 0, -1], [1, 0, 0]]])
    valid = panorama.valid_pixels(rays, mask)
    assert valid.dtype == np.bool_
    np.testing.assert_array_equal(valid, [[True, False, True, False, False, True]])
    for bad in (np.zeros((2, 3)), np.ones((3, 2)), np.array([[1, np.nan, 0]])):
        with pytest.raises(ValueError, match="rays"):
            panorama.valid_pixels(bad, mask)


def test_invalid_pixels_invariant() -> None:
    valid = torch.ones((25, 25), dtype=torch.bool)
    valid[12, 12] = False
    expected = valid.clone()
    expected[7:18, 7:18] = False
    assert torch.equal(losses.ssim_support(valid), expected)
    rng = torch.Generator().manual_seed(23)
    a, b = torch.rand((2, 25, 25, 3), generator=rng)
    reference = None
    for fill in (0.0, 1.0, float("nan")):
        x, y = a.clone(), b.clone()
        x[~valid], y[~valid] = fill, -fill
        x.requires_grad_()
        y.requires_grad_()
        loss = losses.photometric_loss(x, y, valid=valid)
        gradients = torch.autograd.grad(loss, (x, y))
        for grad in gradients:
            assert torch.isfinite(grad).all() and grad[valid].abs().sum() > 0
            assert not grad[~valid].any()
        psnr = losses.psnr(x.detach(), y.detach(), valid=valid)
        assert psnr == pytest.approx(-10 * math.log10(float(((a[valid] - b[valid]) ** 2).mean())))
        scores = (loss.item(), psnr, losses.ssim(x, y, valid=valid).item())
        if reference is None:
            reference = scores, gradients
        assert scores == reference[0]
        for g, h in zip(gradients, reference[1], strict=True):
            assert torch.equal(g, h)
    all_valid = torch.ones_like(valid)
    for fn in (losses.ssim, losses.photometric_loss, losses.psnr):
        assert float(fn(a, b, valid=all_valid)) == pytest.approx(float(fn(a, b)))
        for bad in (torch.zeros_like(valid), valid.byte(), valid.T[:1], valid[..., None]):
            with pytest.raises(ValueError, match=r"valid|support"):
                fn(a, b, valid=bad)
    isolated = ~valid
    assert losses.photometric_loss(a, b, 0, valid=isolated).item() == pytest.approx(
        float((a[isolated] - b[isolated]).abs().mean())
    )
    with pytest.raises(ValueError, match="SSIM"):
        losses.ssim(a, b, valid=isolated)


def _valid(root: Path, name: str) -> torch.Tensor:
    return torch.from_numpy(cv2.imread(str(root / "frames/masks" / (name + ".png")), cv2.IMREAD_UNCHANGED) == 255)


def test_cpu_training_and_held_out_scores_ignore_poison(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cap = tmp_path / "capture"
    posed_export(cap)
    train, val = reconstruction_sets(cap)
    init = init_random(train.centre(), train.scene_scale(), n=30, sh_degree=0)
    cfg = ReconConfig(max_steps=3, sh_degree=0, backend="cpu")
    clean = train_cpu(cfg, train, init, tmp_path / "clean")
    renderer = CpuSplatRenderer()
    metrics = evaluate_nvs(clean, val, renderer)
    total = 0
    for ds in (train, val):
        for item in ds:
            valid = _valid(cap, item.camera.name)
            assert valid.any() and (~valid).any()
            item.image[~valid] = 1.0
            if ds is val:
                total += int(valid.sum())
    changed = train_cpu(cfg, train, init, tmp_path / "changed")
    scores = evaluate_nvs(changed, val, renderer)
    assert scores["psnr"] == metrics["psnr"] and scores["ssim"] == metrics["ssim"]
    for key, tensor in clean.tensors().items():
        assert torch.equal(changed.tensors()[key], tensor), key
    monkeypatch.setattr("world2.recon.eval._lpips_fn", lambda: pytest.fail("LPIPS has no masked protocol"))
    reported = evaluate_nvs(changed, val, renderer, tmp_path / "preview", use_lpips=True)
    assert reported["n_valid_pixels"] == total == sum(v["n_valid_pixels"] for v in reported["per_view"])
    assert 0 < reported["n_ssim_pixels"] < total and "lpips" not in reported
    assert "lpips" in reported["unavailable"]
    for row in reported["per_view"]:
        valid = _valid(cap, row["view"])
        assert row["n_ssim_pixels"] == int(losses.ssim_support(valid).sum())
        for suffix in ("target", "render"):
            preview = read_image(tmp_path / "preview" / f"{row['view']}_{suffix}.png")
            assert not preview[~valid.numpy()].any()
    with pytest.raises(ValueError, match=r"support|held-out"):
        evaluate_nvs(changed, val, renderer, max_views=0)


@pytest.mark.parametrize("side", [32, 16, 23])
def test_masked_resize_keeps_only_uncontaminated_footprints(tmp_path: Path, side: int) -> None:
    cap = tmp_path / "capture"
    posed_export(cap)
    train, val = reconstruction_sets(cap, max_image_side=side)
    assert train.split_record["mask_policy"] == val.split_record["mask_policy"]
    for ds in (train, val):
        for item in ds:
            name = item.camera.name
            raw = read_image(cap / "frames/images" / (name + ".jpg"))
            valid = _valid(cap, name).numpy()
            assert item.valid is not None and item.valid.dtype == torch.bool
            # Independent reference: a destination pixel covers every intersecting source square.
            expected = np.ones((side, side), dtype=bool)
            for y, x in np.ndindex(side, side):
                ys = slice(y * 32 // side, math.ceil((y + 1) * 32 / side))
                xs = slice(x * 32 // side, math.ceil((x + 1) * 32 / side))
                expected[y, x] = valid[ys, xs].all()
            assert expected.any() and (~expected).any()
            np.testing.assert_array_equal(item.valid.numpy(), expected)
            assert not item.image[~item.valid].any()
            resized = cv2.resize(raw, (side, side), interpolation=cv2.INTER_AREA)
            np.testing.assert_allclose(item.image.numpy()[expected], resized[expected], atol=1e-6)


def test_mask_required_even_at_lazy_load(tmp_path: Path) -> None:
    cap = tmp_path / "capture"
    posed_export(cap)
    train, _ = reconstruction_sets(cap)
    path = cap / "frames/masks" / (train.cameras[0].name + ".png")
    path.unlink()
    with pytest.raises(ValueError, match=r"mask|digest"):
        train[0]
    with pytest.raises(ValueError, match="mask"):
        reconstruction_sets(cap)


@pytest.mark.slow
def test_colmap_reads_per_frame_masks_and_clean_rgb(tmp_path: Path) -> None:
    """Real CPU SIFT. Stop at mapping, which requires the Sprint 3 rig."""
    from child_process import run_in_child

    cap = tmp_path / "capture"
    index = posed_export(cap, count=2, size=256)
    result = run_in_child(
        """
        def main(root):
            from pathlib import Path
            import sqlite3
            import cv2
            import numpy as np
            import pycolmap
            from world2.capture.colmap import ColmapNoModel, run_colmap

            root = Path(root)
            frames = root / 'frames'
            output = root / 'colmap'
            seen = {}
            def mapping(db, folder, sparse, options):
                for image in Path(folder).glob('*.jpg'):
                    valid = cv2.imread(str(frames / 'masks' / (image.stem + '.png')), 0) != 0
                    rgb = cv2.imread(str(image))
                    expected = cv2.imread(str(frames / 'images' / image.name))
                    assert np.array_equal(rgb[valid], expected[valid])
                    seen[image.name] = int(np.count_nonzero(rgb[~valid]))
                return {}
            pycolmap.match_exhaustive = lambda db: None
            pycolmap.incremental_mapping = mapping
            try:
                run_colmap(frames / 'images', output, camera_model='PINHOLE')
            except ColmapNoModel:
                pass
            illegal = count = 0
            with sqlite3.connect(output / 'database.db') as conn:
                sql = 'select name,rows,cols,data from images join keypoints using(image_id)'
                for name, n, cols, data in conn.execute(sql):
                    valid = cv2.imread(str(frames / 'masks' / Path(name).with_suffix('.png')), 0)
                    points = np.frombuffer(data or b'', dtype=np.float32).reshape(n, cols)
                    x, y = points[:, :2].astype(int).T
                    illegal += int((valid[y, x] == 0).sum())
                    count += n
            return seen, count, illegal
        """,
        str(cap),
    )
    seen, total, illegal = result
    assert total > 0 and illegal == 0
    assert seen == dict.fromkeys(index.frames, 0)
    assert any(read_image(p)[~_valid(cap, p.stem).numpy()].any() for p in (cap / "frames/images").glob("*.jpg"))


def test_segment_masks_before_and_after_and_roundtrips(tmp_path: Path) -> None:
    from world2.proxy.segment import SyntheticSegmenter, load_masks, save_masks

    valid = np.ones((16, 16), dtype=bool)
    valid[8:] = False
    labels = np.where(valid, 4, 11)
    labels[:2] = -1
    image = np.ones((16, 16, 3), np.uint8)
    seg = SyntheticSegmenter({"v": labels}, {4: "desk", 11: "excluded"}, shuffle=True)
    view = seg.segment(image, "v", valid=valid)
    assert view.names == {0: "desk"} and view.scores == {0: 1.0}
    assert (view.labels[~valid] == -1).all()
    save_masks(tmp_path / "masks.npz", [view])
    (loaded,) = load_masks(tmp_path / "masks.npz")
    np.testing.assert_array_equal(loaded.valid, valid)
    np.testing.assert_array_equal(loaded.labels, view.labels)
    assert loaded.names == view.names
    for bad in (valid.astype(int), valid[:1], valid & False):
        with pytest.raises(ValueError, match="valid"):
            seg.segment(image, "v", valid=bad)


def test_exclusions_cast_no_votes_and_do_not_occlude_neighbours() -> None:
    from world2.common.camera import Camera
    from world2.proxy.lift import lift_masks
    from world2.proxy.segment import ViewMasks
    from world2.recon.gaussians import GaussianSet

    cams = [Camera(str(i), 16, 16, 8, 8, 8, 8, np.eye(3), np.zeros(3)) for i in range(3)]
    xyz = np.array([[0.01, 0, 1], [0.28, 0, 2]])  # project to 8 and 9 at row 8
    gs = GaussianSet.from_points(xyz, np.ones_like(xyz))
    valid = np.ones((16, 16), dtype=bool)
    valid[8, 8] = False
    bg = np.full((16, 16), -1, dtype=np.int16)
    views = [ViewMasks("0", np.zeros_like(bg), valid=valid)]
    valid_bg = valid.copy()
    valid_bg[8, 9] = False
    views.extend(ViewMasks(str(i), bg, valid=valid_bg) for i in (1, 2))
    for depths in (None, {c.name: np.full_like(bg, 3.0) for c in cams}):
        result = lift_masks(gs, views, cams, depths, min_views=1, min_gaussians=1, grow_rounds=0)
        assert result.object_ids.tolist() == [-1, 0]


def test_box_iou_ignores_unobserved_area() -> None:
    from world2.common.camera import Camera
    from world2.proxy.refine import GeometricRefiner, _view_ious, box_silhouette
    from world2.proxy.segment import ViewMasks

    cam = Camera.look_at("v", [0, -4, 1], [0, 0, 1], 48, 48)
    size, centre = np.ones(3), np.array([0, 0, 1])
    sil = box_silhouette(cam, size, centre, 0)
    valid = np.indices(sil.shape)[1] < 24
    labels = np.where(sil & valid, 0, -1)
    view = ViewMasks("v", labels, valid=valid)
    targets = GeometricRefiner()._targets([("v", 0)], {"v": view})
    assert _view_ious(size, centre, 0, targets, {"v": cam}) == [1.0]


def test_sam_clears_input_and_filters_using_supported_area() -> None:
    from world2.proxy.segment import Sam2Segmenter

    valid = np.indices((16, 16))[1] < 8
    image = np.full((16, 16, 3), 122, dtype=np.uint8)
    original = image.copy()

    class Generator:
        def generate(self, rgb: np.ndarray) -> list[dict[str, object]]:
            assert not rgb[~valid].any() and (rgb[valid] == 122).all()
            fringe = ~valid.copy()
            fringe[:, 7] = True
            return [
                {"segmentation": fringe, "area": int(fringe.sum()), "predicted_iou": 0.9},
                {"segmentation": valid, "area": int(valid.sum()), "predicted_iou": 0.85},
            ]

    seg = Sam2Segmenter(min_area_frac=0.25, device="cpu")
    seg._gen = Generator()
    vm = seg.segment(image, "v", valid=valid)
    assert vm.segment_ids() == [0] and vm.scores == {0: 0.85}
    assert not vm.labels[valid].any() and (vm.labels[~valid] == -1).all()
    np.testing.assert_array_equal(vm.valid, valid)
    np.testing.assert_array_equal(image, original)


@pytest.mark.slow
@pytest.mark.parametrize("side", [32, 23])
def test_proxy_naming_and_relocalization_follow_the_reconstruction(tmp_path: Path, side: int) -> None:
    from world2 import stages
    from world2.common.budget import TimeBudget
    from world2.common.io import load_json, save_npz
    from world2.common.paths import Workspace
    from world2.proxy.segment import ViewMasks, load_masks, save_masks

    ws = Workspace(tmp_path)
    cap = ws.stage_dir("capture", "sphere")
    index = posed_export(cap)
    train, val = reconstruction_sets(cap, val_every=3, max_image_side=side)
    labels = {
        Path(name).stem: np.where(_valid(cap, Path(name).stem).numpy(), 3, 11).astype(np.int16) for name in index.frames
    }
    save_npz(cap / "gt/masks.npz", **labels)
    budget = TimeBudget.unlimited()
    cfg = {"max_steps": 1, "renderer": "cpu", "backend": "cpu", "sh_degree": 0, "val_every": 3, "max_image_side": side}
    stages.run("recon", "sphere", cfg, ws, budget)
    prox = ws.stage_dir("proxy", "sphere")
    # A stale unmasked segmentation from the same filenames may not be used.
    save_masks(prox / "masks.npz", [ViewMasks(n, np.zeros_like(a)) for n, a in labels.items()])
    proxy_cfg = {"align": "none", "renderer": "cpu", "segmenter": "synthetic", "n_render_views": 1}
    stats = stages.run("proxy", "sphere", proxy_cfg, ws, budget)
    assert stats["n_views_used"] == len(train) < len(index.frames)
    assert load_json(prox / "manifest.json")["view_split"] == train.split_record
    views = load_masks(prox / "masks.npz")
    assert [v.name for v in views] == [c.name for c in train.cameras]
    for v, item in zip(views, train, strict=True):
        assert v.labels.shape == (side, side)
        np.testing.assert_array_equal(v.valid, item.valid.numpy())
        assert v.segment_ids() == [0]
        assert (v.labels[~v.valid] == -1).all()
    photo = read_image(prox / "renders" / f"{views[0].name}_photo.png")
    assert not photo[~views[0].valid].any() and photo[views[0].valid].any()
    naming = {"scorer": "colour"}
    assert stages.run("name_objects", "sphere", naming, ws, budget)["n_views"] == len(train)
    save_masks(prox / "masks.npz", [ViewMasks(v.name, v.labels) for v in views])
    with pytest.raises(ValueError, match=r"valid|mask"):
        stages.run("name_objects", "sphere", naming, ws, budget)
    config = {"renderer": "cpu", "min_frames": 1, "max_frames": 1, "search": "sift_depth"}
    stages.run("reloc_real", "sphere", config, ws, budget)
    file = ws.stage_dir("reloc_real", "sphere") / "real-reloc.json"
    result = load_json(file)
    assert result["n_held_out"] == len(val)
    (name,) = result["frames"]
    assert name in {c.name for c in val.cameras}
    assert result["valid_pixels"] == {name: next(int(x.valid.sum()) for x in val if x.camera.name == name)}


def test_object_crops_cannot_fall_back_to_an_excluded_projection() -> None:
    from world2.common.camera import Camera
    from world2.proxy.naming import object_crops
    from world2.proxy.program import BoxShape, SceneObject, SceneProgram
    from world2.proxy.segment import ViewMasks

    obj = SceneObject(id=3, name="desk", cls="desk", shape=BoxShape(size=[1, 1, 1]))
    cam = Camera("v", 32, 32, 16, 16, 16, 16, np.eye(3), np.zeros(3))
    valid = np.indices((32, 32))[1] < 16
    vm = ViewMasks("v", np.full((32, 32), -1, np.int16), valid=valid)
    means = np.repeat([[0.1, 0, 1]], 16, axis=0)
    rgb = np.ones((32, 32, 3), np.float32)
    args = (SceneProgram(objects=[obj]), means, np.full(16, 3), [vm], [cam], {"v": rgb})
    assert not object_crops(*args)[3].crops
    means[:, 0] *= -1
    (crop,) = object_crops(*args)[3].crops
    assert crop.any() and not crop[:, -1].any()


def test_localization_scores_features_and_gain_use_only_valid_pixels() -> None:
    from world2.eval.depth_matches import DepthSearch, features
    from world2.eval.relocalize import RelocConfig, relocalize
    from world2.eval.relocalize_real import fit_gain_offset

    rng = np.random.default_rng(314)
    rgb = rng.random((160, 160, 3), dtype=np.float32)
    valid = np.indices(rgb.shape[:2])[1] < 79
    target = rgb * 0.8 + 0.1
    baseline = features(rgb, DepthSearch(), valid=valid)
    assert baseline is not None and np.all(np.rint(baseline.uv[:, 0]) < 79)
    rgb[~valid] = np.nan
    target[~valid] = np.inf
    corrected = fit_gain_offset(rgb, target, valid=valid)
    np.testing.assert_allclose(corrected[valid], target[valid], atol=1e-6)
    assert not corrected[~valid].any()
    poisoned = features(rgb, DepthSearch(), valid=valid)
    assert poisoned is not None
    np.testing.assert_array_equal(poisoned.uv, baseline.uv)
    np.testing.assert_array_equal(poisoned.descriptors, baseline.descriptors)
    obs = np.zeros_like(rgb)
    obs[:, 78:] = 1.0  # sample 78 is valid but shares its pooling block with excluded sample 79
    cfg = RelocConfig(steps=1, downsample=2)
    _, rec = relocalize(obs, np.zeros(3), lambda p: np.zeros_like(obs), cfg, valid=valid)
    assert rec["score_est"] == 0 and rec["n_valid_pixels"] == 39 * 80
    with pytest.raises(ValueError, match=r"valid|support"):
        relocalize(obs, np.zeros(3), lambda p: obs, cfg, valid=valid & False)


@pytest.mark.parametrize(
    "settings",
    [
        {"mask": {"nadir_deg": 5}},
        {"mask": {"operator_yaw_deg": [0, 90], "yaw_stable": False}},
        {"views": {"size": 32, "rings": [{"pitch_deg": 45, "count": 2}]}},
    ],
)
def test_stale_capture_instructions_do_not_reuse_old_masks(tmp_path: Path, settings: dict[str, object]) -> None:
    from world2.common.io import load_json, save_json

    cap = tmp_path / "capture"
    posed_export(cap)
    record = load_json(cap / "manifest.json")
    record["config"]["source"].update(settings)
    save_json(cap / "manifest.json", record)
    with pytest.raises(ValueError, match=r"mask|yaw_stable|layout"):
        reconstruction_sets(cap)


def test_flat_fitting_keeps_existing_image_names(tmp_path: Path) -> None:
    from world2.common.camera import Camera, save_cameras
    from world2.common.io import write_image
    from world2.recon.dataset import ColmapDataset, fitting_photos

    cam = Camera.look_at("view", [0, 0, 0], [0, 1, 0], 16, 16)
    save_cameras(tmp_path / "cameras.json", [cam])
    write_image(tmp_path / "frames/images/view.tif", np.ones((16, 16, 3), np.uint8) * 143)
    photos = fitting_photos(tmp_path, None, {})
    _, image, valid = photos.photo(cam, 8)
    assert valid is None and image.shape == (8, 8, 3)
    write_image(tmp_path / "frames/images/view.png", np.zeros((16, 16, 3), np.uint8))
    all_views = ColmapDataset(tmp_path / "cameras.json", tmp_path / "frames/images", "all", downscale=0.5)
    assert all_views[0].image.shape == (8, 8, 3) and not all_views[0].image.any()
