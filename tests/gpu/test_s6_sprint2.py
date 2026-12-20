"""Short S6-A5/A6 checks on a CUDA worker. Use supplied synthetic poses, never installation media."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from s6_inputs import posed_export

from world2.capture.views import validate_split
from world2.common.budget import TimeBudget
from world2.common.io import load_npz
from world2.proxy.segment import Sam2Segmenter
from world2.recon.dataset import ColmapDataset, reconstruction_sets
from world2.recon.eval import evaluate_nvs
from world2.recon.gaussians import GaussianSet
from world2.recon.init import init_from_points
from world2.recon.losses import photometric_loss
from world2.recon.train import ReconConfig, train_gsplat
from world2.render.backend import GsplatRenderer

pytestmark = pytest.mark.gpu
Record = Callable[[str, object], None]


def _compare(a: GaussianSet, b: GaussianSet) -> int:
    count = 0
    for name, left in a.tensors().items():
        right = b.tensors()[name]
        assert left.shape == right.shape and torch.isfinite(right).all()
        count += int((left != right).sum())
    return count


def _poison(ds: ColmapDataset) -> int:
    """Bypass the loader's zero fill. The trainer and evaluator must independently ignore these values."""
    changed = 0
    for item in ds:
        assert item.valid is not None
        changed += int((~item.valid).sum())
        item.image[~item.valid] = torch.nan
    assert changed > 0
    return changed


def test_grouped_gsplat_training_and_restart(tmp_path: Path, record_property: Record) -> None:
    assert torch.cuda.is_available()
    root = tmp_path / "capture"
    index = posed_export(root, count=120, size=48, full_layout=True)
    train, val = reconstruction_sets(root, max_image_side=40)
    left = [c.name + ".jpg" for c in train.cameras]
    right = [c.name + ".jpg" for c in val.cameras]
    a, b = validate_split(index, left, right)
    assert (len(a), len(b), len(left), len(right)) == (105, 15, 1260, 180)
    assert not a & b and set(left + right) == index.frames.keys()
    with pytest.raises(ValueError, match="overlap"):
        validate_split(index, left + right[:1], right[1:])

    pts = load_npz(root / "points.npz")
    init = init_from_points(pts["xyz"], pts["rgb"], sh_degree=3)
    cfg = ReconConfig(
        backend="gsplat",
        ordered_gradients=True,
        sh_degree=3,
        sh_degree_interval=3,
        max_steps=12,
        max_image_side=40,
        seed=517,
    )
    renderer = GsplatRenderer()
    clean = train_gsplat(cfg, train, init, tmp_path / "clean")
    assert clean.meta["backend"] == "gsplat" and clean.meta["steps"] == cfg.max_steps
    assert _compare(init, clean) > 0
    assert clean.meta["split_sha256"] == val.checkpoint_meta["split_sha256"]
    scores = evaluate_nvs(clean, val, renderer)
    assert [r["view"] + ".jpg" for r in scores["per_view"]] == right
    assert 0 < scores["n_ssim_pixels"] < scores["n_valid_pixels"] < len(val) * 40**2

    restart = tmp_path / "resume"
    partial = train_gsplat(cfg, train, init, restart, TimeBudget(deadline=0))
    assert partial.meta["steps"] == 1
    other, _ = reconstruction_sets(root, val_every=7, max_image_side=40)
    with pytest.raises(ValueError, match=r"split|inputs"):
        train_gsplat(cfg, other, init, restart)
    # Starting a new job from existing weights must enforce the same split as a checkpoint.
    with pytest.raises(ValueError, match=r"split|inputs"):
        train_gsplat(cfg, other, clean, tmp_path / "warm")
    assert not (tmp_path / "warm/ckpt_latest.pt").exists()
    resumed = train_gsplat(cfg, train, init, restart)
    assert resumed.meta["steps"] == cfg.max_steps
    restart_diff = _compare(clean, resumed)
    assert restart_diff == 0
    assert scores == evaluate_nvs(resumed, val, renderer)
    record_property(
        "ordered_split",
        {
            **train.checkpoint_meta,
            "sampled": len(index.panoramas),
            "train_groups": len(a),
            "val_groups": len(b),
            "overlap": len(a & b),
            "train": len(left),
            "val": len(right),
            "restart_changed_elements": restart_diff,
            "steps": cfg.max_steps,
            "interrupted_after": partial.meta["steps"],
            "changed_split_rejected": True,
            "changed_initializer_rejected": True,
        },
    )

    touched = [
        int((~train[int(i)].valid).sum())
        for i in np.random.default_rng(cfg.seed).integers(len(train), size=cfg.max_steps)
    ]
    assert sum(touched) > 0
    train_excluded = _poison(train)
    val_excluded = _poison(val)
    poisoned = train_gsplat(cfg, train, init, tmp_path / "poison")
    diff = _compare(clean, poisoned)
    assert diff == 0
    checked = evaluate_nvs(poisoned, val, renderer, use_lpips=True)
    assert scores == checked and "lpips" not in checked
    assert scores["n_valid_pixels"] + val_excluded == len(val) * 40**2
    # Positive control. A test that silently drops the entire target must fail.
    for item in train:
        item.image[item.valid] = 0
    altered = train_gsplat(cfg, train, init, tmp_path / "positive")
    positive = _compare(clean, altered)
    assert positive > 0
    record_property(
        "gsplat_mask",
        {
            "train_excluded": train_excluded,
            "val_excluded": val_excluded,
            "sampled_excluded": sum(touched),
            "changed_elements": diff,
            "positive_changed_elements": positive,
            "n_views": scores["n_views"],
            "n_valid_pixels": scores["n_valid_pixels"],
            "n_ssim_pixels": scores["n_ssim_pixels"],
            "psnr": scores["psnr"],
            "ssim": scores["ssim"],
            "psnr_delta": abs(checked["psnr"] - scores["psnr"]),
            "ssim_delta": abs(checked["ssim"] - scores["ssim"]),
        },
    )


def test_cuda_loss_and_gradients(record_property: Record) -> None:
    rng = torch.Generator().manual_seed(517)
    x, y = torch.rand((2, 64, 64, 3), generator=rng).cuda()
    valid = torch.ones_like(x[..., 0], dtype=torch.bool)
    valid[8:24, 9:19] = False
    valid[-8:] = False
    with torch.backends.cudnn.flags(enabled=True, benchmark=False, deterministic=True):

        def evaluate(fill: float) -> tuple[torch.Tensor, torch.Tensor]:
            a = x.masked_fill(~valid[..., None], fill).requires_grad_()
            b = y.masked_fill(~valid[..., None], -fill).requires_grad_()
            loss = photometric_loss(a, b, valid=valid)
            grads = torch.stack(torch.autograd.grad(loss, (a, b)))
            assert grads.is_cuda and torch.isfinite(grads).all() and grads[:, valid].abs().sum() > 0
            return loss.detach(), grads

        control, reference = evaluate(0)
        loss, poisoned = evaluate(float("nan"))
    assert torch.equal(control, loss) and torch.equal(reference, poisoned)
    assert not poisoned[:, ~valid].any()
    record_property(
        "cuda_loss",
        {
            "loss": loss.item(),
            "loss_delta": abs((control - loss).item()),
            "gradient_delta": (reference - poisoned).abs().max().item(),
            "excluded_gradient": poisoned[:, ~valid].abs().max().item(),
            "valid_gradient": poisoned[:, valid].abs().max().item(),
        },
    )


def test_sam2_cuda_excludes_pixels(record_property: Record) -> None:
    """Exercise a real automatic mask generator on two versions of the same synthetic frame."""
    image = np.full((256, 256, 3), 202, np.uint8)
    cv2.rectangle(image, (24, 48), (109, 173), (211, 48, 52), -1)
    cv2.circle(image, (179, 94), 42, (36, 91, 201), -1)
    valid = np.indices(image.shape[:2])[0] < 199
    seg = Sam2Segmenter(points_per_side=12, device="cuda")
    clean = seg.segment(image, "synthetic", valid=valid)
    image[~valid] = np.random.default_rng(517).integers(0, 256, (int((~valid).sum()), 3), dtype=np.uint8)
    changed = seg.segment(image, "synthetic", valid=valid)
    assert clean.segment_ids() and np.array_equal(clean.labels, changed.labels)
    assert np.all(changed.labels[~valid] == -1)
    model = seg._generator().predictor.model
    assert next(model.parameters()).is_cuda
    record_property(
        "sam2_mask",
        {
            "segments": len(clean.segment_ids()),
            "assigned": int((clean.labels >= 0).sum()),
            "excluded": int((~valid).sum()),
            "assigned_excluded": int((changed.labels[~valid] >= 0).sum()),
            "changed_labels": int((clean.labels != changed.labels).sum()),
        },
    )
