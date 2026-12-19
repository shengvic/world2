"""Checkpoint continuation must preserve the optimizer, schedule and sampled updates."""

from pathlib import Path

import numpy as np
import torch

from world2.common.io import load_torch, save_torch
from world2.recon import train as recon


def test_training_state_resumes_identical_stochastic_updates(tmp_path: Path) -> None:
    cfg = recon.ReconConfig(max_steps=8)
    torch.manual_seed(17)
    rng = np.random.default_rng(23)
    param = torch.nn.Parameter(torch.tensor([0.3, -0.2]))
    opt = torch.optim.Adam([param], lr=0.03)
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=0.9)

    def advance(p, o, s, r):  # type: ignore[no-untyped-def]
        o.zero_grad()
        target = torch.randn(2) + float(r.normal())
        (p - target).square().sum().backward()
        o.step()
        s.step()

    for _ in range(3):
        advance(param, opt, sched, rng)
    saved = recon._capture_gsplat_training({"means": opt}, sched, rng, {"binoms": torch.ones(2, 2)}, cfg)
    save_torch(tmp_path / "state.pt", {"training": saved, "param": param.detach().clone()})
    for _ in range(5):
        advance(param, opt, sched, rng)
    ck = load_torch(tmp_path / "state.pt")
    other = torch.nn.Parameter(ck["param"])
    opt2 = torch.optim.Adam([other], lr=0.03)
    sched2 = torch.optim.lr_scheduler.ExponentialLR(opt2, gamma=0.9)
    rng2 = np.random.default_rng(999)
    state = recon._restore_gsplat_training(ck["training"], {"means": opt2}, sched2, rng2, cfg)
    for _ in range(5):
        advance(other, opt2, sched2, rng2)
    assert torch.equal(param, other)
    assert opt.param_groups[0]["lr"] == opt2.param_groups[0]["lr"]
    assert torch.equal(state["binoms"], torch.ones(2, 2))


def test_resume_rejects_missing_state_or_changed_schedule() -> None:
    import pytest

    cfg = recon.ReconConfig(max_steps=8)
    p = torch.nn.Parameter(torch.ones(1))
    opt = torch.optim.Adam([p])
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=0.9)
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match="fresh"):
        recon._restore_gsplat_training(None, {"means": opt}, sched, rng, cfg)
    saved = recon._capture_gsplat_training({"means": opt}, sched, rng, {}, cfg)
    with pytest.raises(ValueError, match="config"):
        recon._restore_gsplat_training(saved, {"means": opt}, sched, rng, recon.ReconConfig(max_steps=16))


def test_old_checkpoint_does_not_switch_to_ordered_updates_mid_run() -> None:
    import pytest

    cfg = recon.ReconConfig()
    opt = torch.optim.Adam([torch.nn.Parameter(torch.ones(2))])
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=0.9)
    rng = np.random.default_rng(42)
    saved = recon._capture_gsplat_training({"means": opt}, sched, rng, {}, cfg)
    del saved["config"]["ordered_gradients"]
    assert recon._restore_gsplat_training(saved, {"means": opt}, sched, rng, cfg) == {}
    with pytest.raises(ValueError, match="config changed"):
        recon._restore_gsplat_training(saved, {"means": opt}, sched, rng, recon.ReconConfig(ordered_gradients=True))


def test_tile_gradient_order_repeated_indices_and_invisible_rows() -> None:
    from world2.recon.ordered import _PerTile

    rows = torch.randn(6, 3, dtype=torch.double, requires_grad=True)
    indices = torch.tensor([3, 0, 1, 3, 0, 3], dtype=torch.int32)
    counts = torch.bincount(indices, minlength=len(rows)).int()
    assert torch.autograd.gradcheck(_PerTile.apply, (rows, indices, counts))
    expanded = _PerTile.apply(rows, indices, counts)
    assert torch.equal(expanded, rows[indices])
    expanded.sum().backward()
    assert torch.equal(rows.grad, counts[:, None].expand_as(rows))
    empty = _PerTile.apply(rows, indices[:0], torch.zeros_like(counts))
    assert torch.equal(torch.autograd.grad(empty.sum(), rows)[0], torch.zeros_like(rows))


def test_restore_replays_multinomial_and_sampling_mode_is_scoped() -> None:
    from world2.recon.ordered import OrderedSampling

    cfg = recon.ReconConfig(ordered_gradients=True)
    opt = torch.optim.Adam([torch.nn.Parameter(torch.ones(1))])
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=0.9)
    rng = np.random.default_rng(5)
    saved = recon._capture_gsplat_training({"means": opt}, sched, rng, {}, cfg)
    weights = torch.linspace(0.0, 1.0, 78)
    expected = torch.multinomial(weights, 100, replacement=True)
    noise = torch.randn(10)
    recon._restore_gsplat_training(saved, {"means": opt}, sched, rng, cfg)
    with OrderedSampling():
        assert torch.equal(torch.multinomial(weights, 100, replacement=True), expected)
        assert torch.equal(torch.randn(10), noise)
