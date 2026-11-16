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
