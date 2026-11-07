"""Rectified-flow schedule shared by training and sampling (what Wan 2.1 is trained with).

``x_t = (1 − σ) x_0 + σ ε``, the network predicts the velocity ``v = ε − x_0`` and the sampler
integrates ``x_{σ'} = x_σ + (σ' − σ) v`` (Euler, as diffusers' ``FlowMatchEulerDiscreteScheduler``).
The timestep fed to the DiT is ``σ · 1000``. ``shift`` warps the schedule towards high noise the
way the Wan pipeline does (``σ' = s σ / (1 + (s − 1) σ)``; 3.0 for 480p in the model card).
"""

from __future__ import annotations

import torch


def shift_sigma(sigma: torch.Tensor, shift: float) -> torch.Tensor:
    return shift * sigma / (1.0 + (shift - 1.0) * sigma)


def sample_sigmas(n: int, shift: float, generator: torch.Generator | None = None) -> torch.Tensor:
    """Training-time noise levels: uniform in (0, 1), then shifted (the same marginal the sampler
    walks through)."""
    u = torch.rand(n, generator=generator)
    return shift_sigma(u, shift)


def inference_sigmas(steps: int, shift: float) -> torch.Tensor:
    """``steps + 1`` descending noise levels from 1 to 0 (shifted)."""
    s = torch.linspace(1.0, 1.0 / steps, steps)
    s = shift_sigma(s, shift)
    return torch.cat([s, s.new_zeros(1)])


def add_noise(x0: torch.Tensor, noise: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    s = sigma.view(-1, *([1] * (x0.ndim - 1))).to(x0.dtype)
    return (1.0 - s) * x0 + s * noise


def velocity_target(x0: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
    return noise - x0


def euler_step(x: torch.Tensor, v: torch.Tensor, sigma: float, sigma_next: float) -> torch.Tensor:
    return x + (sigma_next - sigma) * v.to(x.dtype)
