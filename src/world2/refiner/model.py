"""The refiner model on top of a backend: LoRA + widened patch embedding, adapter checkpoints,
the training loss and the Euler sampler (ADR-011)."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from world2.refiner.backends import RefinerBackend
from world2.refiner.conditioning import expand_patch_embedding, with_condition
from world2.refiner.flow import add_noise, euler_step, inference_sigmas, sample_sigmas, velocity_target
from world2.refiner.lora import inject_lora, trainable_parameters

DEFAULT_TARGETS = ["to_q", "to_k", "to_v", "to_out.0"]


def prepare_model(
    backend: RefinerBackend, rank: int = 16, alpha: float = 16.0, targets: list[str] | None = None
) -> dict[str, Any]:
    """LoRA on the attention projections + the widened, zero-initialised patch embedding (2 z extra
    channels). Everything else frozen."""
    tr = backend.transformer
    n_lora = inject_lora(tr, targets or DEFAULT_TARGETS, r=rank, alpha=alpha)
    expand_patch_embedding(tr, 2 * backend.z_dim)
    n_train = sum(p.numel() for p in trainable_parameters(tr))
    n_total = sum(p.numel() for p in tr.parameters())
    return {"lora_layers": n_lora, "n_trainable": int(n_train), "n_params": int(n_total)}


def adapter_state_dict(transformer: nn.Module) -> dict[str, torch.Tensor]:
    """Every trainable tensor (LoRA A/B and the widened patch embedding), on the CPU."""
    trainable = {id(p) for p in trainable_parameters(transformer)}
    return {
        k: v.detach().cpu().clone() for k, v in transformer.state_dict(keep_vars=True).items() if id(v) in trainable
    }


def load_adapter(transformer: nn.Module, state: dict[str, torch.Tensor]) -> int:
    """Load an adapter checkpoint into a prepared model (strict on the adapter keys)."""
    own = transformer.state_dict()
    missing = [k for k in state if k not in own]
    if missing:
        raise KeyError(f"adapter keys not in the model (prepare_model first?): {missing[:5]}")
    with torch.no_grad():
        for k, v in state.items():
            own[k].copy_(v.to(own[k].dtype))
    return len(state)


def flow_loss(
    transformer: nn.Module,
    x0: torch.Tensor,
    cond: torch.Tensor,
    prompt_embeds: torch.Tensor,
    shift: float,
    generator: torch.Generator | None,
    sigma: torch.Tensor | None = None,
    autocast: bool = False,
) -> torch.Tensor:
    """Rectified-flow velocity MSE on one batch (``x0``: (B, z, f, h, w) normalised latents)."""
    B = x0.shape[0]
    dev = x0.device
    if sigma is None:
        sigma = sample_sigmas(B, shift, generator).to(dev)
    noise = torch.randn(x0.shape, generator=generator).to(dev, x0.dtype)
    x_t = add_noise(x0, noise, sigma)
    target = velocity_target(x0, noise)
    with torch.autocast("cuda", dtype=torch.float16, enabled=autocast):
        pred = transformer(
            hidden_states=with_condition(x_t, cond),
            timestep=(sigma * 1000.0).to(dev),
            encoder_hidden_states=prompt_embeds.expand(B, -1, -1),
            return_dict=False,
        )[0]
    return torch.nn.functional.mse_loss(pred.float(), target.float())


@torch.no_grad()
def sample_latents(
    transformer: nn.Module,
    cond: torch.Tensor,
    prompt_embeds: torch.Tensor,
    shift: float,
    steps: int,
    generator: torch.Generator | None,
    dtype: torch.dtype | None = None,
    autocast: bool = False,
) -> torch.Tensor:
    """Euler sampling from pure noise (no classifier-free guidance: the prompt is fixed, the
    conditioning is the proxy). ``cond``: (B, 2 z, f, h, w) → latents (B, z, f, h, w)."""
    B, c2, f, h, w = cond.shape
    z = c2 // 2
    x = torch.randn((B, z, f, h, w), generator=generator).to(cond.device, dtype or cond.dtype)
    sig = inference_sigmas(steps, shift).tolist()
    for i in range(steps):
        t = torch.full((B,), sig[i] * 1000.0, device=cond.device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=autocast):
            v = transformer(
                hidden_states=with_condition(x, cond),
                timestep=t,
                encoder_hidden_states=prompt_embeds.expand(B, -1, -1),
                return_dict=False,
            )[0]
        x = euler_step(x, v, sig[i], sig[i + 1])
    return x
