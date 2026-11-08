"""The refiner model on top of a backend: LoRA + widened patch embedding, adapter checkpoints,
the training loss and the samplers (ADR-011).

Adapter format (own wrapper, not peft): ``lora.pt`` / ``ckpt_latest.pt`` hold ``adapter`` = the
transformer's ``state_dict`` entries of every trainable tensor — ``blocks.N.attnK.to_X.lora_A`` /
``lora_B`` (fp32, peft's ``W x + (alpha / r) B A x`` maths) and the widened ``patch_embedding.weight``
/ ``bias`` — plus ``rank``, ``alpha``, ``lora_targets``, ``frames``, ``width``, ``height``, ``model``,
``context_view`` and ``cond_dropout``. ``prepare_model`` then ``load_adapter`` rebuilds it.

Classifier-free guidance: the text prompt is fixed, so guidance can only be over the *conditioning*
(proxy + context latents). Training drops the whole condition (zeros) with probability
``cond_dropout`` so the same adapter is also the unconditional model; sampling with ``cfg_scale`` s
evaluates both in one batch and uses ``v = v_u + s (v_c − v_u)``. ``cfg_scale`` 1 is one pass.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from world2.refiner.backends import RefinerBackend
from world2.refiner.conditioning import expand_patch_embedding, with_condition
from world2.refiner.flow import add_noise, euler_step, inference_sigmas, sample_sigmas, velocity_target
from world2.refiner.lora import inject_lora, trainable_parameters

DEFAULT_TARGETS = ["to_q", "to_k", "to_v", "to_out.0"]
SAMPLERS = ("euler", "unipc")


def unipc_available() -> bool:
    try:
        from diffusers import UniPCMultistepScheduler  # noqa: F401

        return True
    except Exception:
        return False


def resolve_sampler(name: str) -> str:
    """The sampler that will actually run: ``unipc`` needs diffusers, else Euler."""
    if name not in SAMPLERS:
        raise ValueError(f"sampler must be one of {SAMPLERS}, got {name!r}")
    if name == "unipc" and not unipc_available():
        return "euler"
    return name


def drop_condition(cond: torch.Tensor, p: float, generator: torch.Generator | None) -> torch.Tensor:
    """Zero the condition of each sample with probability ``p`` (classifier-free training)."""
    if p <= 0:
        return cond
    keep = (torch.rand(cond.shape[0], generator=generator) >= p).to(cond.device, cond.dtype)
    return cond * keep.view(-1, *([1] * (cond.ndim - 1)))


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
    cond_dropout: float = 0.0,
) -> torch.Tensor:
    """Rectified-flow velocity MSE on one batch (``x0``: (B, z, f, h, w) normalised latents)."""
    B = x0.shape[0]
    dev = x0.device
    if sigma is None:
        sigma = sample_sigmas(B, shift, generator).to(dev)
    noise = torch.randn(x0.shape, generator=generator).to(dev, x0.dtype)
    x_t = add_noise(x0, noise, sigma)
    target = velocity_target(x0, noise)
    cond = drop_condition(cond, cond_dropout, generator)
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
    sampler: str = "euler",
    cfg_scale: float = 1.0,
) -> torch.Tensor:
    """Sample latents from pure noise given ``cond`` (B, 2 z, f, h, w) → (B, z, f, h, w).

    ``sampler``: ``euler`` (the probe's first-order integrator of ``flow.py``) or ``unipc``
    (diffusers' ``UniPCMultistepScheduler`` with flow sigmas and the pipeline's shift — what the Wan
    model card recommends; falls back to Euler without diffusers). ``cfg_scale`` > 1 applies
    classifier-free guidance over the conditioning (both passes in one batch)."""
    B, c2, f, h, w = cond.shape
    z = c2 // 2
    x = torch.randn((B, z, f, h, w), generator=generator).to(cond.device, dtype or cond.dtype)
    guided = cfg_scale != 1.0
    cond_in = torch.cat([cond, torch.zeros_like(cond)], 0) if guided else cond
    prompt = prompt_embeds.expand(cond_in.shape[0], -1, -1)

    def velocity(x_in: torch.Tensor, t_scalar: float) -> torch.Tensor:
        xx = torch.cat([x_in, x_in], 0) if guided else x_in
        t = torch.full((xx.shape[0],), float(t_scalar), device=cond.device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=autocast):
            v = transformer(
                hidden_states=with_condition(xx, cond_in), timestep=t, encoder_hidden_states=prompt, return_dict=False
            )[0]
        if guided:
            v_c, v_u = v.float().chunk(2, dim=0)
            v = v_u + cfg_scale * (v_c - v_u)
        return v.to(x_in.dtype)

    if resolve_sampler(sampler) == "unipc":
        from diffusers import UniPCMultistepScheduler  # type: ignore[import-not-found]

        sch: Any = UniPCMultistepScheduler(
            num_train_timesteps=1000, prediction_type="flow_prediction", use_flow_sigmas=True, flow_shift=shift
        )
        sch.set_timesteps(steps, device=cond.device)
        for t in sch.timesteps:
            v = velocity(x, float(t))
            x = sch.step(v.float(), t, x.float()).prev_sample.to(x.dtype)
        return x
    sig = inference_sigmas(steps, shift).tolist()
    for i in range(steps):
        x = euler_step(x, velocity(x, sig[i] * 1000.0), sig[i], sig[i + 1])
    return x
