"""Refiner backends: the Wan 2.1 DiT + VAE through diffusers (GPU) and a tiny CPU stand-in.

Both expose the same surface (``RefinerBackend``): a ``transformer`` with diffusers' Wan forward
signature (``hidden_states (B, C, F, H, W)``, ``timestep (B,)`` in [0, 1000], ``encoder_hidden_states
(B, L, D)``) and a ``patch_embedding`` Conv3d, a video codec (``encode`` / ``decode`` between
pixels in [−1, 1] and normalised latents), the fixed ``prompt_embeds`` and the schedule ``shift``.
The text encoder is never loaded here: ``fetch_models`` computes ``prompt_embeds.pt`` once on CPU
(``world2.kaggle.bootstrap.snapshot_wan``) and the probe/trainer reads it next to the snapshot.
"""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Protocol

import torch
import torch.nn.functional as F
from torch import nn

from world2.common.io import load_json, load_torch
from world2.common.paths import resolve_model

PROMPT_EMBEDS_FILE = "prompt_embeds.pt"


class RefinerBackend(Protocol):
    transformer: nn.Module
    prompt_embeds: torch.Tensor
    shift: float
    z_dim: int
    name: str

    def encode(self, video: torch.Tensor) -> torch.Tensor: ...  # (B, 3, F, H, W) in [−1, 1] → (B, z, f, h, w)

    def decode(self, latents: torch.Tensor) -> torch.Tensor: ...  # inverse, clamped to [−1, 1]

    def codec_to(self, device: torch.device | str) -> None: ...  # move the VAE (off the GPU while training)


# ------------------------------------------------------------------------------------------------
# tiny stand-in (CPU tests): same tensor contract, random weights, 8× spatial / 4× temporal codec


class _TinyAttention(nn.Module):
    """diffusers-style attention module names (``to_q`` … ``to_out.0``) so LoRA targeting is the same."""

    def __init__(self, dim: int, ctx_dim: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.to_q = nn.Linear(dim, dim)
        self.to_k = nn.Linear(ctx_dim, dim)
        self.to_v = nn.Linear(ctx_dim, dim)
        self.to_out = nn.ModuleList([nn.Linear(dim, dim), nn.Dropout(0.0)])

    def forward(self, x: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        B, N, D = x.shape
        q = self.to_q(x).view(B, N, self.heads, -1).transpose(1, 2)
        k = self.to_k(ctx).view(B, ctx.shape[1], self.heads, -1).transpose(1, 2)
        v = self.to_v(ctx).view(B, ctx.shape[1], self.heads, -1).transpose(1, 2)
        o = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, N, D)
        return self.to_out[1](self.to_out[0](o))


class _TinyBlock(nn.Module):
    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.norm1, self.norm2, self.norm3 = nn.LayerNorm(dim), nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attn1 = _TinyAttention(dim, dim, heads)
        self.attn2 = _TinyAttention(dim, dim, heads)
        self.ffn = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))
        self.ada = nn.Linear(dim, 2 * dim)

    def forward(self, x: torch.Tensor, ctx: torch.Tensor, temb: torch.Tensor) -> torch.Tensor:
        scale, shift = self.ada(temb).unsqueeze(1).chunk(2, dim=-1)
        x = x + self.attn1(self.norm1(x) * (1 + scale) + shift, self.norm1(x))
        x = x + self.attn2(self.norm2(x), ctx)
        return x + self.ffn(self.norm3(x))


class TinyDiT(nn.Module):
    """A 2-block video DiT with Wan's interface and module naming (``patch_embedding``,
    ``blocks.N.attn1.to_q`` …, ``proj_out``), for CPU tests of the LoRA / conditioning / flow path."""

    def __init__(
        self,
        in_channels: int = 4,
        out_channels: int = 4,
        inner_dim: int = 32,
        heads: int = 2,
        depth: int = 2,
        text_dim: int = 16,
        patch_size: tuple[int, int, int] = (1, 2, 2),
    ) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            in_channels=in_channels, out_channels=out_channels, patch_size=patch_size, text_dim=text_dim
        )
        self.patch_embedding = nn.Conv3d(in_channels, inner_dim, kernel_size=patch_size, stride=patch_size)
        self.time_embed = nn.Sequential(nn.Linear(1, inner_dim), nn.SiLU(), nn.Linear(inner_dim, inner_dim))
        self.text_proj = nn.Linear(text_dim, inner_dim)
        self.blocks = nn.ModuleList([_TinyBlock(inner_dim, heads) for _ in range(depth)])
        self.norm_out = nn.LayerNorm(inner_dim)
        self.proj_out = nn.Linear(inner_dim, out_channels * math.prod(patch_size))
        self.gradient_checkpointing = False

    def enable_gradient_checkpointing(self) -> None:
        self.gradient_checkpointing = True

    def forward(
        self,
        hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        return_dict: bool = True,
        **kwargs: Any,
    ) -> Any:
        B, _c, Fr, H, W = hidden_states.shape
        pt, ph, pw = self.config.patch_size
        h = self.patch_embedding(hidden_states).flatten(2).transpose(1, 2)
        temb = self.time_embed((timestep.float() / 1000.0).view(-1, 1).to(h.dtype))
        ctx = self.text_proj(encoder_hidden_states.to(h.dtype))
        for block in self.blocks:
            if self.gradient_checkpointing and torch.is_grad_enabled():
                h = torch.utils.checkpoint.checkpoint(block, h, ctx, temb, use_reentrant=False)
            else:
                h = block(h, ctx, temb)
        out = self.proj_out(self.norm_out(h))
        f, hh, ww = Fr // pt, H // ph, W // pw
        out = out.view(B, f, hh, ww, self.config.out_channels, pt, ph, pw)
        out = out.permute(0, 4, 1, 5, 2, 6, 3, 7).reshape(B, self.config.out_channels, f * pt, hh * ph, ww * pw)
        return (out,) if not return_dict else SimpleNamespace(sample=out)


class TinyBackend:
    """Random-weight stand-in: 8× spatial / Wan-style temporal (1 + 4k) pooling codec."""

    name = "tiny"

    def __init__(self, z_dim: int = 4, text_dim: int = 16, shift: float = 3.0, seed: int = 0) -> None:
        g = torch.Generator().manual_seed(seed)
        torch.manual_seed(seed)
        self.z_dim = z_dim
        self.transformer: nn.Module = TinyDiT(in_channels=z_dim, out_channels=z_dim, text_dim=text_dim)
        self.enc = nn.Conv3d(3, z_dim, 1)
        self.dec = nn.Conv3d(z_dim, 3, 1)
        self.prompt_embeds = torch.randn(1, 8, text_dim, generator=g)
        self.shift = shift

    def encode(self, video: torch.Tensor) -> torch.Tensor:
        Fr = video.shape[2]
        first = F.avg_pool3d(video[:, :, :1], (1, 8, 8))
        rest = video[:, :, 1:]
        n = (Fr - 1) // 4
        chunks = [F.avg_pool3d(rest[:, :, 4 * i : 4 * i + 4], (4, 8, 8)) for i in range(n)]
        z = torch.cat([first, *chunks], dim=2)
        return self.enc(z)

    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        x = self.dec(latents)
        first = x[:, :, :1]
        rest = x[:, :, 1:].repeat_interleave(4, dim=2)
        x = torch.cat([first, rest], dim=2)
        return F.interpolate(x, scale_factor=(1, 8, 8), mode="nearest").clamp(-1, 1)

    def codec_to(self, device: torch.device | str) -> None:
        self.enc.to(device)
        self.dec.to(device)


# ------------------------------------------------------------------------------------------------
# Wan 2.1 through diffusers (GPU; imported lazily)


class WanBackend:
    """``WanTransformer3DModel`` (fp16) + ``AutoencoderKLWan`` from the ``fetch_models`` snapshot
    (``hf/Wan-AI/Wan2.1-T2V-1.3B-Diffusers``: transformer, vae, scheduler, ``prompt_embeds.pt``).
    Latents are normalised with the VAE config's ``latents_mean`` / ``latents_std`` exactly as the
    Wan pipeline does before decoding."""

    name = "wan"

    def __init__(
        self,
        model_id: str = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
        device: torch.device | str = "cuda",
        dtype: torch.dtype = torch.float16,
        vae_dtype: torch.dtype = torch.float32,
        shift: float | None = None,
        gradient_checkpointing: bool = True,
    ) -> None:
        from diffusers import AutoencoderKLWan, WanTransformer3DModel  # type: ignore[import-not-found]

        self.device = torch.device(device)
        local = resolve_model(model_id)
        self.model_dir = Path(local)
        if not self.model_dir.is_dir():
            raise FileNotFoundError(
                f"no local snapshot for {model_id} (resolve_model → {local}); run fetch_models with `wan:` first"
            )
        pe = self.model_dir / PROMPT_EMBEDS_FILE
        if not pe.exists():
            raise FileNotFoundError(f"{pe} missing: fetch_models must precompute the fixed prompt embedding (ADR-011)")
        emb = load_torch(pe)
        self.prompt = str(emb.get("prompt", ""))
        self.prompt_embeds = emb["prompt_embeds"].to(self.device, dtype)
        self.transformer = WanTransformer3DModel.from_pretrained(
            str(self.model_dir), subfolder="transformer", torch_dtype=dtype
        ).to(self.device)
        if gradient_checkpointing:
            self.transformer.enable_gradient_checkpointing()
        self.vae = AutoencoderKLWan.from_pretrained(str(self.model_dir), subfolder="vae", torch_dtype=vae_dtype)
        self.vae.to(self.device)
        self.vae.requires_grad_(False)
        self.vae_dtype = vae_dtype
        self.z_dim = int(self.vae.config.z_dim)
        self.latents_mean = torch.tensor(self.vae.config.latents_mean).view(1, self.z_dim, 1, 1, 1)
        self.latents_std = torch.tensor(self.vae.config.latents_std).view(1, self.z_dim, 1, 1, 1)
        self.shift = float(shift if shift is not None else _scheduler_shift(self.model_dir))

    @torch.no_grad()
    def encode(self, video: torch.Tensor) -> torch.Tensor:
        dev = next(self.vae.parameters()).device
        z = self.vae.encode(video.to(dev, self.vae_dtype)).latent_dist.mode()
        return ((z - self.latents_mean.to(z)) / self.latents_std.to(z)).to(self.device)

    @torch.no_grad()
    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        dev = next(self.vae.parameters()).device
        z = latents.to(dev, self.vae_dtype) * self.latents_std.to(dev, self.vae_dtype) + self.latents_mean.to(
            dev, self.vae_dtype
        )
        return self.vae.decode(z).sample.clamp(-1, 1).to(self.device)

    def codec_to(self, device: torch.device | str) -> None:
        self.vae.to(device)


def _scheduler_shift(model_dir: Path, default: float = 3.0) -> float:
    cfg = model_dir / "scheduler" / "scheduler_config.json"
    if cfg.exists():
        d = load_json(cfg)
        for k in ("flow_shift", "shift"):
            if isinstance(d.get(k), (int, float)):
                return float(d[k])
    return default


def diffusers_available() -> bool:
    try:
        import diffusers  # noqa: F401

        return True
    except Exception:
        return False


def get_backend(kind: str, cfg: dict[str, Any], device: torch.device | str) -> RefinerBackend | None:
    """``tiny`` (CPU tests), ``wan`` (GPU) or ``auto`` (wan when CUDA + diffusers are there, else
    ``None`` so the stage reports ``skipped``)."""
    if kind == "tiny":
        return TinyBackend(z_dim=int(cfg.get("tiny_z_dim", 4)), shift=float(cfg.get("shift", 3.0)))
    if kind == "auto":
        kind = "wan" if torch.cuda.is_available() and diffusers_available() else "none"
    if kind == "wan":
        return WanBackend(
            cfg.get("model", "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"),
            device=device,
            shift=cfg.get("shift"),
            gradient_checkpointing=bool(cfg.get("gradient_checkpointing", True)),
        )
    return None
