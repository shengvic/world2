"""Video encoders behind one protocol: V-JEPA 2 (HF transformers, GPU) and a tiny CPU stand-in.

``encode`` maps frames (B, T, 3, H, W) in [0, 1] to latents (B, T', N, D) with T' = T // tubelet
and N spatial tokens (pooled to a small grid so the predictor stays cheap).
"""

from __future__ import annotations

from typing import Protocol

import torch
import torch.nn.functional as F


class VideoEncoder(Protocol):
    tubelet: int
    latent_dim: int
    n_tokens: int

    def encode(self, frames: torch.Tensor) -> torch.Tensor: ...


def pool_tokens(z: torch.Tensor, grid: tuple[int, int], out: tuple[int, int]) -> torch.Tensor:
    """(B, T', gh*gw, D) → (B, T', oh*ow, D) by average pooling on the token grid."""
    b, t, n, d = z.shape
    gh, gw = grid
    assert gh * gw == n, (gh, gw, n)
    x = z.reshape(b * t, gh, gw, d).permute(0, 3, 1, 2)
    x = F.adaptive_avg_pool2d(x, out)
    return x.permute(0, 2, 3, 1).reshape(b, t, out[0] * out[1], d)


class TinyEncoder(torch.nn.Module):
    """Fixed random conv features (seeded) → 4x4 tokens. Not trained: a deterministic stand-in so
    the predictor/planner/critic code paths run on CPU in seconds."""

    def __init__(
        self, latent_dim: int = 64, size: int = 64, tubelet: int = 2, grid: tuple[int, int] = (4, 4), seed: int = 0
    ) -> None:
        super().__init__()
        self.tubelet = tubelet
        self.latent_dim = latent_dim
        self.size = size
        self.grid = grid
        self.n_tokens = grid[0] * grid[1]
        g = torch.Generator().manual_seed(seed)
        self.conv1 = torch.nn.Conv3d(3, 32, kernel_size=(tubelet, 8, 8), stride=(tubelet, 4, 4), padding=(0, 2, 2))
        self.conv2 = torch.nn.Conv3d(32, latent_dim, kernel_size=(1, 4, 4), stride=(1, 2, 2), padding=(0, 1, 1))
        for p in self.parameters():
            p.data = torch.randn(p.shape, generator=g) * (0.5 / p.shape[-1])
            p.requires_grad_(False)
        self.norm = torch.nn.LayerNorm(latent_dim, elementwise_affine=False)

    @torch.no_grad()
    def encode(self, frames: torch.Tensor) -> torch.Tensor:
        b, t, c, h, w = frames.shape
        t2 = (t // self.tubelet) * self.tubelet
        x = frames[:, :t2].permute(0, 2, 1, 3, 4).float()  # (B, 3, T, H, W)
        x = F.interpolate(
            x.reshape(b, c * t2, h, w), size=(self.size, self.size), mode="bilinear", align_corners=False
        ).reshape(b, c, t2, self.size, self.size)
        x = x - 0.5
        y = torch.nn.functional.gelu(self.conv1(x))
        y = self.conv2(y)  # (B, D, T', h', w')
        y = F.adaptive_avg_pool3d(y, (y.shape[2], self.grid[0], self.grid[1]))
        z = y.permute(0, 2, 3, 4, 1).reshape(b, y.shape[2], self.n_tokens, self.latent_dim)
        return self.norm(z)


class HfVjepa2Encoder:
    """Frozen V-JEPA 2 ViT-L/16 (256 px) via transformers; fp16 autocast on CUDA [verify shapes]."""

    def __init__(
        self,
        model_id: str = "facebook/vjepa2-vitl-fpc64-256",
        device: str = "cuda",
        pool: tuple[int, int] = (4, 4),
        dtype: torch.dtype = torch.float16,
    ) -> None:
        from transformers import AutoModel, AutoVideoProcessor  # type: ignore[import-not-found]

        from world2.common.paths import resolve_model

        self.device = torch.device(device)
        self.dtype = dtype
        src = resolve_model(model_id)  # local snapshot from the world2-models dataset when mounted
        self.model = AutoModel.from_pretrained(src).to(self.device).eval()
        self.processor = AutoVideoProcessor.from_pretrained(src)
        cfg = self.model.config
        self.tubelet = int(getattr(cfg, "tubelet_size", 2))
        self.patch = int(getattr(cfg, "patch_size", 16))
        self.crop = int(getattr(cfg, "crop_size", 256))
        self.latent_dim = int(getattr(cfg, "hidden_size", 1024))
        self.pool = pool
        self.n_tokens = pool[0] * pool[1]

    @torch.no_grad()
    def encode(self, frames: torch.Tensor) -> torch.Tensor:
        b, t, c, h, w = frames.shape
        t2 = (t // self.tubelet) * self.tubelet
        x = frames[:, :t2]
        videos = [(v.permute(0, 2, 3, 1).cpu().numpy() * 255).astype("uint8") for v in x]
        inputs = self.processor(videos, return_tensors="pt").to(self.device)
        with torch.autocast("cuda", dtype=self.dtype, enabled=self.device.type == "cuda"):
            feats = self.model.get_vision_features(**inputs)  # (B, T'*N, D) [verify]
        g = self.crop // self.patch
        tp = t2 // self.tubelet
        z = feats.float().reshape(b, tp, g * g, self.latent_dim)
        return pool_tokens(z, (g, g), self.pool)


def get_encoder(kind: str = "auto", **kw: object) -> VideoEncoder:
    if kind == "tiny":
        return TinyEncoder(**kw)  # type: ignore[arg-type]
    if kind == "vjepa2" or (kind == "auto" and torch.cuda.is_available()):
        try:
            return HfVjepa2Encoder(**kw)  # type: ignore[arg-type]
        except Exception as e:  # pragma: no cover - depends on downloads
            if kind == "vjepa2":
                raise
            print(f"[world2.jepa] V-JEPA 2 unavailable ({e}); falling back to TinyEncoder")
    return TinyEncoder()
