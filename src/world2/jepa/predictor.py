"""Action-conditioned latent predictor: block-causal transformer over (step × token) sequences."""

from __future__ import annotations

import torch
import torch.nn as nn
from pydantic import BaseModel


class PredictorConfig(BaseModel):
    latent_dim: int = 64
    n_tokens: int = 16
    action_dim: int = 2
    d_model: int = 128
    n_layers: int = 3
    n_heads: int = 4
    max_steps: int = 32
    dropout: float = 0.0


def block_causal_mask(steps: int, tokens: int, device: torch.device | None = None) -> torch.Tensor:
    """True = masked. Tokens of step s attend to all tokens of steps <= s."""
    step_id = torch.arange(steps, device=device).repeat_interleave(tokens)
    return step_id[None, :] > step_id[:, None]


class ActionConditionedPredictor(nn.Module):
    def __init__(self, cfg: PredictorConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        self.in_proj = nn.Linear(cfg.latent_dim, d)
        self.action_mlp = nn.Sequential(nn.Linear(cfg.action_dim, d), nn.GELU(), nn.Linear(d, d))
        self.token_pos = nn.Parameter(torch.zeros(1, 1, cfg.n_tokens, d))
        self.step_pos = nn.Parameter(torch.zeros(1, cfg.max_steps, 1, d))
        nn.init.normal_(self.token_pos, std=0.02)
        nn.init.normal_(self.step_pos, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d,
            cfg.n_heads,
            dim_feedforward=4 * d,
            dropout=cfg.dropout,
            batch_first=True,
            norm_first=True,
            activation="gelu",
        )
        self.blocks = nn.TransformerEncoder(layer, cfg.n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.out_proj = nn.Linear(d, cfg.latent_dim)

    def forward(self, z: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """z (B,S,N,D), actions (B,S,A) applied during step s → prediction of z at step s+1, (B,S,N,D)."""
        b, s, n, _ = z.shape
        x = self.in_proj(z) + self.action_mlp(actions)[:, :, None, :] + self.token_pos + self.step_pos[:, :s]
        x = x.reshape(b, s * n, -1)
        mask = block_causal_mask(s, n, z.device)
        y = self.blocks(x, mask=mask)
        y = self.out_proj(self.norm(y)).reshape(b, s, n, -1)
        return z + y  # residual: predict the change

    @torch.no_grad()
    def rollout(self, z_ctx: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """z_ctx (B,C,N,D); actions (B,C-1+H,A). Returns predicted latents for the H future steps."""
        b, c, n, d = z_ctx.shape
        total = actions.shape[1] + 1
        h = total - c
        z = z_ctx
        preds = []
        for _ in range(h):
            s = z.shape[1]
            out = self.forward(z[:, -self.cfg.max_steps :], actions[:, max(0, s - self.cfg.max_steps) : s])
            nxt = out[:, -1:]
            preds.append(nxt)
            z = torch.cat([z, nxt], 1)
        return torch.cat(preds, 1)


def copy_last_baseline(z_ctx: torch.Tensor, horizon: int) -> torch.Tensor:
    return z_ctx[:, -1:].expand(-1, horizon, -1, -1)
