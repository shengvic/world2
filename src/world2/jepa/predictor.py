"""Action-conditioned latent predictor: block-causal transformer over (step × token) sequences,
with an auxiliary pose head that regresses the robot pose relative to the sequence's first step."""

from __future__ import annotations

import torch
import torch.nn as nn
from pydantic import BaseModel

POSE_DIM = 4  # (dx, dy, sin Δyaw, cos Δyaw) relative to step 0, in step 0's robot frame


class PredictorConfig(BaseModel):
    latent_dim: int = 64
    n_tokens: int = 16
    action_dim: int = 2
    d_model: int = 128
    n_layers: int = 3
    n_heads: int = 4
    max_steps: int = 32
    dropout: float = 0.0
    pose_head: bool = True  # auxiliary metric pose head (checkpoints before 2026-11-06 have none)
    blocked_head: bool = (
        True  # "this step's action is blocked" logit (ADR-013; checkpoints before 2026-11-08 have none)
    )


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
        # pose head: mean over the step's tokens → (dx, dy, sin, cos) of step s+1 relative to step 0
        self.pose_head: nn.Module | None = (
            nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, POSE_DIM)) if cfg.pose_head else None
        )
        # blocked-step head: mean over the step's tokens → logit of "the action of step s is blocked"
        # (the robot stands still under it; the pose head's label then carries zero translation)
        self.blocked_head: nn.Module | None = (
            nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1)) if cfg.blocked_head else None
        )

    def forward_heads(
        self, z: torch.Tensor, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """z (B,S,N,D), actions (B,S,A) applied during step s → (prediction of z at step s+1 (B,S,N,D),
        pose of step s+1 relative to step 0 (B,S,4) or None without a pose head, blocked logit of
        step s's action (B,S) or None without a blocked head)."""
        b, s, n, _ = z.shape
        x = self.in_proj(z) + self.action_mlp(actions)[:, :, None, :] + self.token_pos + self.step_pos[:, :s]
        x = x.reshape(b, s * n, -1)
        mask = block_causal_mask(s, n, z.device)
        h = self.norm(self.blocks(x, mask=mask)).reshape(b, s, n, -1)
        y = self.out_proj(h)
        hm = h.mean(dim=2)
        pose = self.pose_head(hm) if self.pose_head is not None else None
        blocked = self.blocked_head(hm)[..., 0] if self.blocked_head is not None else None
        return z + y, pose, blocked  # residual: predict the change

    def forward_with_pose(self, z: torch.Tensor, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        """``forward_heads`` without the blocked logit."""
        pred, pose, _blocked = self.forward_heads(z, actions)
        return pred, pose

    def forward(self, z: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """z (B,S,N,D), actions (B,S,A) applied during step s → prediction of z at step s+1, (B,S,N,D)."""
        return self.forward_heads(z, actions)[0]

    @torch.no_grad()
    def rollout_heads(
        self, z_ctx: torch.Tensor, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """z_ctx (B,C,N,D); actions (B,C-1+H,A). Returns the predicted latents of the H future steps
        (B,H,N,D), their poses (B,H,4) relative to the first context step (None without a pose
        head) and the blocked logits (B,H) of the H actions that produce them (None without a
        blocked head). Sequences longer than ``max_steps`` are truncated from the front, which moves
        the pose reference to the first kept step."""
        b, c, n, d = z_ctx.shape
        total = actions.shape[1] + 1
        h = total - c
        z = z_ctx
        preds = []
        poses = []
        blocks = []
        for _ in range(h):
            s = z.shape[1]
            out, pose, blocked = self.forward_heads(
                z[:, -self.cfg.max_steps :], actions[:, max(0, s - self.cfg.max_steps) : s]
            )
            nxt = out[:, -1:]
            preds.append(nxt)
            if pose is not None:
                poses.append(pose[:, -1:])
            if blocked is not None:
                blocks.append(blocked[:, -1:])
            z = torch.cat([z, nxt], 1)
        return (
            torch.cat(preds, 1),
            torch.cat(poses, 1) if poses else None,
            torch.cat(blocks, 1) if blocks else None,
        )

    @torch.no_grad()
    def rollout_with_pose(self, z_ctx: torch.Tensor, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        """``rollout_heads`` without the blocked logits."""
        pred, pose, _blocked = self.rollout_heads(z_ctx, actions)
        return pred, pose

    @torch.no_grad()
    def rollout(self, z_ctx: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """z_ctx (B,C,N,D); actions (B,C-1+H,A). Returns predicted latents for the H future steps."""
        return self.rollout_with_pose(z_ctx, actions)[0]


def copy_last_baseline(z_ctx: torch.Tensor, horizon: int) -> torch.Tensor:
    return z_ctx[:, -1:].expand(-1, horizon, -1, -1)


def relative_pose(pose_xy_yaw: torch.Tensor, ref: torch.Tensor | None = None) -> torch.Tensor:
    """World poses (..., S, 3) = (x, y, yaw) → (..., S, 4) = (dx, dy, sin Δyaw, cos Δyaw) expressed
    in the frame of ``ref`` (..., 3) (default: the first pose of each sequence)."""
    r = pose_xy_yaw[..., 0, :] if ref is None else ref
    dxy = pose_xy_yaw[..., :2] - r[..., None, :2]
    c, s = torch.cos(r[..., None, 2]), torch.sin(r[..., None, 2])
    dx = c * dxy[..., 0] + s * dxy[..., 1]
    dy = -s * dxy[..., 0] + c * dxy[..., 1]
    dyaw = pose_xy_yaw[..., 2] - r[..., None, 2]
    return torch.stack([dx, dy, torch.sin(dyaw), torch.cos(dyaw)], dim=-1)


def pose_errors(pred: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-element position error (m) and absolute heading error (rad) of relative poses (..., 4)."""
    pos = (pred[..., :2] - target[..., :2]).norm(dim=-1)
    yaw_p = torch.atan2(pred[..., 2], pred[..., 3])
    yaw_t = torch.atan2(target[..., 2], target[..., 3])
    dyaw = torch.remainder(yaw_p - yaw_t + torch.pi, 2 * torch.pi) - torch.pi
    return pos, dyaw.abs()
