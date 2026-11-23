"""Splat renderers behind one protocol: ``GsplatRenderer`` (CUDA) and ``CpuSplatRenderer`` (tests).

Both return ``RenderOutput`` with ``rgb`` (H,W,D) in [0,1] (D = 3 or the width of ``colors``),
``depth`` (H,W) expected depth along the camera z axis, and ``alpha`` (H,W) accumulated opacity.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
import torch

from world2.common.camera import Camera
from world2.recon.gaussians import GaussianSet, quat_to_rotmat_t


@dataclass
class RenderOutput:
    rgb: np.ndarray
    depth: np.ndarray
    alpha: np.ndarray

    @property
    def rgb_u8(self) -> np.ndarray:
        return np.clip(self.rgb * 255 + 0.5, 0, 255).astype(np.uint8)


class SplatRenderer(Protocol):
    def render(
        self,
        gs: GaussianSet,
        cam: Camera,
        *,
        colors: torch.Tensor | None = None,
        background: torch.Tensor | np.ndarray | None = None,
    ) -> RenderOutput: ...

    def render_torch(
        self,
        gs: GaussianSet,
        cam: Camera,
        *,
        colors: torch.Tensor | None = None,
        background: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]: ...


def _bg(background: torch.Tensor | np.ndarray | None, d: int, device: torch.device) -> torch.Tensor:
    if background is None:
        return torch.zeros(d, device=device)
    b = torch.as_tensor(
        np.asarray(background) if not isinstance(background, torch.Tensor) else background,
        dtype=torch.float32,
        device=device,
    )
    return b.reshape(-1)[:d] if b.numel() >= d else b.reshape(-1).expand(d).clone()


def composite_background(rgb: torch.Tensor, alpha: torch.Tensor, bg: torch.Tensor) -> torch.Tensor:
    """``rgb (H,W,D)`` premultiplied by ``alpha (H,W)`` over a constant background ``bg (D,)``.

    Done here instead of through gsplat's ``backgrounds=`` argument: gsplat 1.5.3's
    ``rasterize_to_pixels`` asserts ``backgrounds.shape == (channels,)`` when ``packed=True``
    (its ``image_dims`` is empty for packed inputs), so any background tensor fails there.
    """
    return rgb + (1.0 - alpha)[..., None] * bg[None, None, :]


class CpuSplatRenderer:
    """Exact (untiled) EWA splatting in torch; fine for ≤ ~20k Gaussians at ≤ ~200 px."""

    def __init__(
        self, near: float = 0.05, max_elements: int = 4_000_000, device: str = "cpu", *, eps2d: float = 0.3
    ) -> None:
        if not np.isfinite(eps2d) or eps2d < 0:
            raise ValueError("eps2d must be finite and nonnegative")
        self.eps2d = float(eps2d)
        self.near = near
        self.max_elements = max_elements
        self.device = torch.device(device)

    def render_torch(
        self,
        gs: GaussianSet,
        cam: Camera,
        *,
        colors: torch.Tensor | None = None,
        background: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dev = self.device
        gs = gs.to(dev)
        n = len(gs)
        H, W = cam.h, cam.w
        col = gs.colors_rgb() if colors is None else colors.to(dev).float()
        D = col.shape[1]
        bg = _bg(background, D, dev)
        if n == 0:
            return bg.expand(H, W, D).clone(), torch.zeros(H, W, device=dev), torch.zeros(H, W, device=dev)
        R = torch.as_tensor(cam.R, dtype=torch.float32, device=dev)
        t = torch.as_tensor(cam.t, dtype=torch.float32, device=dev)
        fx, fy, cx, cy = (float(v) for v in (cam.fx, cam.fy, cam.cx, cam.cy))
        mc = gs.means @ R.T + t
        z = mc[:, 2]
        zc = z.clamp_min(self.near)
        # 3D covariance → camera → 2D
        Rq = quat_to_rotmat_t(gs.quats)
        M = Rq * gs.scales[:, None, :]
        cov3 = M @ M.transpose(1, 2)
        covc = R[None] @ cov3 @ R.T[None]
        limx = 1.3 * (W / (2 * fx))
        limy = 1.3 * (H / (2 * fy))
        tx = (mc[:, 0] / zc).clamp(-limx, limx) * zc
        ty = (mc[:, 1] / zc).clamp(-limy, limy) * zc
        J = torch.zeros(n, 2, 3, device=dev)
        J[:, 0, 0] = fx / zc
        J[:, 0, 2] = -fx * tx / zc**2
        J[:, 1, 1] = fy / zc
        J[:, 1, 2] = -fy * ty / zc**2
        cov2 = J @ covc @ J.transpose(1, 2)
        a = cov2[:, 0, 0] + self.eps2d
        b = cov2[:, 0, 1]
        c = cov2[:, 1, 1] + self.eps2d
        det = (a * c - b * b).clamp_min(1e-12)
        ca, cb, cc = c / det, -b / det, a / det
        mid = 0.5 * (a + c)
        lam = mid + torch.sqrt((mid * mid - det).clamp_min(0.1))
        radius = torch.ceil(3.0 * torch.sqrt(lam))
        u = fx * mc[:, 0] / zc + cx
        v = fy * mc[:, 1] / zc + cy
        valid = (z > self.near) & (u + radius > 0) & (u - radius < W) & (v + radius > 0) & (v - radius < H)
        idx = torch.nonzero(valid, as_tuple=False).flatten()
        if idx.numel() == 0:
            return bg.expand(H, W, D).clone(), torch.zeros(H, W, device=dev), torch.zeros(H, W, device=dev)
        order = idx[torch.argsort(z[idx], stable=True)]
        u, v, z = u[order], v[order], z[order]
        ca, cb, cc, radius = ca[order], cb[order], cc[order], radius[order]
        opac = gs.opacities[order]
        col = col[order]
        nv = order.numel()
        ys, xs = torch.meshgrid(torch.arange(H, device=dev) + 0.5, torch.arange(W, device=dev) + 0.5, indexing="ij")
        px = xs.reshape(-1)
        py = ys.reshape(-1)
        P = px.numel()
        chunk = max(64, min(P, self.max_elements // max(nv, 1)))
        rgb = torch.empty(P, D, device=dev)
        depth = torch.empty(P, device=dev)
        acc = torch.empty(P, device=dev)
        for s in range(0, P, chunk):
            e = min(P, s + chunk)
            dx = px[None, s:e] - u[:, None]
            dy = py[None, s:e] - v[:, None]
            power = -0.5 * (ca[:, None] * dx * dx + cc[:, None] * dy * dy) - cb[:, None] * dx * dy
            alpha = (opac[:, None] * torch.exp(power)).clamp(max=0.99)
            alpha = torch.where(
                (power > 0) | (alpha < 1 / 255) | (dx.abs() > radius[:, None]) | (dy.abs() > radius[:, None]),
                torch.zeros_like(alpha),
                alpha,
            )
            trans = torch.cumprod(1 - alpha, dim=0)
            t_excl = torch.cat([torch.ones(1, e - s, device=dev), trans[:-1]], 0)
            wgt = alpha * t_excl
            rgb[s:e] = wgt.T @ col
            a_sum = wgt.sum(0)
            acc[s:e] = a_sum
            depth[s:e] = (wgt * z[:, None]).sum(0) / a_sum.clamp_min(1e-6)
        rgb = rgb + (1 - acc)[:, None] * bg[None, :]
        return rgb.reshape(H, W, D), depth.reshape(H, W), acc.reshape(H, W)

    def render(
        self,
        gs: GaussianSet,
        cam: Camera,
        *,
        colors: torch.Tensor | None = None,
        background: torch.Tensor | np.ndarray | None = None,
    ) -> RenderOutput:
        with torch.no_grad():
            bgt = None if background is None else torch.as_tensor(np.asarray(background), dtype=torch.float32)
            rgb, depth, acc = self.render_torch(gs, cam, colors=colors, background=bgt)
        return RenderOutput(rgb.cpu().numpy(), depth.cpu().numpy(), acc.cpu().numpy())


class GsplatRenderer:
    """gsplat.rasterization wrapper (CUDA). Imported lazily so CPU environments never need gsplat."""

    def __init__(self, device: str = "cuda", packed: bool = True, *, eps2d: float = 0.3) -> None:
        if not np.isfinite(eps2d) or eps2d < 0:
            raise ValueError("eps2d must be finite and nonnegative")
        self.eps2d = float(eps2d)
        self.device = torch.device(device)
        self.packed = packed

    def render_torch(
        self,
        gs: GaussianSet,
        cam: Camera,
        *,
        colors: torch.Tensor | None = None,
        background: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        from gsplat import rasterization  # type: ignore[import-not-found]

        dev = self.device
        gs = gs.to(dev)
        if colors is None:
            col = torch.cat([gs.sh0, gs.shN], 1)
            sh_degree: int | None = gs.sh_degree
            D = 3
        else:
            col = colors.to(dev).float()
            sh_degree = None
            D = col.shape[1]
        bg = _bg(background, D, dev)
        viewmat = torch.as_tensor(cam.viewmat, dtype=torch.float32, device=dev)[None]
        K = torch.as_tensor(cam.K, dtype=torch.float32, device=dev)[None]
        out, alphas, _info = rasterization(
            gs.means,
            gs.quats,
            gs.scales,
            gs.opacities,
            col,
            viewmat,
            K,
            cam.w,
            cam.h,
            sh_degree=sh_degree,
            render_mode="RGB+ED",
            packed=self.packed,
            eps2d=self.eps2d,
        )
        alpha = alphas[0, ..., 0]
        rgb = composite_background(out[0, ..., :D], alpha, bg)
        depth = out[0, ..., D]
        return rgb, depth, alpha

    def render(
        self,
        gs: GaussianSet,
        cam: Camera,
        *,
        colors: torch.Tensor | None = None,
        background: torch.Tensor | np.ndarray | None = None,
    ) -> RenderOutput:
        with torch.no_grad():
            bgt = None if background is None else torch.as_tensor(np.asarray(background), dtype=torch.float32)
            rgb, depth, acc = self.render_torch(gs, cam, colors=colors, background=bgt)
        return RenderOutput(rgb.float().cpu().numpy(), depth.float().cpu().numpy(), acc.float().cpu().numpy())


def gsplat_available() -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        import gsplat  # type: ignore[import-not-found]  # noqa: F401
    except Exception:
        return False
    return True


def get_renderer(kind: str = "auto", *, eps2d: float = 0.3) -> SplatRenderer:
    if kind == "cpu":
        return CpuSplatRenderer(eps2d=eps2d)
    if kind == "gsplat" or (kind == "auto" and gsplat_available()):
        return GsplatRenderer(eps2d=eps2d)
    if kind == "auto":
        return CpuSplatRenderer(eps2d=eps2d)
    raise ValueError(f"unknown renderer kind {kind!r}")


def seg_from_channels(
    rgb: np.ndarray, ids: list[int], alpha: np.ndarray | None = None, min_alpha: float = 0.2
) -> np.ndarray:
    """One-hot channel render → int16 label map (ids[k] for channel k; -1 where nothing was hit)."""
    k = rgb.argmax(-1)
    lab = np.asarray(ids, dtype=np.int16)[k]
    if alpha is not None:
        lab = np.where(alpha < min_alpha, -1, lab)
    return lab.astype(np.int16)
