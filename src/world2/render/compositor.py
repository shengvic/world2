"""One-call compositing: background + moved object Gaussians + robot Gaussians → rgb/depth/proxy/seg."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from world2.common.camera import Camera
from world2.common.io import save_json, save_npz, write_mp4
from world2.common.se3 import invert, pose_to_matrix
from world2.proxy.program import RobotSpec, SceneProgram
from world2.recon.gaussians import GaussianSet
from world2.render.backend import RenderOutput, SplatRenderer, seg_from_channels
from world2.render.mesh2splat import program_to_gaussians
from world2.sim.robots import robot_gaussians
from world2.sim.rollout import Rollout

ROBOT_ID = -2


@dataclass
class Frame:
    rgb: np.ndarray | None = None
    depth: np.ndarray | None = None
    proxy: np.ndarray | None = None
    seg: np.ndarray | None = None


@dataclass
class SceneAssets:
    program: SceneProgram
    background: GaussianSet
    dynamic: dict[int, GaussianSet]  # local frames
    proxy_background: GaussianSet
    proxy_dynamic: dict[int, GaussianSet]
    robot: GaussianSet | None = None
    robot_proxy: GaussianSet | None = None
    channel_ids: list[int] = field(default_factory=list)

    @classmethod
    def from_program(
        cls,
        program: SceneProgram,
        splats: GaussianSet | None = None,
        robot: RobotSpec | None = None,
        spacing: float = 0.1,
        textured: bool = True,
        *,
        proxy: bool = True,
    ) -> SceneAssets:
        """``splats`` = reconstructed Gaussians with object ids (world frame at the program's poses).
        Without them the program's own box appearance is used (synthetic scenes). ``proxy=False`` skips the
        proxy Gaussians (no ``proxy`` render mode then; the critic pair clips render ``rgb`` only)."""
        gs = (
            splats
            if splats is not None
            else program_to_gaussians(program, spacing=spacing, mode="object", textured=textured)
        )
        proxy_gs = (
            program_to_gaussians(program, spacing=spacing, mode="proxy", textured=False)
            if proxy
            else gs.subset(torch.zeros(len(gs), dtype=torch.bool))
        )
        dyn_ids = [o.id for o in program.dynamic_objects()]
        is_dyn = torch.zeros(len(gs), dtype=torch.bool)
        is_dyn_p = torch.zeros(len(proxy_gs), dtype=torch.bool)
        dynamic: dict[int, GaussianSet] = {}
        proxy_dynamic: dict[int, GaussianSet] = {}
        for oid in dyn_ids:
            o = program.object_by_id(oid)
            T_inv = invert(pose_to_matrix(np.asarray(o.pose.pos), np.asarray(o.pose.quat)))
            sel = gs.object_ids == oid
            selp = proxy_gs.object_ids == oid
            is_dyn |= sel
            is_dyn_p |= selp
            if int(sel.sum()) > 0:
                # Internal pose updates move geometry. The SH coefficients stay in the world basis.
                dynamic[oid] = gs.subset(sel).transformed(T_inv, rotate_sh=False)
            if proxy:
                proxy_dynamic[oid] = proxy_gs.subset(selp).transformed(T_inv, rotate_sh=False)
        robot = robot if robot is not None else (program.robots[0] if program.robots else None)
        rob = robp = None
        if robot is not None and robot.model.startswith("builtin:"):
            rob = robot_gaussians(robot, spacing=min(spacing, 0.08))
            robp = robot_gaussians(robot, spacing=min(spacing, 0.08), mode="proxy") if proxy else None
        ids = [o.id for o in program.objects] + ([ROBOT_ID] if rob is not None else [])
        return cls(program, gs.subset(~is_dyn), dynamic, proxy_gs.subset(~is_dyn_p), proxy_dynamic, rob, robp, ids)

    def _assemble(
        self,
        proxy: bool,
        obj_poses: dict[int, tuple[np.ndarray, np.ndarray]],
        robot_pose: tuple[np.ndarray, np.ndarray] | None,
    ) -> GaussianSet:
        parts = [self.proxy_background if proxy else self.background]
        dyn = self.proxy_dynamic if proxy else self.dynamic
        for oid, local in dyn.items():
            if oid in obj_poses:
                pos, quat = obj_poses[oid]
            else:
                o = self.program.object_by_id(oid)
                pos, quat = np.asarray(o.pose.pos), np.asarray(o.pose.quat)
            parts.append(local.transformed(pose_to_matrix(pos, quat), rotate_sh=False))
        rob = self.robot_proxy if proxy else self.robot
        if rob is not None and robot_pose is not None:
            parts.append(rob.transformed(pose_to_matrix(robot_pose[0], robot_pose[1]), rotate_sh=False))
        return GaussianSet.concat(parts)

    def to(self, device: torch.device | str) -> SceneAssets:
        """Move every Gaussian set to ``device`` (once per stage, so per-frame assembly never
        touches the host: at 600k Gaussians the CPU concat + copies cost ≈ 0.8 s per frame)."""
        return SceneAssets(
            self.program,
            self.background.to(device),
            {k: v.to(device) for k, v in self.dynamic.items()},
            self.proxy_background.to(device),
            {k: v.to(device) for k, v in self.proxy_dynamic.items()},
            None if self.robot is None else self.robot.to(device),
            None if self.robot_proxy is None else self.robot_proxy.to(device),
            list(self.channel_ids),
        )

    def _onehot(self, gs: GaussianSet) -> torch.Tensor:
        """One channel per id in ``channel_ids`` (+ channel 0 for everything else), built with a
        lookup table on the Gaussians' device (no Python loop over the ids)."""
        ids = gs.object_ids
        lo = int(min([-1, *self.channel_ids, int(ids.min())] if len(ids) else [-1, *self.channel_ids]))
        hi = int(max([-1, *self.channel_ids, int(ids.max())] if len(ids) else [-1, *self.channel_ids]))
        lut = torch.zeros(hi - lo + 1, dtype=torch.int64, device=ids.device)
        for k, oid in enumerate(self.channel_ids):
            lut[oid - lo] = k + 1
        chan = lut[ids - lo]
        return torch.nn.functional.one_hot(chan, num_classes=len(self.channel_ids) + 1).float()


def compose(
    assets: SceneAssets,
    obj_poses: dict[int, tuple[np.ndarray, np.ndarray]],
    robot_pose: tuple[np.ndarray, np.ndarray] | None,
    cam: Camera,
    renderer: SplatRenderer,
    modes: tuple[str, ...] = ("rgb", "depth", "proxy", "seg"),
    background: np.ndarray | None = None,
) -> Frame:
    frame = Frame()
    bg = np.array([0.9, 0.9, 0.9]) if background is None else background
    if "rgb" in modes or "depth" in modes or "seg" in modes:
        gs = assets._assemble(False, obj_poses, robot_pose)
        if "rgb" in modes or "depth" in modes:
            out: RenderOutput = renderer.render(gs, cam, background=bg)
            frame.rgb = out.rgb
            frame.depth = out.depth
        if "seg" in modes:
            seg = renderer.render(gs, cam, colors=assets._onehot(gs))
            frame.seg = seg_from_channels(seg.rgb, [-1, *assets.channel_ids], seg.alpha)
    if "proxy" in modes:
        if len(assets.proxy_background) == 0 and not assets.proxy_dynamic:
            raise ValueError("compose: these assets were built with proxy=False")
        gp = assets._assemble(True, obj_poses, robot_pose)
        frame.proxy = renderer.render(gp, cam, background=np.array([0.19, 0.2, 0.23])).rgb
    return frame


def poses_from_rollout(
    rollout: Rollout, k: int
) -> tuple[dict[int, tuple[np.ndarray, np.ndarray]], tuple[np.ndarray, np.ndarray]]:
    obj = {
        oid: (rollout.obj_pose[k, i, :3].astype(np.float64), rollout.obj_pose[k, i, 3:].astype(np.float64))
        for i, oid in enumerate(rollout.object_ids)
    }
    rb = rollout.robot_base[k].astype(np.float64)
    return obj, (rb[:3], rb[3:])


def render_rollout(
    rollout: Rollout,
    assets: SceneAssets,
    renderer: SplatRenderer,
    out_dir: Path | str,
    modes: tuple[str, ...] = ("rgb", "depth", "proxy", "seg"),
    fps: int | None = None,
) -> dict[str, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rgbs, depths, proxies, segs = [], [], [], []
    for k, cam in enumerate(rollout.cameras):
        obj_poses, robot_pose = poses_from_rollout(rollout, k)
        fr = compose(assets, obj_poses, robot_pose, cam, renderer, modes)
        if fr.rgb is not None:
            rgbs.append(fr.rgb)
        if fr.depth is not None:
            depths.append(fr.depth.astype(np.float16))
        if fr.proxy is not None:
            proxies.append(fr.proxy)
        if fr.seg is not None:
            segs.append(fr.seg)
    fps = fps or int(rollout.meta.get("fps", 12))
    paths: dict[str, Path] = {}
    if rgbs:
        paths["rgb"] = write_mp4(out / "rgb.mp4", rgbs, fps)
    if proxies:
        paths["proxy"] = write_mp4(out / "proxy.mp4", proxies, fps)
    if depths:
        save_npz(out / "depth.npz", depth=np.stack(depths))
        paths["depth"] = out / "depth.npz"
    if segs:
        save_npz(out / "seg.npz", seg=np.stack(segs).astype(np.int16))
        paths["seg"] = out / "seg.npz"
    save_json(
        out / "render_meta.json",
        {
            "fps": fps,
            "modes": list(modes),
            "w": rollout.cameras[0].w,
            "h": rollout.cameras[0].h,
            "n_frames": len(rollout.cameras),
        },
    )
    return paths
