"""SimRoom: a synthetic box room with ground-truth program, cameras, Gaussians and masks.

Every CPU test runs on it: photos are CPU splat renders of a textured Gaussian version of the
room, so recon/proxy/sim/render/jepa can be exercised end to end without downloads or a GPU.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from world2.common.camera import Camera, save_cameras
from world2.common.io import save_json, save_npz, write_image
from world2.proxy.program import BoxShape, Pose, RobotSpec, Room, SceneObject, SceneProgram
from world2.recon.gaussians import GaussianSet
from world2.render.backend import SplatRenderer, seg_from_channels
from world2.render.mesh2splat import program_to_gaussians

# name, cls, size (sx, sy, sz), (x, y), yaw, mobility, colour, mass
SIMROOM_OBJECTS: list[
    tuple[str, str, tuple[float, float, float], tuple[float, float], float, str, tuple[float, float, float], float]
] = [
    ("bed", "bed", (2.0, 1.6, 0.5), (-1.8, 1.4), 0.0, "static", (0.55, 0.45, 0.75), 60.0),
    ("desk", "desk", (1.4, 0.7, 0.75), (1.9, 1.9), 0.0, "static", (0.85, 0.55, 0.40), 25.0),
    ("chair", "chair", (0.5, 0.5, 0.9), (1.9, 1.0), 0.3, "dynamic", (0.90, 0.50, 0.65), 6.0),
    ("cabinet", "cabinet", (0.8, 0.5, 1.8), (2.5, -1.9), 0.0, "static", (0.90, 0.75, 0.40), 40.0),
    ("table", "table", (1.0, 1.0, 0.45), (0.0, -0.4), 0.2, "static", (0.60, 0.80, 0.55), 15.0),
    ("sofa", "sofa", (1.8, 0.9, 0.8), (-1.9, -1.8), 0.0, "static", (0.45, 0.60, 0.85), 35.0),
    ("bin", "trash_bin", (0.3, 0.3, 0.4), (0.9, -1.9), 0.0, "dynamic", (0.65, 0.80, 0.50), 1.0),
    ("box", "box", (0.4, 0.4, 0.4), (-0.5, 1.5), 0.0, "dynamic", (0.95, 0.60, 0.30), 2.0),
]


@dataclass
class SimRoomSpec:
    width: float = 6.0
    depth: float = 5.0
    height: float = 2.8
    image_w: int = 96
    image_h: int = 72
    fov_x_deg: float = 70.0
    n_ring: int = 12
    n_corner: int = 4
    spacing: float = 0.15
    textured: bool = True
    seed: int = 0
    objects: list[str] | None = None  # subset of SIMROOM_OBJECTS names
    layout: str = "room"  # room: four walls + ceiling; open: the floor patch only (outdoor ground, ADR-009)


@dataclass
class SimRoom:
    spec: SimRoomSpec
    program: SceneProgram
    cameras: list[Camera]
    gaussians: GaussianSet  # textured "real" appearance, with object ids
    id_list: list[int] = field(default_factory=list)


def simroom_program(spec: SimRoomSpec | None = None) -> SceneProgram:
    spec = spec or SimRoomSpec()
    room = Room.rectangle(-spec.width / 2, spec.width / 2, -spec.depth / 2, spec.depth / 2, spec.height)
    if spec.layout == "open":
        room = Room.open_ground(room.floor_polygon)
    objects: list[SceneObject] = []
    for i, (name, cls, size, xy, yaw, mobility, color, mass) in enumerate(SIMROOM_OBJECTS):
        if spec.objects is not None and name not in spec.objects:
            continue
        objects.append(
            SceneObject(
                id=i,
                name=name,
                cls=cls,
                shape=BoxShape(size=list(size)),
                pose=Pose.from_yaw([xy[0], xy[1], size[2] / 2], yaw),
                mass=mass,
                mobility=mobility,  # type: ignore[arg-type]
                color=list(color),
                source="synthetic",
            )
        )
    robot = RobotSpec(name="robot", model="builtin:diffdrive", pose=Pose.from_yaw([1.0, 0.6, 0.15], np.pi), radius=0.3)
    return SceneProgram(name="simroom", room=room, objects=objects, robots=[robot], meta={"synthetic": True})


def simroom_cameras(spec: SimRoomSpec | None = None) -> list[Camera]:
    spec = spec or SimRoomSpec()
    cams: list[Camera] = []
    rx, ry = 0.38 * spec.width, 0.36 * spec.depth
    target = np.array([0.0, 0.0, 0.8])
    for i in range(spec.n_ring):
        a = 2 * np.pi * i / spec.n_ring
        eye = np.array([rx * np.cos(a), ry * np.sin(a), 1.5])
        cams.append(Camera.look_at(f"ring_{i:02d}", eye, target, spec.image_w, spec.image_h, spec.fov_x_deg))
    corners = [(1, 1), (-1, 1), (-1, -1), (1, -1)]
    for i in range(spec.n_corner):
        sx, sy = corners[i % 4]
        eye = np.array([sx * 0.44 * spec.width, sy * 0.42 * spec.depth, 2.2])
        cams.append(
            Camera.look_at(
                f"corner_{i:02d}", eye, np.array([0.0, 0.0, 0.5]), spec.image_w, spec.image_h, spec.fov_x_deg
            )
        )
    return cams


def make_simroom(spec: SimRoomSpec | None = None) -> SimRoom:
    spec = spec or SimRoomSpec()
    program = simroom_program(spec)
    cams = simroom_cameras(spec)
    gs = program_to_gaussians(program, spacing=spec.spacing, mode="object", textured=spec.textured, seed=spec.seed)
    return SimRoom(spec, program, cams, gs, [o.id for o in program.objects])


def id_colors(gs: GaussianSet, ids: list[int]) -> torch.Tensor:
    """One-hot colour channels: channel 0 = background (-1), channel k = ids[k-1]."""
    lut = {oid: k + 1 for k, oid in enumerate(ids)}
    chan = torch.zeros(len(gs), dtype=torch.int64)
    for i, oid in enumerate(gs.object_ids.tolist()):
        chan[i] = lut.get(oid, 0)
    return torch.nn.functional.one_hot(chan, num_classes=len(ids) + 1).float()


def render_views(
    gs: GaussianSet,
    cams: list[Camera],
    renderer: SplatRenderer,
    ids: list[int] | None = None,
    background: np.ndarray | None = None,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray] | None]:
    """RGB, depth and (optionally) id label maps for every camera."""
    rgbs: list[np.ndarray] = []
    depths: list[np.ndarray] = []
    segs: list[np.ndarray] | None = [] if ids is not None else None
    onehot = id_colors(gs, ids) if ids is not None else None
    for cam in cams:
        out = renderer.render(gs, cam, background=background)
        rgbs.append(out.rgb)
        depths.append(out.depth)
        if segs is not None and onehot is not None:
            seg = renderer.render(gs, cam, colors=onehot)
            segs.append(seg_from_channels(seg.rgb, [-1, *list(ids or [])], seg.alpha))
    return rgbs, depths, segs


def write_simroom(room: SimRoom, out_dir: Path, renderer: SplatRenderer) -> dict[str, Path]:
    """Write the capture-stage artifacts (frames + cameras.json) plus GT program/masks/splats."""
    out_dir = Path(out_dir)
    frames = out_dir / "frames" / "images"
    frames.mkdir(parents=True, exist_ok=True)
    rgbs, depths, segs = render_views(
        room.gaussians, room.cameras, renderer, room.id_list, background=np.array([0.9, 0.9, 0.9])
    )
    for cam, rgb in zip(room.cameras, rgbs, strict=True):
        write_image(frames / f"{cam.name}.png", rgb)
    save_cameras(out_dir / "cameras.json", room.cameras)
    gt = out_dir / "gt"
    gt.mkdir(exist_ok=True)
    room.program.save(gt / "scene_program.json")
    room.gaussians.save_pt(gt / "splats.pt")
    assert segs is not None
    save_npz(gt / "masks.npz", **{cam.name: seg for cam, seg in zip(room.cameras, segs, strict=True)})
    save_npz(gt / "depth.npz", **{cam.name: d.astype(np.float32) for cam, d in zip(room.cameras, depths, strict=True)})
    save_json(
        out_dir / "frames" / "meta.json",
        {
            "source": "simroom",
            "fps": None,
            "n_frames": len(room.cameras),
            "w": room.spec.image_w,
            "h": room.spec.image_h,
        },
    )
    return {"frames": frames, "cameras": out_dir / "cameras.json", "gt": gt}
