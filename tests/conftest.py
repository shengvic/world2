"""Shared fixtures: a small SimRoom rendered once per session (CPU renderer)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
import torch

from world2.capture.synthetic import SimRoom, SimRoomSpec, make_simroom, render_views, write_simroom
from world2.common.camera import Camera
from world2.proxy.program import SceneProgram
from world2.proxy.segment import SyntheticSegmenter, ViewMasks
from world2.recon.gaussians import GaussianSet
from world2.render.backend import CpuSplatRenderer


@dataclass
class RenderedRoom:
    room: SimRoom
    rgbs: list[np.ndarray]
    depths: list[np.ndarray]
    segs: list[np.ndarray]
    views: list[ViewMasks]

    @property
    def cameras(self) -> list[Camera]:
        return self.room.cameras


@pytest.fixture(scope="session")
def renderer() -> CpuSplatRenderer:
    return CpuSplatRenderer()


@pytest.fixture(scope="session")
def simroom() -> SimRoom:
    return make_simroom(SimRoomSpec(spacing=0.2, image_w=96, image_h=72, n_ring=12, n_corner=4))


@pytest.fixture(scope="session")
def rendered(simroom: SimRoom, renderer: CpuSplatRenderer) -> RenderedRoom:
    rgbs, depths, segs = render_views(
        simroom.gaussians, simroom.cameras, renderer, simroom.id_list, background=np.array([0.9, 0.9, 0.9])
    )
    names = {o.id: o.cls for o in simroom.program.objects}
    seg = SyntheticSegmenter({c.name: s for c, s in zip(simroom.cameras, segs, strict=True)}, names=names, shuffle=True)
    views = [seg.segment(rgb, c.name) for c, rgb in zip(simroom.cameras, rgbs, strict=True)]
    return RenderedRoom(simroom, rgbs, depths, segs, views)


EDIT_OBJECTS = ["table", "bin", "box", "chair", "cabinet"]


def _edit_room(spec: SimRoomSpec) -> tuple[SimRoomSpec, SceneProgram, GaussianSet]:
    room = make_simroom(spec)
    return spec, room.program, room.gaussians


@pytest.fixture(scope="session")
def edit_room() -> tuple[SimRoomSpec, SceneProgram, GaussianSet]:
    """S3 edit tests (ruling 23): IDs chair 2, cabinet 3, table 4, bin 6, box 7; 3,696 Gaussians; not rendered."""
    return _edit_room(SimRoomSpec(spacing=0.25, image_w=48, image_h=36, n_ring=4, n_corner=0, objects=EDIT_OBJECTS))


@pytest.fixture(scope="session")
def edit_room_fine() -> tuple[SimRoomSpec, SceneProgram, GaussianSet]:
    """The finer S3 room of the two A6 tests (ruling 23): 9,624 Gaussians; not rendered."""
    return _edit_room(SimRoomSpec(spacing=0.15, image_w=64, image_h=48, n_ring=8, n_corner=0, objects=EDIT_OBJECTS))


def add_interior_gaussians(splats: GaussianSet, program: SceneProgram, oid: int, n: int, seed: int) -> GaussianSet:
    """``splats`` plus ``n`` Gaussians of object ``oid`` uniform inside its box shrunk by 10 % (ruling 28).

    Means are drawn in the object frame with ``np.random.default_rng(seed)``; quats, scale, opacity and
    colour are copied from the object's first row. The new rows are appended at the end; the input is not mutated.
    """
    obj = program.object_by_id(oid)
    first = int(torch.nonzero(splats.object_ids == oid)[0, 0])
    half = np.asarray(obj.bbox_size(), dtype=np.float64) / 2 * 0.9
    local = np.random.default_rng(seed).uniform(-half, half, size=(n, 3))
    T = obj.pose.matrix()
    means = torch.as_tensor(local @ T[:3, :3].T + T[:3, 3], dtype=torch.float32)
    row = splats.subset(torch.tensor([first]))
    extra = GaussianSet(
        means,
        row.quats.expand(n, 4).clone(),
        row.scales_log.expand(n, 3).clone(),
        row.opacities_logit.expand(n).clone(),
        row.sh0.expand(n, 1, 3).clone(),
        row.shN.expand(n, *row.shN.shape[1:]).clone(),
        torch.full((n,), oid, dtype=splats.object_ids.dtype),
    )
    out = GaussianSet.concat([splats, extra])
    out.meta = dict(splats.meta)
    return out


@pytest.fixture
def add_interior() -> Callable[[GaussianSet, SceneProgram, int, int, int], GaussianSet]:
    return add_interior_gaussians


@pytest.fixture(scope="session")
def capture_dir(tmp_path_factory: pytest.TempPathFactory, renderer: CpuSplatRenderer) -> Path:
    out = tmp_path_factory.mktemp("capture")
    room = make_simroom(SimRoomSpec(spacing=0.25, image_w=64, image_h=48, n_ring=8, n_corner=0))
    write_simroom(room, out, renderer)
    return out


def write_proxy_artifact(root: Path, program: SceneProgram, splats: GaussianSet, scene: str = "simroom") -> Path:
    """A finished ``proxy`` stage under the workspace ``root`` (F2): ``scene_program.json``, ``splats.pt`` and a
    ``done`` manifest from ``write_manifest`` (so it has ``commit`` and ``finished``). Returns the stage dir."""
    from world2.common.paths import Workspace
    from world2.kaggle.artifacts import write_manifest

    d = Workspace(root).stage_dir("proxy", scene)
    program.save(d / "scene_program.json")
    splats.save_pt(d / "splats.pt")
    write_manifest(d, "proxy", scene, "done", {}, [])
    return d


@pytest.fixture(scope="session")
def proxy_artifact() -> Callable[[Path, SceneProgram, GaussianSet, str], Path]:
    return write_proxy_artifact
