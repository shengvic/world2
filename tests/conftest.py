"""Shared fixtures: a small SimRoom rendered once per session (CPU renderer)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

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


@pytest.fixture(scope="session")
def capture_dir(tmp_path_factory: pytest.TempPathFactory, renderer: CpuSplatRenderer) -> Path:
    out = tmp_path_factory.mktemp("capture")
    room = make_simroom(SimRoomSpec(spacing=0.25, image_w=64, image_h=48, n_ring=8, n_corner=0))
    write_simroom(room, out, renderer)
    return out
