"""S6 geometry and COLMAP wiring. pycolmap is loaded only inside capture workers."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from world2.capture.views import ViewIndex
    from world2.common.camera import Camera


def rotation(yaw_deg: float, pitch_deg: float) -> np.ndarray:
    """From the zero-yaw level view to a cut view. OpenCV camera axes, positive pitch looks up."""
    yaw, pitch = np.deg2rad([yaw_deg, pitch_deg])
    c, s = np.cos(yaw), np.sin(yaw)
    h, v = np.cos(pitch), np.sin(pitch)
    return np.array([[c, 0, -s], [v * s, h, v * c], [h * s, -v, h * c]])


def pairs(index: ViewIndex) -> list[tuple[str, str]]:
    """Bounded pair graph in retained frame order, including wrap-around and adjacent rings."""
    angles = list(index.layout.angles())
    rings: dict[float, list[int]] = defaultdict(list)
    for i, (_, pitch) in enumerate(angles):
        rings[pitch].append(i)
    neighbours: list[tuple[int, int]] = []
    previous: list[int] = []
    for pitch in sorted(rings, reverse=True):
        row = rings[pitch]
        if len(row) > 1:
            neighbours.extend((i, row[j - 1]) for j, i in enumerate(row))
        if previous:
            # Match every member of the denser ring to the closest yaw in the adjacent ring.
            dense, sparse = sorted((row, previous), key=len, reverse=True)
            for i in dense:
                closest = min(sparse, key=lambda j: abs((angles[i][0] - angles[j][0] + 180) % 360 - 180))
                neighbours.append((i, closest))
        previous = row
    groups: dict[int, dict[int, str]] = defaultdict(dict)
    for name, view in index.frames.items():
        groups[index.group(name)[1]][view.view] = name
    result = set()
    ordered = [groups[i] for i in sorted(groups)]
    for i, views in enumerate(ordered):
        for a, b in neighbours:
            if a in views and b in views:
                result.add((min(views[a], views[b]), max(views[a], views[b])))
        for offset in (1, 2, 3):
            other = ordered[(i + offset) % len(ordered)]
            if other is views:
                continue
            for v in views.keys() & other.keys():
                result.add((min(views[v], other[v]), max(views[v], other[v])))
    return sorted(result)


def match_views(path: Path, index: ViewIndex, work: Path) -> int:
    """Run CPU matching while all views still use the identical fixed calibration."""
    import pycolmap

    candidates = pairs(index)
    pair_file = work / "pairs.txt"
    pair_file.write_text("".join(f"{a} {b}\n" for a, b in candidates), encoding="utf-8")
    options = pycolmap.ImportedPairingOptions(match_list_path=str(pair_file))
    pycolmap.match_image_pairs(str(path), pairing_options=options, device=pycolmap.Device.cpu)
    return len(candidates)


def install_rig(path: Path, index: ViewIndex) -> None:
    """Replace trivial SIFT frames with one sensor per direction, preserving canonical image names and tracks."""
    import pycolmap

    with pycolmap.Database.open(str(path)) as db:
        images = db.read_all_images()
        if {img.name for img in images} != index.frames.keys():
            raise ValueError("COLMAP omitted a retained spherical view")
        directions = sorted({v.view for v in index.frames.values()})
        rotations = [rotation(*angle) for angle in index.layout.angles()]
        ref = directions[0]
        db.clear_frames()
        db.clear_rigs()
        (camera,) = db.read_all_cameras()
        rig = pycolmap.Rig()
        rig.add_ref_sensor(camera.sensor_id)
        ids = {ref: camera.camera_id}
        for view in directions[1:]:
            camera.camera_id = db.write_camera(camera)
            ids[view] = camera.camera_id
            relative = rotations[view] @ rotations[ref].T
            rig.add_sensor(camera.sensor_id, pycolmap.Rigid3d(pycolmap.Rotation3d(relative), np.zeros(3)))
        rig_id = db.write_rig(rig)
        frames: dict[int, Any] = {}
        for img in images:
            img.camera_id = ids[index.frames[img.name].view]
            parent = index.group(img.name)[1]
            if parent not in frames:
                frames[parent] = pycolmap.Frame(rig_id=rig_id)
            frames[parent].add_data_id(img.data_id)
        # Updating an image validates its data ID against the already stored frame.
        frame_ids = {parent: db.write_frame(frames[parent]) for parent in sorted(frames)}
        for img in images:
            img.frame_id = frame_ids[index.group(img.name)[1]]
            db.update_image(img)


def fix_calibration(mapper: Any) -> None:
    """Keep intrinsics fixed in both absolute pose estimation and bundle adjustment."""
    mapper.ba_refine_focal_length = False
    mapper.ba_refine_principal_point = False
    mapper.ba_refine_extra_params = False
    mapper.ba_refine_sensor_from_rig = False
    mapper.mapper.abs_pose_refine_focal_length = False
    mapper.mapper.abs_pose_refine_extra_params = False
    mapper.random_seed = 0


def verify_rig(index: ViewIndex, cameras: list[Camera]) -> None:
    """Check exported centres and relative orientations, without modifying a single recovered pose."""
    refs: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for cam in cameras:
        name = cam.name + ".jpg"
        view = index.frames[name]
        orientation = rotation(view.yaw_deg, view.pitch_deg).T @ cam.R
        centre, base = refs.setdefault(index.group(name)[1], (cam.position, orientation))
        if not np.allclose(cam.position, centre, atol=1e-8, rtol=0) or not np.allclose(
            orientation, base, atol=1e-8, rtol=0
        ):
            raise ValueError("Solved cameras violate the fixed spherical rig")
