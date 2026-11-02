"""fetch_data stage: public multi-view scenes → capture-stage layout (frames + cameras.json)."""

from __future__ import annotations

import shutil
import subprocess
import zipfile
from pathlib import Path
from typing import Any

from world2.common.budget import TimeBudget
from world2.common.io import save_json
from world2.common.paths import KAGGLE_WORKING

MIPNERF360_URL = "https://data.nerf.studio/mipnerf360/360_v2.zip"  # [verify] official mirror of the 12 GB archive
MIPNERF360_URL_ALT = "http://storage.googleapis.com/gresearch/refraw360/360_v2.zip"
TANDT_DB_URL = "https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/datasets/input/tandt_db.zip"  # [verify]

SCENES: dict[str, dict[str, Any]] = {
    "mipnerf360_room": {"archive": "360_v2", "member": "room", "images": "images_4"},
    "mipnerf360_garden": {"archive": "360_v2", "member": "garden", "images": "images_4"},
    "playroom": {"archive": "tandt_db", "member": "db/playroom", "images": "images"},
    "drjohnson": {"archive": "tandt_db", "member": "db/drjohnson", "images": "images"},
}


def _download(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        return dest
    print(f"[fetch_data] downloading {url} → {dest}", flush=True)
    subprocess.run(["curl", "-L", "--retry", "5", "-o", str(dest), url], check=True)
    return dest


def fetch_scene(scene: str, out_dir: Path, cfg: dict[str, Any], budget: TimeBudget | None = None) -> dict[str, Any]:
    spec = SCENES.get(scene)
    if spec is None:
        raise ValueError(f"unknown dataset scene {scene}; known: {sorted(SCENES)}")
    tmp = Path(cfg.get("tmp_dir", "/kaggle/tmp" if KAGGLE_WORKING.exists() else "out/tmp"))
    tmp.mkdir(parents=True, exist_ok=True)
    if spec["archive"] == "360_v2":
        url = cfg.get("mipnerf360_url", MIPNERF360_URL_ALT)
        archive = _download(url, tmp / "360_v2.zip")
    else:
        archive = _download(cfg.get("tandt_db_url", TANDT_DB_URL), tmp / "tandt_db.zip")
    member = spec["member"]
    extracted = tmp / "extract" / scene
    extracted.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        names = [
            n
            for n in z.namelist()
            if n.startswith(member + "/")
            and (f"/{spec['images']}/" in n or "/sparse/" in n or n.endswith("poses_bounds.npy"))
        ]
        for n in names:
            z.extract(n, extracted)
    src = extracted / member
    images_src = src / spec["images"]
    frames = out_dir / "frames" / "images"
    if frames.exists():
        shutil.rmtree(frames)
    frames.mkdir(parents=True)
    n_copied = 0
    for p in sorted(images_src.iterdir()):
        if p.suffix.lower() in (".jpg", ".jpeg", ".png"):
            shutil.copy2(p, frames / f"{p.stem}{p.suffix.lower()}")
            n_copied += 1
    save_json(out_dir / "frames" / "meta.json", {"source": scene, "n_frames": n_copied, "images_dir": spec["images"]})
    sparse = src / "sparse" / "0"
    info: dict[str, Any] = {"n_frames": n_copied, "scene": scene}
    if sparse.exists():
        from world2.capture.sparse_model import read_colmap_dir

        sm = read_colmap_dir(sparse)
        # Mip-NeRF 360 sparse models reference full-resolution images; rescale intrinsics to images_4
        import cv2

        sample = next(frames.iterdir())
        img = cv2.imread(str(sample))
        assert img is not None, sample
        w = int(img.shape[1])
        scale = w / sm.cameras[0].w if sm.cameras else 1.0
        sm.cameras = [c.resized(scale) for c in sm.cameras]
        sm.save(out_dir)
        shutil.copytree(sparse, out_dir / "colmap" / "sparse" / "0", dirs_exist_ok=True)
        info.update({"registered": sm.n_registered, "points": int(sm.points_xyz.shape[0]), "intrinsics_scale": scale})
    return info
