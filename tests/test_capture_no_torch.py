"""The capture path loads no torch (S4 Task 7a, ruling 37).

pycolmap and torch each load their own libomp, and on macOS the two cannot share one process (OMP Error #15).
``world2 stage capture`` must therefore reach pycolmap without importing torch. Both tests run in a fresh child
process (``run_in_child`` fails when the child imported torch); the pytest process has torch loaded already.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from child_process import run_in_child


def _noise_photos(folder: Path, n: int, seed: int) -> Path:
    """Noise photos as in ``tests/test_capture_registration.py``; the real COLMAP takes them and finds no model."""
    folder.mkdir(parents=True)
    rng = np.random.default_rng(seed)
    for i in range(n):
        cv2.imwrite(str(folder / f"p{i:03d}.jpg"), rng.integers(0, 255, (24, 32, 3), dtype=np.uint8))
    return folder


_IMPORT_SCRIPT = """
def main(_):
    import world2.cli
    import world2.stages

    return "capture" in world2.stages.REGISTRY
"""


def test_stages_and_cli_import_without_torch() -> None:
    assert run_in_child(_IMPORT_SCRIPT) is True


_CAPTURE_SCRIPT = """
def main(payload):
    import json
    import sys
    from pathlib import Path

    from world2 import stages
    from world2.capture.settings import CaptureRejected
    from world2.common.budget import TimeBudget
    from world2.common.paths import Workspace

    root = Path(payload["root"])
    source = {"kind": "photos", "path": payload["photos"], "min_sharpness": 0}
    cfg = {**stages.load_stage_config("capture", "s"), "source": source, "preflight": "report"}
    try:
        stages.run("capture", "s", cfg, Workspace(root), TimeBudget())
    except CaptureRejected:
        pass  # noise frames give no model: the registration gate fails the stage, with its manifest
    manifest = json.loads((root / "artifacts" / "capture" / "s" / "manifest.json").read_text())
    return {"status": manifest["status"], "pycolmap": "pycolmap" in sys.modules}
"""


def test_capture_stage_runs_pycolmap_in_a_torch_free_process(tmp_path: Path) -> None:
    photos = _noise_photos(tmp_path / "photos", 10, 0)
    got = run_in_child(_CAPTURE_SCRIPT, {"root": str(tmp_path / "ws"), "photos": str(photos)})
    assert got["pycolmap"] is True
    assert got["status"] in ("done", "failed"), got
