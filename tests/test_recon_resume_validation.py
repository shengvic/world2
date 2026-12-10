"""Run the interruption protocol across real processes, including a completed no-op resume."""

from pathlib import Path

import numpy as np
import pytest

from world2.common.camera import Camera, save_cameras
from world2.common.io import save_npz, write_image


@pytest.mark.slow
def test_resume_protocol_uses_persisted_checkpoint(tmp_path: Path) -> None:
    from world2.eval.recon_resume import validate_resume

    capture = tmp_path / "capture"
    cams = [Camera.look_at(f"c{i}", [2, i * 0.1, 1], [0, 0, 0], 16, 12) for i in range(9)]
    save_cameras(capture / "cameras.json", cams)
    for cam in cams:
        write_image(capture / "frames" / "images" / f"{cam.name}.png", np.full((12, 16, 3), 0.4))
    rng = np.random.default_rng(0)
    save_npz(capture / "points.npz", xyz=rng.uniform(-0.3, 0.3, (120, 3)), rgb=np.full((120, 3), 0.4))
    result = validate_resume(capture, tmp_path / "audit", steps=4, interrupt_at=2, backend="cpu")
    assert result["interrupted_step"] == 2
    assert result["full_steps"] == result["resumed_steps"] == result["noop_steps"] == 4
    assert result["psnr_delta_db"] < 0.001 and result["gate_ok"]
