"""GPU-only checks, executed by the Kaggle smoke kernel (pytest -m gpu)."""

import pytest
import torch

pytestmark = pytest.mark.gpu


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_gsplat_matches_cpu_renderer() -> None:
    import numpy as np

    from world2.capture.synthetic import SimRoomSpec, make_simroom
    from world2.render.backend import CpuSplatRenderer, GsplatRenderer

    room = make_simroom(SimRoomSpec(spacing=0.2, image_w=96, image_h=72))
    a = CpuSplatRenderer().render(room.gaussians, room.cameras[0])
    b = GsplatRenderer().render(room.gaussians, room.cameras[0])
    assert np.abs(a.rgb - b.rgb).mean() < 0.05
