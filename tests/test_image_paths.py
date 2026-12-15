"""Paths for still images can include a symbolic link followed by a parent step."""

from pathlib import Path

import numpy as np
import pytest

from world2.common.io import read_image, write_image


@pytest.mark.parametrize("operation", ["read", "write"])
def test_still_image_uses_the_actual_parent(tmp_path: Path, operation: str) -> None:
    real = tmp_path / "real"
    (real / "nested").mkdir(parents=True)
    (tmp_path / "alias").symlink_to(real / "nested", target_is_directory=True)
    target = tmp_path / "alias" / ".." / "frame.png"
    other = tmp_path / "frame.png"
    white = np.full((4, 4, 3), 255, np.uint8)
    write_image(real / "frame.png", white)
    write_image(other, np.zeros_like(white))
    if operation == "read":
        assert np.all(read_image(target) == 1)
    else:
        write_image(target, np.full_like(white, 127))
        assert np.all(read_image(other) == 0)
        assert np.allclose(read_image(real / "frame.png"), 127 / 255)
