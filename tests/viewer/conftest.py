"""Viewer fixtures: the SimRoom workspace (proxy + rollouts artifacts), built once per session (ruling 26).

Tests that change an upstream file copy the workspace into their own ``tmp_path`` first.
"""

from __future__ import annotations

import pytest

from world2.common.paths import Workspace
from world2.viewer.workspace import make_simroom_workspace


@pytest.fixture(scope="session")
def viewer_ws(tmp_path_factory: pytest.TempPathFactory) -> Workspace:
    return make_simroom_workspace(tmp_path_factory.mktemp("viewer_ws") / "ws")
