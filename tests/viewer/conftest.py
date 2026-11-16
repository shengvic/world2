"""Viewer fixtures: the SimRoom workspace (proxy + rollouts artifacts), built once per session (ruling 26), and
a copy of it with one S3 edit output (``viewer_edit_ws``, ruling 30), also built once per session.

Tests that change an upstream file copy the workspace into their own ``tmp_path`` first.
"""

from __future__ import annotations

import shutil

import pytest

from world2.common.paths import Workspace, repo_root
from world2.viewer.workspace import make_simroom_edit, make_simroom_workspace

# A SimRoom edit with an edit site that S3's stage completes on this workspace (remove the bin, move the box).
# The golden viewer_edit_example.json (Task 7) stops at drive_no_route here, so it is not used for this fixture.
VIEWER_EDIT_SITE = repo_root() / "tests" / "fixtures" / "viewer_edit_site.json"


@pytest.fixture(scope="session")
def viewer_ws(tmp_path_factory: pytest.TempPathFactory) -> Workspace:
    return make_simroom_workspace(tmp_path_factory.mktemp("viewer_ws") / "ws")


@pytest.fixture(scope="session")
def viewer_edit_ws(viewer_ws: Workspace, tmp_path_factory: pytest.TempPathFactory) -> Workspace:
    """A copy of ``viewer_ws`` with ``artifacts/edit/simroom/viewer-site/`` written by S3's edit stage."""
    root = tmp_path_factory.mktemp("viewer_edit_ws") / "ws"
    shutil.copytree(viewer_ws.root, root)
    ws = Workspace(root)
    make_simroom_edit(ws, VIEWER_EDIT_SITE)
    return ws
