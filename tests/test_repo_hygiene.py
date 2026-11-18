"""Repository hygiene: no tracked text file holds a home-directory path (final integration review, I1).

A path such as ``/Users/<name>/…`` or ``/home/<name>/…`` writes a user name and a folder layout into history
and cannot be run by anyone else; commands in docs name paths relative to the repository root instead.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

# Built from parts so that this file does not match its own pattern.
_SEP = "/"
_HOMES = "|".join(("Users", "home"))
HOME_PATH = re.compile(_SEP + "(?:" + _HOMES + ")" + _SEP + r"[A-Za-z0-9_.-]+")


def _tracked_files() -> list[str]:
    if shutil.which("git") is None:
        pytest.skip("git is not installed; the tracked files cannot be listed")
    if not (ROOT / ".git").exists():
        pytest.skip("the source tree is not a git checkout (e.g. the world2-src dataset); nothing is tracked")
    out = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=False)
    if out.returncode != 0:
        pytest.skip(f"git ls-files failed: {out.stderr.decode(errors='replace').strip()}")
    return [p for p in out.stdout.decode().split("\0") if p]


def test_no_tracked_text_file_holds_a_home_directory_path() -> None:
    hits: list[str] = []
    for rel in _tracked_files():
        path = ROOT / rel
        if not path.is_file():  # deleted in the working tree, or a submodule
            continue
        data = path.read_bytes()
        if b"\0" in data:  # binary
            continue
        text = data.decode("utf-8", errors="replace")
        for lineno, line in enumerate(text.splitlines(), start=1):
            for m in HOME_PATH.finditer(line):
                hits.append(f"{rel}:{lineno}: {m.group(0)}")
    assert not hits, "home-directory paths in tracked files (write them relative to the repo root):\n" + "\n".join(hits)
