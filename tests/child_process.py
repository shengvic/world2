"""Run a snippet of test code in a fresh, torch-free Python process and return its JSON result.

pycolmap and torch each load their own libomp; on macOS the two cannot share one process (OMP Error #15),
and the pytest process has torch loaded already. Tests that need the real pycolmap therefore run that work
here. The child is checked not to import torch, so a snippet cannot pass by accident on Linux and abort on
macOS. Large inputs and outputs travel as files under the test's ``tmp_path``; the payload and the result
are small JSON values.

Plain helper module (not a test module): import it as ``from child_process import run_in_child``.
"""

from __future__ import annotations

import json
import subprocess
import sys
import textwrap
from typing import Any

_EPILOGUE = """
import json as _json, sys as _sys
_result = main(_json.loads(_sys.argv[1]))
assert "torch" not in _sys.modules, "the child process imported torch; it cannot share a process with pycolmap"
print(_json.dumps(_result))
"""


def run_in_child(code: str, payload: Any = None, timeout: float = 120.0) -> Any:
    """Run ``code``, which defines ``main(payload) -> result``, in a child process; return ``result``.

    ``payload`` and ``result`` must be JSON values. A non-zero exit fails the calling test with the child's
    stderr.
    """
    script = textwrap.dedent(code) + _EPILOGUE
    proc = subprocess.run(
        [sys.executable, "-c", script, json.dumps(payload)],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    assert proc.returncode == 0, f"child process failed (exit {proc.returncode}):\n{proc.stderr}"
    return json.loads(proc.stdout.strip().splitlines()[-1])
