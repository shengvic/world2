"""Run a snippet of test code in a fresh, torch-free Python process and return its JSON result.

pycolmap and torch each load their own libomp; on macOS the two cannot share one process (OMP Error #15),
and the pytest process has torch loaded already. Tests that need the real pycolmap therefore run that work
here. The child is checked not to import torch, so a snippet cannot pass by accident on Linux and abort on
macOS. Large inputs and outputs travel as files under the test's ``tmp_path``; the payload and the result
are small JSON values.

The result travels in a file of its own, never on the child's standard output. A native library may write there
too (OpenBLAS prints ``BLAS : Bad memory unallocation!``), and C stdio holds such a line until the process exits,
after Python has flushed its own output; a result read from the last line would be lost or replaced. The calling
process makes the file's folder, so a snippet may point its own ``tempfile`` anywhere.

Plain helper module (not a test module): import it as ``from child_process import run_in_child``.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path
from typing import Any

_EPILOGUE = """
import json as _json, sys as _sys
_result = main(_json.loads(_sys.argv[1]))
assert "torch" not in _sys.modules, "the child process imported torch; it cannot share a process with pycolmap"
_text = _json.dumps(_result)
with open(_sys.argv[2], "w", encoding="utf-8") as _out:
    _out.write(_text)
"""


def run_in_child(code: str, payload: Any = None, timeout: float = 120.0) -> Any:
    """Run ``code``, which defines ``main(payload) -> result``, in a child process; return ``result``.

    ``payload`` and ``result`` must be JSON values. A non-zero exit fails the calling test with the child's
    stderr. So does a clean exit that left no result: the snippet ended the process before ``main`` returned.
    """
    script = textwrap.dedent(code) + _EPILOGUE
    with tempfile.TemporaryDirectory(prefix="world2-child-") as scratch:
        result_file = Path(scratch) / "result.json"
        proc = subprocess.run(
            [sys.executable, "-c", script, json.dumps(payload), str(result_file)],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        assert proc.returncode == 0, f"child process failed (exit {proc.returncode}):\n{proc.stderr}"
        assert result_file.is_file(), (
            "child process exited 0 and wrote no result; the snippet ended the process before main returned\n"
            f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        )
        return json.loads(result_file.read_text(encoding="utf-8"))
