"""The child-process helper returns the snippet's result whatever else the child writes to standard output.

A native library can write to the child's C-level ``stdout``; OpenBLAS does (``BLAS : Bad memory unallocation!``).
C stdio holds such a line until the process exits, which is after Python has flushed its own output, so the line
arrives last. A result read from the last line of standard output is then lost, or silently replaced when the
line happens to be JSON. The result therefore travels in a file.
"""

from __future__ import annotations

import pytest
from child_process import run_in_child

_NATIVE_LINE_SCRIPT = """
def main(payload):
    import ctypes

    ctypes.CDLL(None).puts(payload["line"].encode())
    return {"echo": payload["value"]}
"""


@pytest.mark.parametrize(
    "line",
    ["BLAS : Bad memory unallocation! :   50  0x7f0000000000", "0"],
    ids=["library-notice", "json-looking"],
)
def test_result_survives_a_native_line_on_stdout(line: str) -> None:
    assert run_in_child(_NATIVE_LINE_SCRIPT, {"line": line, "value": 7}) == {"echo": 7}


_EARLY_EXIT_SCRIPT = """
def main(_):
    raise SystemExit(0)
"""


def test_clean_exit_without_a_result_fails_with_a_reason() -> None:
    with pytest.raises(AssertionError, match="no result"):
        run_in_child(_EARLY_EXIT_SCRIPT)
