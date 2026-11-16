"""``world2 viewer serve``: a bundle folder over HTTP on loopback only (ruling 18, S5-R8).

Python's ``http.server`` bound to ``127.0.0.1``; there is no host option in v1.0, so the viewer is never
reachable from another machine. Any static file server works for a bundle; this one is the default.
"""

from __future__ import annotations

import functools
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

LOOPBACK = "127.0.0.1"


class ServeError(RuntimeError):
    """A folder that cannot be served (missing, or not a folder)."""


class _BundleHandler(SimpleHTTPRequestHandler):
    extensions_map = {
        **SimpleHTTPRequestHandler.extensions_map,
        ".js": "text/javascript",
        ".json": "application/json",
        ".wasm": "application/wasm",
        ".ply": "application/octet-stream",
    }

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_message(self, format: str, *args: Any) -> None:
        """Quiet: a page load is dozens of requests."""


def make_server(directory: Path | str, port: int = 8080) -> ThreadingHTTPServer:
    """A server for ``directory`` bound to 127.0.0.1:``port`` (0 picks a free port); not started."""
    root = Path(directory).resolve()
    if not root.exists():
        raise ServeError(f"{root} does not exist; export a bundle with `world2 viewer export` first")
    if not root.is_dir():
        raise ServeError(f"{root} is not a folder")
    handler = functools.partial(_BundleHandler, directory=str(root))
    return ThreadingHTTPServer((LOOPBACK, port), handler)


def serve_dir(directory: Path | str, port: int = 8080) -> None:
    """Serve ``directory`` on loopback until interrupted."""
    server = make_server(directory, port)
    url = f"http://{LOOPBACK}:{server.server_address[1]}/"
    print(f"serving {Path(directory).resolve()} at {url} (loopback only; Ctrl-C stops)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
