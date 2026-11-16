"""``world2 viewer serve``: loopback only, no host option, a missing folder refused (ruling 18, S5-R8)."""

from __future__ import annotations

import threading
import urllib.request
from pathlib import Path

from typer.testing import CliRunner

from world2.cli import app
from world2.viewer.serve import LOOPBACK, ServeError, make_server, serve_dir


def test_server_binds_loopback_and_serves_the_folder(tmp_path: Path) -> None:
    (tmp_path / "bundle.json").write_text('{"scene": "simroom"}', encoding="utf-8")
    (tmp_path / "pieces").mkdir()
    (tmp_path / "pieces" / "background.ply").write_bytes(b"ply\n")
    server = make_server(tmp_path, port=0)
    try:
        host, port = server.server_address[:2]
        assert LOOPBACK == "127.0.0.1"
        assert host == "127.0.0.1"
        t = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        t.start()
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/bundle.json", timeout=2) as r:
            assert r.read() == b'{"scene": "simroom"}'
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/pieces/background.ply", timeout=2) as r:
            assert r.headers["Content-Type"] == "application/octet-stream"
    finally:
        server.shutdown()
        server.server_close()


def test_missing_folder_is_refused(tmp_path: Path) -> None:
    missing = tmp_path / "no-such-bundle"
    try:
        serve_dir(missing, port=0)
    except ServeError as e:
        assert str(missing) in str(e)
    else:
        raise AssertionError("serving a missing folder was not refused")
    afile = tmp_path / "a-file"
    afile.write_text("x", encoding="utf-8")
    try:
        make_server(afile, port=0)
    except ServeError as e:
        assert "not a folder" in str(e)
    else:
        raise AssertionError("serving a file was not refused")


def test_cli_refuses_a_missing_folder_and_has_no_host_option(tmp_path: Path) -> None:
    runner = CliRunner()
    r = runner.invoke(app, ["viewer", "serve", "--dir", str(tmp_path / "gone"), "--port", "0"])
    assert r.exit_code == 2
    assert "refused" in r.output and "gone" in r.output
    r = runner.invoke(app, ["viewer", "serve", "--dir", str(tmp_path), "--host", "0.0.0.0"])
    assert r.exit_code != 0
    assert "No such option" in r.output
