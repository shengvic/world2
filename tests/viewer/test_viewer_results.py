"""``world2 viewer bench-record`` and ``world2 viewer results`` (S5-A10 harness, plan ruling 27).

The bench record is merged with the machine, the OS and the bundle sizes into ``docs/results/viewer.json``; the page
``docs/results/viewer.md`` is rendered from that JSON and never typed. No test here builds a bundle or starts a
browser: the bundle is a few small files.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from world2.cli import app
from world2.common.io import load_json, sha256_file
from world2.common.paths import repo_root
from world2.viewer.results import BenchError, bench_record, render_results

DEVICE = {"machine": "TestBook1,1", "os": "TestOS-1.0"}
BROWSER = {"userAgent": "UA/1", "brands": [{"brand": "Chromium", "version": "140"}]}


def _bundle(tmp_path: Path) -> Path:
    """A bundle with 3 data files (one of them media) and 2 viewer files, of known sizes."""
    b = tmp_path / "bundle"
    sizes = {
        "program.json": 10,
        "pieces/background.ply": 200,
        "media/r0.mp4": 3000,
        "index.html": 40000,
        "a/x.js": 500000,
    }
    for rel, n in sizes.items():
        (b / rel).parent.mkdir(parents=True, exist_ok=True)
        (b / rel).write_bytes(b"x" * n)
    meta = {
        "scene": "fake",
        "files": {rel: "0" * 64 for rel in ("program.json", "pieces/background.ply", "media/r0.mp4")},
        "viewer": {"files": {rel: "0" * 64 for rel in ("index.html", "a/x.js")}},
    }
    (b / "bundle.json").write_text(json.dumps(meta), encoding="utf-8")
    return b


def _bench(bundle: Path, **over: Any) -> dict[str, Any]:
    rec: dict[str, Any] = {
        "schema": "world2.viewer-bench/1",
        "duration_s": 10,
        "median_fps": 58.5,
        "p1_low_fps": 41.0,
        "first_frame_s": 1.25,
        "gaussians": 12345,
        "bundle_hash": sha256_file(bundle / "bundle.json"),
        "browser": BROWSER,
        "webgl_renderer": "Fake GPU",
        "window": {"innerWidth": 1280, "innerHeight": 720},
        "device_pixel_ratio": 1,
    }
    rec.update(over)
    return rec


def _write(path: Path, doc: Any) -> Path:
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


def test_bench_record_merges_bench_device_and_bundle_sizes(tmp_path: Path) -> None:
    b = _bundle(tmp_path)
    bench = _write(tmp_path / "bench.json", _bench(b))
    out = tmp_path / "viewer.json"
    r = CliRunner().invoke(
        app, ["viewer", "bench-record", "--bench", str(bench), "--bundle", str(b), "--out", str(out)]
    )
    assert r.exit_code == 0, r.output
    doc = load_json(out)
    assert doc["schema"] == "world2.viewer-results/1"
    (e,) = doc["entries"]
    assert e["bench"]["median_fps"] == 58.5 and e["bench"]["browser"] == BROWSER
    assert e["bundle"]["hash"] == sha256_file(b / "bundle.json") and e["bundle"]["scene"] == "fake"
    assert e["bundle"]["bytes_all"] == 3210 + 540000
    assert e["bundle"]["bytes_data_only"] == 210
    assert e["bundle"]["bytes_viewer"] == 540000
    assert e["device"]["machine"] and e["device"]["os"]
    text = out.read_text(encoding="utf-8")
    assert str(tmp_path) not in text and str(Path.home()) not in text


def test_bench_record_with_a_given_device_and_no_viewer_files(tmp_path: Path) -> None:
    b = _bundle(tmp_path)
    meta = load_json(b / "bundle.json")
    meta["viewer"] = None
    (b / "bundle.json").write_text(json.dumps(meta), encoding="utf-8")
    bench = _write(tmp_path / "bench.json", _bench(b))
    doc = bench_record(bench, b, tmp_path / "v.json", device=DEVICE)
    (e,) = doc["entries"]
    assert e["device"] == DEVICE
    assert e["bundle"]["bytes_viewer"] == 0 and e["bundle"]["bytes_all"] == 3210


def test_same_bundle_hash_and_browser_replaces_the_entry(tmp_path: Path) -> None:
    b = _bundle(tmp_path)
    out = tmp_path / "v.json"
    bench = tmp_path / "bench.json"
    _write(bench, _bench(b, median_fps=30.0))
    bench_record(bench, b, out, device=DEVICE)
    _write(bench, _bench(b, median_fps=45.0))
    doc = bench_record(bench, b, out, device=DEVICE)
    assert [e["bench"]["median_fps"] for e in doc["entries"]] == [45.0]
    # another browser on the same bundle is a second entry; so is another bundle in the same browser
    other = copy.deepcopy(_bench(b))
    other["browser"] = {"userAgent": "UA/2"}
    _write(bench, other)
    doc = bench_record(bench, b, out, device=DEVICE)
    assert len(doc["entries"]) == 2
    assert load_json(out) == doc


def test_a_record_that_is_not_a_ten_second_run_is_refused(tmp_path: Path) -> None:
    b = _bundle(tmp_path)
    bench = _write(tmp_path / "bench.json", _bench(b, duration_s=2))
    out = tmp_path / "v.json"
    r = CliRunner().invoke(
        app, ["viewer", "bench-record", "--bench", str(bench), "--bundle", str(b), "--out", str(out)]
    )
    assert r.exit_code != 0
    assert "duration_s" in r.output and "refused" in r.output
    assert not out.exists()
    with pytest.raises(BenchError, match="duration_s"):
        bench_record(bench, b, out, device=DEVICE)
    missing = _bench(b)
    del missing["duration_s"]
    with pytest.raises(BenchError, match="duration_s"):
        bench_record(_write(tmp_path / "m.json", missing), b, out, device=DEVICE)


def test_a_bench_of_another_bundle_is_refused(tmp_path: Path) -> None:
    b = _bundle(tmp_path)
    bench = _write(tmp_path / "bench.json", _bench(b, bundle_hash="f" * 64))
    with pytest.raises(BenchError, match="bundle_hash"):
        bench_record(bench, b, tmp_path / "v.json", device=DEVICE)


def test_results_page_of_an_empty_json_says_not_measured(tmp_path: Path) -> None:
    text = render_results({"schema": "world2.viewer-results/1", "entries": []})
    assert text.startswith("# ")
    for field in ("- **Status:**", "- **Last updated:**", "- **Related:**"):
        assert field in text
    assert "not measured" in text.lower()
    assert "[estimate]" in text and "30" in text and "100 MB" in text
    assert "MacBookPro18,3" in text and "Apple M1 Pro" in text and "Google Chrome" in text
    assert "provisional" not in text.lower()


def test_results_page_lists_an_entry(tmp_path: Path) -> None:
    b = _bundle(tmp_path)
    doc = bench_record(_write(tmp_path / "bench.json", _bench(b)), b, tmp_path / "v.json", device=DEVICE)
    text = render_results(doc)
    assert "TestBook1,1" in text and "58.5" in text and "41.0" in text and "12,345" in text
    assert sha256_file(b / "bundle.json")[:12] in text
    assert "not measured" not in text.lower()


def test_results_command_writes_the_rendering(tmp_path: Path) -> None:
    src = _write(tmp_path / "v.json", {"schema": "world2.viewer-results/1", "entries": []})
    out = tmp_path / "v.md"
    r = CliRunner().invoke(app, ["viewer", "results", "--json", str(src), "--out", str(out)])
    assert r.exit_code == 0, r.output
    assert out.read_text(encoding="utf-8") == render_results(load_json(src))


def test_results_page_matches_json() -> None:
    results = repo_root() / "docs" / "results"
    doc = load_json(results / "viewer.json")
    assert doc["schema"] == "world2.viewer-results/1"
    assert (results / "viewer.md").read_text(encoding="utf-8") == render_results(doc)


# ---- refusals by name, not tracebacks (S5 final review A-I3; deferred 153, 154) ------------------------------------
def _cli(*args: str) -> Any:
    return CliRunner().invoke(app, ["viewer", *args])


def test_a_bench_file_that_is_not_json_is_refused_by_name(tmp_path: Path) -> None:
    b = _bundle(tmp_path)
    bench = tmp_path / "bench-broken.json"
    bench.write_text('{"schema": "world2.viewer-bench/1", ', encoding="utf-8")
    out = tmp_path / "v.json"
    r = _cli("bench-record", "--bench", str(bench), "--bundle", str(b), "--out", str(out))
    assert r.exit_code == 2, r.output
    assert "refused:" in r.output and "bench-broken.json" in r.output and "not valid JSON" in r.output
    assert not out.exists()


def test_a_browser_field_that_is_not_an_object_is_refused(tmp_path: Path) -> None:
    b = _bundle(tmp_path)
    bench = _write(tmp_path / "bench.json", _bench(b, browser="Chrome 140"))
    with pytest.raises(BenchError, match=r"bench\.json: browser is not an object"):
        bench_record(bench, b, tmp_path / "v.json", device=DEVICE)
    bench = _write(tmp_path / "bench.json", _bench(b, browser={"brands": []}))
    with pytest.raises(BenchError, match=r"bench\.json: browser\.userAgent"):
        bench_record(bench, b, tmp_path / "v.json", device=DEVICE)


def test_a_figure_that_is_not_a_finite_number_is_refused(tmp_path: Path) -> None:
    b = _bundle(tmp_path)
    for bad in ("58.5", None, True):
        bench = _write(tmp_path / "bench.json", _bench(b, median_fps=bad))
        with pytest.raises(BenchError, match=r"bench\.json: median_fps is not a number"):
            bench_record(bench, b, tmp_path / "v.json", device=DEVICE)


@pytest.mark.parametrize("field", ["files", "scene"])
def test_a_bundle_json_without_its_files_or_scene_is_refused(tmp_path: Path, field: str) -> None:
    b = _bundle(tmp_path)
    meta = load_json(b / "bundle.json")
    del meta[field]
    (b / "bundle.json").write_text(json.dumps(meta), encoding="utf-8")
    bench = _write(tmp_path / "bench.json", _bench(b))
    r = _cli("bench-record", "--bench", str(bench), "--bundle", str(b), "--out", str(tmp_path / "v.json"))
    assert r.exit_code == 2, r.output
    assert "refused:" in r.output and f"bundle/bundle.json: {field}" in r.output


def test_a_bundle_json_that_is_not_json_is_refused(tmp_path: Path) -> None:
    b = _bundle(tmp_path)
    (b / "bundle.json").write_text("{", encoding="utf-8")
    bench = _write(tmp_path / "bench.json", _bench(b))
    with pytest.raises(BenchError, match=r"bundle/bundle\.json is not valid JSON"):
        bench_record(bench, b, tmp_path / "v.json", device=DEVICE)


def test_a_results_json_that_is_not_json_is_refused_and_left_alone(tmp_path: Path) -> None:
    b = _bundle(tmp_path)
    bench = _write(tmp_path / "bench.json", _bench(b))
    out = tmp_path / "viewer.json"
    out.write_text("[1, 2", encoding="utf-8")
    r = _cli("bench-record", "--bench", str(bench), "--bundle", str(b), "--out", str(out))
    assert r.exit_code == 2, r.output
    assert "refused:" in r.output and "viewer.json is not valid JSON" in r.output
    assert out.read_text(encoding="utf-8") == "[1, 2"
    _write(out, {"schema": "world2.viewer-results/1", "entries": {}})
    with pytest.raises(BenchError, match=r"viewer\.json: entries is not a list"):
        bench_record(bench, b, out, device=DEVICE)


def test_results_command_refuses_a_missing_or_broken_json_by_name(tmp_path: Path) -> None:
    out = tmp_path / "v.md"
    r = _cli("results", "--json", str(tmp_path / "absent.json"), "--out", str(out))
    assert r.exit_code == 2, r.output
    assert "refused:" in r.output and "absent.json does not exist" in r.output
    broken = tmp_path / "broken.json"
    broken.write_text("{", encoding="utf-8")
    r = _cli("results", "--json", str(broken), "--out", str(out))
    assert r.exit_code == 2, r.output
    assert "refused:" in r.output and "broken.json is not valid JSON" in r.output
    other = _write(tmp_path / "other.json", {"schema": "something/1", "entries": []})
    r = _cli("results", "--json", str(other), "--out", str(out))
    assert r.exit_code == 2 and "other.json is not a world2.viewer-results/1 document" in r.output
    assert not out.exists()


def test_results_command_refuses_an_entry_it_cannot_render(tmp_path: Path) -> None:
    b = _bundle(tmp_path)
    src = tmp_path / "v.json"
    doc = bench_record(_write(tmp_path / "bench.json", _bench(b)), b, src, device=DEVICE)
    del doc["entries"][0]["device"]
    _write(src, doc)
    r = _cli("results", "--json", str(src), "--out", str(tmp_path / "v.md"))
    assert r.exit_code == 2, r.output
    assert "refused:" in r.output and "v.json: entry 0" in r.output and "device" in r.output


def test_the_page_date_is_the_newest_recorded_date(tmp_path: Path) -> None:
    b = _bundle(tmp_path)
    out = tmp_path / "v.json"
    bench = _write(tmp_path / "bench.json", _bench(b))
    doc = bench_record(bench, b, out, device=DEVICE, today="2027-01-05")
    assert doc["entries"][0]["recorded"] == "2027-01-05"
    other = _bench(b)
    other["browser"] = {"userAgent": "UA/2"}
    doc = bench_record(_write(bench, other), b, out, device=DEVICE, today="2027-02-01")
    assert "- **Last updated:** 2027-02-01" in render_results(doc)
    # the date is the bench-record date of the newest entry, not the order of the entries
    doc["entries"].reverse()
    assert "- **Last updated:** 2027-02-01" in render_results(doc)
    # an entry without its recorded date cannot date the page
    del doc["entries"][0]["recorded"]
    with pytest.raises(BenchError, match="entry 0: recorded"):
        render_results(doc)


def test_default_paths_are_under_the_repository_root_not_the_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """S5 final review A-M2 (deferred 65): run from `viewer/`, the defaults still name `docs/results/` at the root."""
    root = tmp_path / "repo"
    (root / "docs" / "results").mkdir(parents=True)
    (root / "viewer").mkdir()
    monkeypatch.setattr("world2.common.paths.repo_root", lambda: root)
    monkeypatch.chdir(root / "viewer")
    b = _bundle(tmp_path)
    bench = _write(tmp_path / "bench.json", _bench(b))
    r = _cli("bench-record", "--bench", str(bench), "--bundle", str(b))
    assert r.exit_code == 0, r.output
    assert (root / "docs" / "results" / "viewer.json").is_file()
    r = _cli("results")
    assert r.exit_code == 0, r.output
    assert (root / "docs" / "results" / "viewer.md").is_file()
    assert not (root / "viewer" / "docs").exists()
