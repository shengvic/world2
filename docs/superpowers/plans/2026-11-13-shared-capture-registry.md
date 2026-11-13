# Shared Capture Registry Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Give every raw capture on `/Volumes/WD Passport/6.SLI` one ID and hash, and have each product append an ingest record in its own area, so results trace back to captures.

**Architecture:** One standard-library-only Python module, `src/world2/capture/sli_sources.py`, is both an importable library and a command-line tool. world2 imports it; a copy of the same file is placed at `6.SLI/tools/sli_sources.py` for other products. State is plain JSON on the drive: `sources/captures.json` and `products/<product>/ingests.jsonl`.

**Tech Stack:** Python ≥ 3.11 standard library (`argparse`, `hashlib`, `json`, `os`, `pathlib`); pytest.

**Spec:** `docs/superpowers/specs/2026-11-13-shared-capture-registry-design.md`

## Global Constraints

- Nothing on the drive is moved, renamed, de-duplicated or deleted. New files only, plus added entries in `catalog.json` and `README.md`.
- `sli_sources.py` imports nothing outside the standard library and nothing from `world2`.
- Files named `._*` or `.DS_Store` are never registered, hashed, counted or reported.
- All paths stored in JSON are relative to the data root, with `/` separators.
- Every JSON file is written to a temporary file in the same directory and put in place with `os.replace`. `ingests.jsonl` is appended with a single `write` of one line.
- `schema_version` is `1` in the registry and in every ingest record.
- No test touches `/Volumes`; tests build a fake data root under `tmp_path`.
- No git commits: the branch carries uncommitted work the owner has not asked to commit.
- `make check` must stay green (ruff, ruff format, mypy with `disallow_untyped_defs`, pytest).

## Review Focus

1. Two different recordings share a file stem → both are registered; the second gets ID `<stem>-<first 8 of sha256>`. (Task 1)
2. A registered file is changed or missing when an ingest is recorded → `record` refuses and names the capture. (Task 2)
3. `SLI_DATA_ROOT` unset or the drive not mounted when world2 is given a capture ID → a clear error before any frames are written. (Task 3)
4. `scan` run twice → identical registry, no duplicate backfilled records. (Tasks 1, 2)
5. Upper-case extensions (`.MP4`) and `._VID_….mp4` sidecars → the first is registered, the second never is. (Task 1)

---

### Task 1: Registry — scan, resolve, verify

**Files:**
- Create: `src/world2/capture/sli_sources.py`
- Test: `tests/test_sli_sources.py`

**Interfaces:**
- Produces:
  - `SCHEMA_VERSION = 1`
  - `DEFAULT_CAPTURE_DIRS = ("sources/sli-data/DCIM/Camera01", "sources/sli-data/DCIM/Camera02", "sources/sli-data/360dataAug19", "sources/Insta360Export/ExportfromInsta360Studio")`
  - `CAPTURE_EXTS = {".mp4", ".insv"}` (compared lower-cased)
  - `is_sidecar(path: Path) -> bool`
  - `sha256_file(path: Path) -> str`
  - `registry_path(root: Path) -> Path` → `root / "sources" / "captures.json"`
  - `load_registry(root: Path) -> dict[str, Any]` → `{"schema_version": 1, "captures": [...]}`; an absent file gives an empty registry
  - `scan(root: Path, capture_dirs: Sequence[str] = DEFAULT_CAPTURE_DIRS, find_copies: bool = True) -> dict[str, Any]` — writes and returns the registry
  - `resolve(root: Path, capture_id: str) -> Path` — `KeyError` for an unknown ID, `FileNotFoundError` if the file is gone
  - `verify(root: Path, full: bool = False) -> list[dict[str, str]]` — one `{"id", "problem"}` per fault; `problem` is `missing`, `size-changed`, or (only with `full`) `hash-changed`
- Capture entry keys: `id`, `path`, `bytes`, `sha256`, `format` (extension lower-cased, no dot), `recorded` (`YYYY-MM-DD` from a `_YYYYMMDD_` token in the name, else `null`), `companions` (list of paths), `copies` (sorted list of paths), `notes` (`""` for a new entry).

- [ ] **Step 1: Write the failing tests**

A fixture `data_root(tmp_path)` builds:
`sources/sli-data/DCIM/Camera01/VID_20260819_104807_00_001.mp4` (bytes `b"aaa"`), its sidecar `._VID_20260819_104807_00_001.mp4`, its preview `LRV_20260819_104807_01_001.lrv`;
`sources/sli-data/360dataAug19/temp_video_1.MP4` (`b"bbbb"`);
`sources/Insta360Export/ExportfromInsta360Studio/Jewel.mp4` (`b"cc"`) and `Jewel.gpx`;
`products/wldex/dotdemo/run1/source/VID_20260819_104807_00_001.mp4` (`b"aaa"`);
`products/wldex/dotdemo/run1/other.mp4` (`b"zzz"`, same size, different content).

```python
def test_scan_registers_raw_captures_only(data_root):
    reg = sli.scan(data_root)
    assert [c["id"] for c in reg["captures"]] == ["Jewel", "VID_20260819_104807_00_001", "temp_video_1"]
    vid = next(c for c in reg["captures"] if c["id"].startswith("VID"))
    assert vid["path"] == "sources/sli-data/DCIM/Camera01/VID_20260819_104807_00_001.mp4"
    assert vid["bytes"] == 3 and vid["sha256"] == hashlib.sha256(b"aaa").hexdigest()
    assert vid["format"] == "mp4" and vid["recorded"] == "2026-08-19"
    assert vid["companions"] == ["sources/sli-data/DCIM/Camera01/LRV_20260819_104807_01_001.lrv"]
    assert vid["copies"] == ["products/wldex/dotdemo/run1/source/VID_20260819_104807_00_001.mp4"]


def test_scan_handles_upper_case_and_gpx(data_root):
    reg = sli.scan(data_root)
    by_id = {c["id"]: c for c in reg["captures"]}
    assert by_id["temp_video_1"]["format"] == "mp4" and by_id["temp_video_1"]["recorded"] is None
    assert by_id["Jewel"]["companions"] == ["sources/Insta360Export/ExportfromInsta360Studio/Jewel.gpx"]


def test_scan_is_idempotent_and_keeps_notes(data_root):
    first = sli.scan(data_root)
    first["captures"][0]["notes"] = "kept"
    sli.registry_path(data_root).write_text(json.dumps(first))
    second = sli.scan(data_root)
    assert second["captures"][0]["notes"] == "kept"
    assert sli.scan(data_root) == second


def test_stem_collision_gets_hash_suffix(data_root):
    other = data_root / "sources/sli-data/DCIM/Camera02"
    other.mkdir(parents=True)
    (other / "Jewel.mp4").write_bytes(b"different")
    ids = [c["id"] for c in sli.scan(data_root)["captures"]]
    assert "Jewel" in ids and f"Jewel-{hashlib.sha256(b'different').hexdigest()[:8]}" in ids


def test_resolve_and_verify(data_root):
    sli.scan(data_root)
    p = sli.resolve(data_root, "temp_video_1")
    assert p.read_bytes() == b"bbbb"
    with pytest.raises(KeyError):
        sli.resolve(data_root, "nope")
    assert sli.verify(data_root) == []
    p.write_bytes(b"bbbbb")
    assert sli.verify(data_root) == [{"id": "temp_video_1", "problem": "size-changed"}]
    p.write_bytes(b"xxxx")
    assert sli.verify(data_root) == []
    assert sli.verify(data_root, full=True) == [{"id": "temp_video_1", "problem": "hash-changed"}]
    p.unlink()
    assert sli.verify(data_root) == [{"id": "temp_video_1", "problem": "missing"}]
    with pytest.raises(FileNotFoundError):
        sli.resolve(data_root, "temp_video_1")
```

- [ ] **Step 2: Run to verify they fail**

Run: `uv run pytest tests/test_sli_sources.py -q`
Expected: FAIL, `ModuleNotFoundError: world2.capture.sli_sources`

- [ ] **Step 3: Implement the Produces list in `src/world2/capture/sli_sources.py`**

Rules the tests do not fully pin:
- Captures are the non-sidecar files directly inside each capture directory (not recursive) whose lower-cased suffix is in `CAPTURE_EXTS`. A missing capture directory is skipped.
- Companions of `X`: a same-directory file with the same stem and suffix `.gpx`; and, for a stem `VID_<a>_<b>_00_<n>`, the file `LRV_<a>_<b>_01_<n>.lrv`.
- Copies: walk the whole root once, skipping sidecars and the capture's own path; a file is a copy when its size equals a registered capture's size and its hash matches. Only size matches are hashed.
- An existing entry (matched by `path`) keeps its `id`, `sha256` and `notes` when its size is unchanged; it is not re-hashed. `copies` and `companions` are recomputed every scan.
- A new file whose hash equals an existing capture's hash is not a second capture; it is added to that capture's `copies`.
- Captures are sorted by `id`.

- [ ] **Step 4: Run to verify they pass**

Run: `uv run pytest tests/test_sli_sources.py -q`
Expected: PASS (5 tests)

---

### Task 2: Ingest records, backfill, report, command line

**Files:**
- Modify: `src/world2/capture/sli_sources.py`
- Test: `tests/test_sli_sources.py`

**Interfaces:**
- Consumes: `load_registry`, `scan`, `resolve`, `sha256_file` from Task 1.
- Produces:
  - `COPY_OWNERS = {"sources/sli-data/foundry-fixtures": "spatial-data-foundry"}`
  - `ingests_path(root: Path, product: str) -> Path` → `root / "products" / product / "ingests.jsonl"`
  - `record(root: Path, product: str, capture_id: str, run: str, outputs: str, params: dict[str, Any] | None = None, status: str = "ok", notes: str = "", supersedes: str | None = None, check_hash: bool = False) -> dict[str, Any]`
  - `read_ingests(root: Path, product: str) -> list[dict[str, Any]]`
  - `backfill(root: Path) -> int` — number of records added
  - `report(root: Path) -> dict[str, Any]` → `{"captures": [{"id", "ingests": [...]}], "unused": [ids], "problems": verify(root)}`
  - `main(argv: Sequence[str] | None = None) -> int`
- Ingest record keys: `schema_version`, `ingest_id` (`<product>-<UTC yyyymmddThhmmssZ>-<6 hex>`), `product`, `capture_id`, `capture_sha256`, `at` (UTC ISO 8601), `run`, `outputs`, `params`, `status`, `notes`, `supersedes`.

- [ ] **Step 1: Write the failing tests**

```python
def test_record_appends_to_the_products_own_file(data_root):
    sli.scan(data_root)
    a = sli.record(
        data_root, "world2", "Jewel", run="artifacts/capture/jewel/manifest.json", outputs="artifacts/capture/jewel"
    )
    b = sli.record(data_root, "wldex", "Jewel", run="r2", outputs="o2", status="failed")
    assert a["capture_sha256"] == hashlib.sha256(b"cc").hexdigest() and a["schema_version"] == 1
    assert [r["ingest_id"] for r in sli.read_ingests(data_root, "world2")] == [a["ingest_id"]]
    assert [r["status"] for r in sli.read_ingests(data_root, "wldex")] == ["failed"]
    assert a["ingest_id"] != b["ingest_id"]


def test_record_refuses_unknown_missing_or_changed(data_root):
    sli.scan(data_root)
    with pytest.raises(KeyError):
        sli.record(data_root, "world2", "nope", run="r", outputs="o")
    p = sli.resolve(data_root, "Jewel")
    p.write_bytes(b"ccc")
    with pytest.raises(ValueError, match="Jewel"):
        sli.record(data_root, "world2", "Jewel", run="r", outputs="o")
    p.write_bytes(b"xx")
    sli.record(data_root, "world2", "Jewel", run="r", outputs="o")  # same size: accepted
    with pytest.raises(ValueError, match="Jewel"):
        sli.record(data_root, "world2", "Jewel", run="r", outputs="o", check_hash=True)
    assert len(sli.read_ingests(data_root, "world2")) == 1


def test_backfill_from_copies_is_idempotent(data_root):
    fx = data_root / "sources/sli-data/foundry-fixtures/2026-11-10/control"
    fx.mkdir(parents=True)
    (fx / "control.insv").write_bytes(b"bbbb")
    sli.scan(data_root)
    assert sli.backfill(data_root) == 2 and sli.backfill(data_root) == 0
    w = sli.read_ingests(data_root, "wldex")
    assert [(r["capture_id"], r["status"], r["outputs"]) for r in w] == [
        (
            "VID_20260819_104807_00_001",
            "backfilled-from-copy",
            "products/wldex/dotdemo/run1/source/VID_20260819_104807_00_001.mp4",
        )
    ]
    assert sli.read_ingests(data_root, "spatial-data-foundry")[0]["capture_id"] == "temp_video_1"


def test_report_lists_usage_unused_and_problems(data_root):
    sli.scan(data_root)
    sli.backfill(data_root)
    rep = sli.report(data_root)
    assert rep["unused"] == ["Jewel", "temp_video_1"] and rep["problems"] == []
    used = next(c for c in rep["captures"] if c["id"] == "VID_20260819_104807_00_001")
    assert [i["product"] for i in used["ingests"]] == ["wldex"]


def test_cli_round_trip(data_root, capsys):
    assert sli.main(["--root", str(data_root), "scan"]) == 0
    assert (
        sli.main(
            [
                "--root",
                str(data_root),
                "record",
                "--product",
                "world2",
                "--capture",
                "Jewel",
                "--run",
                "r",
                "--outputs",
                "o",
            ]
        )
        == 0
    )
    assert sli.main(["--root", str(data_root), "report"]) == 0
    assert "Jewel" in capsys.readouterr().out
    (data_root / "sources/Insta360Export/ExportfromInsta360Studio/Jewel.mp4").unlink()
    assert sli.main(["--root", str(data_root), "verify"]) == 1
    assert sli.main(["--root", str(data_root / "absent"), "scan"]) == 2
```

- [ ] **Step 2: Run to verify they fail**

Run: `uv run pytest tests/test_sli_sources.py -q`
Expected: 5 pass, 5 FAIL with `AttributeError` on `record` / `backfill` / `report` / `main`

- [ ] **Step 3: Implement the Produces list**

Rules the tests do not fully pin:
- `record` always checks the file exists with the registered size; it hashes only with `check_hash=True`.
- `backfill`: a copy under `products/<name>/…` belongs to `<name>`; a copy under a `COPY_OWNERS` prefix belongs to that product; other copies get no record. One record per copy path, with `run` `"backfill"`, `outputs` the copy path, `notes` `"inferred: product holds a copy of this capture"`. A copy path already present as `outputs` of a `backfilled-from-copy` record is skipped.
- Command line: `sli_sources.py [--root DIR] {scan,verify,record,report}`. `--root` defaults to `$SLI_DATA_ROOT`, else the parent of the script's directory. `scan` runs `scan` then `backfill` (`--no-backfill` skips it). `verify --full` hashes. `record` takes `--product --capture --run --outputs [--status] [--notes] [--param KEY=VALUE]… [--supersedes] [--check-hash]`. `report` prints one line per capture and its ingests; `--json` prints the dict.
- Exit codes: `0` success; `1` when `verify` or `report` finds problems; `2` when the root is not a directory, or for an unknown capture or a refused record (message on stderr, no traceback).
- End the module with `if __name__ == "__main__": raise SystemExit(main())`.

- [ ] **Step 4: Run to verify they pass**

Run: `uv run pytest tests/test_sli_sources.py -q`
Expected: PASS (10 tests)

---

### Task 3: world2 capture stage reads a capture by ID

**Files:**
- Modify: `src/world2/capture/ingest.py` (the `files = sorted(...)` line)
- Modify: `src/world2/stages.py` (`stage_capture`, the `photos`/`video` branch and its return)
- Test: `tests/test_sli_sources.py`

**Interfaces:**
- Consumes: `sli_sources.resolve`, `sli_sources.record`, `sli_sources.read_ingests`.
- Produces: capture config `source: {kind: video, capture: <id>}` as an alternative to `path`; environment variable `SLI_DATA_ROOT`; stage metrics gain `capture_id` and `ingest_id` when a capture ID was used.

- [ ] **Step 1: Write the failing tests**

```python
def test_ingest_skips_appledouble_sidecars(tmp_path):
    src = tmp_path / "photos"
    src.mkdir()
    cv2.imwrite(str(src / "a.jpg"), np.zeros((8, 8, 3), np.uint8))
    (src / "._a.jpg").write_bytes(b"\x00\x05\x16\x07")
    meta = ingest(src, tmp_path / "frames")
    assert meta["names"] == ["00000"]


def test_capture_source_from_id(data_root, tmp_path, monkeypatch):
    # replace one registered capture with a real 4-frame 32x24 mp4 written with cv2.VideoWriter, then scan
    ...
    monkeypatch.setenv("SLI_DATA_ROOT", str(data_root))
    src = {
        "kind": "video",
        "capture": "clip",
        "target_frames": 2,
        "pose_source": "cameras_json",
        "cameras_json": str(cams),
    }
    metrics = run_capture_stage(tmp_path / "ws", "demo", src)  # helper: StageContext + stage_capture
    rec = sli.read_ingests(data_root, "world2")
    assert len(rec) == 1 and rec[0]["capture_id"] == "clip" and rec[0]["status"] == "ok"
    assert rec[0]["params"]["scene"] == "demo" and rec[0]["outputs"].endswith("artifacts/capture/demo")
    assert metrics["capture_id"] == "clip" and metrics["ingest_id"] == rec[0]["ingest_id"]


def test_capture_id_without_root_fails_before_writing(tmp_path, monkeypatch):
    monkeypatch.delenv("SLI_DATA_ROOT", raising=False)
    with pytest.raises(RuntimeError, match="SLI_DATA_ROOT"):
        run_capture_stage(tmp_path / "ws", "demo", {"kind": "video", "capture": "clip"})
    assert not (tmp_path / "ws/artifacts/capture/demo/frames").exists()


def test_capture_id_with_unmounted_root_fails(tmp_path, monkeypatch):
    monkeypatch.setenv("SLI_DATA_ROOT", str(tmp_path / "not-mounted"))
    with pytest.raises(RuntimeError, match="not-mounted"):
        run_capture_stage(tmp_path / "ws", "demo", {"kind": "video", "capture": "clip"})
```

The `cameras_json` file holds cameras named `00000`, `00001` (the names ingest gives sampled video frames) so the stage needs no COLMAP run; build them with `world2.common.camera.Camera` and `save_cameras`.

- [ ] **Step 2: Run to verify they fail**

Run: `uv run pytest tests/test_sli_sources.py -q`
Expected: 10 pass, 4 FAIL (`names == ['00001']`; `KeyError: 'path'` ×3)

- [ ] **Step 3: Implement**

- `ingest.py`: exclude files whose name starts with `._` from `files`.
- `stages.py`: when `src` has `capture`, read `SLI_DATA_ROOT` (unset → `RuntimeError` naming the variable; not a directory → `RuntimeError` naming the path), call `resolve`, and use the result as the ingest path. Giving both `capture` and `path` is a `ValueError`. After poses are written, call `record(root, "world2", capture_id, run=str(ctx.out / "manifest.json"), outputs=str(ctx.out), params={"scene": ctx.scene, "max_side": …, "target_frames": …, "pose_source": …})` and add `capture_id` and `ingest_id` to the returned metrics. Import `sli_sources` inside the branch, as the other stage imports are.

- [ ] **Step 4: Run the whole check**

Run: `make check`
Expected: ruff and mypy clean; 180 passed, 1 deselected (166 before + 14)

---

### Task 4: Install on the drive, populate, document

**Files:**
- Create on the drive: `tools/sli_sources.py`, `sources/captures.json`, `products/world2/ingests.jsonl` (empty), and the `ingests.jsonl` files `scan` writes
- Modify on the drive: `catalog.json`, `README.md`
- Modify in the repo: `docs/01-architecture.md` (capture source kinds), `memory/DECISIONS.md` (new ADR-020), `memory/SESSION_LOG.md`, `CLAUDE.md` (one line under Dev commands), spec status → `implemented`

- [ ] **Step 1: Check the drive is ready**

Run: `df -h '/Volumes/WD Passport'` and `ls '/Volumes/WD Passport/6.SLI'`
Expected: mounted, more than 1 GB free, the six known entries present. Save `find '/Volumes/WD Passport/6.SLI' -type f -not -name '._*' -not -name '.DS_Store' | sort` to the scratchpad as the "before" listing.

- [ ] **Step 2: Install and populate**

```bash
R='/Volumes/WD Passport/6.SLI'
mkdir -p "$R/tools" "$R/products/world2"
cp src/world2/capture/sli_sources.py "$R/tools/sli_sources.py"
python3 "$R/tools/sli_sources.py" scan
: >> "$R/products/world2/ingests.jsonl"
python3 "$R/tools/sli_sources.py" verify --full
python3 "$R/tools/sli_sources.py" report
```

Expected: about 28 captures registered; `verify --full` exits 0; `report` shows the August clip `VID_20260819_104807_00_001` with four WLdex backfilled records and `VID_20261009_111325_00_017` with one Foundry record.

- [ ] **Step 3: Prove nothing else changed**

Take the "after" listing the same way and `diff` it with "before".
Expected: only added lines, all under `tools/`, `sources/captures.json`, `products/world2/`, `products/wldex/ingests.jsonl`, `products/spatial-data-foundry/ingests.jsonl`.

- [ ] **Step 4: Update the drive catalog and README**

Add `catalog.json` entries for `sources/captures.json` (role `capture registry`), `tools` (role `shared tooling`), `products/world2` and `products/spatial-data-foundry` (role `product ingest records`), each `used_by` the three products; add `world2` to `used_by` of both `sources/*` entries; set `updated`. Add matching rows to the `README.md` table and a "Tracking ingests" section giving the four commands and the rule "record every ingest in your own `products/<name>/ingests.jsonl`". Validate with `python3 -m json.tool "$R/catalog.json"`.

- [ ] **Step 5: Update repo docs**

Architecture doc: the `capture` key and `SLI_DATA_ROOT`. ADR-020: index-only registry, chosen over reorganising and over a content-addressed store, with the reasons in the spec. Session log entry per the CLAUDE.md convention. Then run `make check` once more.
Expected: 180 passed.
