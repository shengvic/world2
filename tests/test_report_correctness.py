"""Report correctness: strict report JSON (a NaN or infinite number is written as null and its path listed under
`nonfinite_nulls`), the GPU-hours split against the scene's declared chain, the real re-localisation section read
from the record's config and arm order, and the largest move during the settle. Everything is written in `tmp_path`;
the stored results pages are only read."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from typer.testing import CliRunner

from world2.cli import app
from world2.common.io import NONFINITE_NULLS, finite_or_null, finite_report, load_json, save_json, save_json_strict
from world2.eval import acceptance_report as ar
from world2.eval import relocalize_real as rr
from world2.eval import report as rp
from world2.eval.gates import load_register
from world2.eval.relocalize_real import RealRelocConfig
from world2.kaggle.artifacts import write_manifest

ROOT = Path(__file__).resolve().parents[1]
SCENE = "den"
NAN, INF = float("nan"), float("inf")
NONFINITE_WORD = re.compile(r"\b(nan|inf|infinity)\b", re.IGNORECASE)
CLEAN = {"commit": "abc123", "when": "2026-12-01T00:00:00+00:00", "dirty": False}


def _no_constant(token: str) -> Any:
    raise AssertionError(f"non-standard JSON token {token!r}")


def _strict(text: str) -> Any:
    """`text` parsed as strict JSON: NaN, Infinity and -Infinity raise."""
    return json.loads(text, parse_constant=_no_constant)


def _stage(art: Path, stage: str, metrics: dict[str, Any], scene: str = SCENE) -> Path:
    """`<art>/<stage>/<scene>/` with `metrics.json` and a manifest, both written as a stage writes them (NaN kept)."""
    d = art / stage / scene
    d.mkdir(parents=True, exist_ok=True)
    save_json(d / "metrics.json", metrics)
    write_manifest(d, stage, scene, "done", {}, [], metrics)
    return d


# ---- the sanitizer ---------------------------------------------------------------------------------------------


def test_finite_or_null_replaces_only_nonfinite_floats_and_names_their_paths() -> None:
    obj = {
        "a": 1.5,
        "b": NAN,
        "c": [1, INF, {"d": -INF, "e": 0.0}],
        "f": True,
        "g": "nan",
        "h": None,
        "i": 3,
        "j": (2.0, NAN),
    }
    clean, paths = finite_or_null(obj)
    assert clean == {
        "a": 1.5,
        "b": None,
        "c": [1, None, {"d": None, "e": 0.0}],
        "f": True,
        "g": "nan",
        "h": None,
        "i": 3,
        "j": [2.0, None],
    }
    assert paths == ["b", "c.1", "c.2.d", "j.1"]
    assert type(clean["i"]) is int and type(clean["f"]) is bool and type(clean["c"][0]) is int
    assert obj["b"] != obj["b"]  # the input is not changed (NaN is still there)


def test_finite_or_null_converts_numpy_values() -> None:
    obj = {"x": np.float32("nan"), "y": np.array([1.0, np.inf]), "z": np.int64(4), "w": np.bool_(True),
           "v": np.float64(2.5)}  # fmt: skip
    clean, paths = finite_or_null(obj, "stages.recon")
    assert clean == {"x": None, "y": [1.0, None], "z": 4, "w": True, "v": 2.5}
    assert type(clean["z"]) is int and type(clean["w"]) is bool and type(clean["v"]) is float
    assert paths == ["stages.recon.x", "stages.recon.y.1"]
    _strict(json.dumps(clean, allow_nan=False))


def test_finite_report_adds_the_key_only_when_something_was_replaced() -> None:
    finite = {"scene": SCENE, "stages": {"recon": {"psnr": 24.1}}}
    assert finite_report(finite) == finite and NONFINITE_NULLS not in finite_report(finite)
    out = finite_report({"stages": {"recon": {"psnr": NAN}}, NONFINITE_NULLS: ["stages.old.value"]})
    assert out["stages"]["recon"]["psnr"] is None
    assert out[NONFINITE_NULLS] == ["stages.old.value", "stages.recon.psnr"]  # merged with what it held, sorted
    assert finite_report(out) == out  # a written report passes through unchanged


def test_strict_writer_refuses_nan_and_load_json_reads_old_files(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        save_json_strict(tmp_path / "r.json", {"x": NAN})
    assert not (tmp_path / "r.json").exists()
    old = tmp_path / "old.json"
    old.write_text('{"x": NaN, "y": Infinity}', encoding="utf-8")  # a report written before strict JSON
    loaded = load_json(old)
    assert np.isnan(loaded["x"]) and loaded["y"] == INF


# ---- the writers -----------------------------------------------------------------------------------------------


def test_write_report_writes_strict_json_and_lists_the_nulls(tmp_path: Path) -> None:
    art = tmp_path / "artifacts"
    _stage(art, "recon", {"psnr": NAN, "ssim": 0.81, "seconds": 3600.0, "per_view_psnr": [24.0, INF]})
    rep = rp.write_report(art, SCENE, tmp_path / "eval")
    text = (tmp_path / "eval" / "report.json").read_text(encoding="utf-8")
    assert "NaN" not in text and "Infinity" not in text
    written = _strict(text)
    assert written[NONFINITE_NULLS] == ["stages.recon.per_view_psnr.1", "stages.recon.psnr"]
    assert written == rep and written["stages"]["recon"]["psnr"] is None
    page = (tmp_path / "eval" / "report.md").read_text(encoding="utf-8")
    assert not NONFINITE_WORD.search(page)
    assert "`stages.recon.psnr`" in page and "written as null and left out below" in page


def test_report_command_writes_strict_json(tmp_path: Path) -> None:
    src = tmp_path / "pulled" / "report.json"
    src.parent.mkdir()
    src.write_text(json.dumps({"scene": "strictroom", "stages": {"recon": {"psnr": NAN, "ssim": 0.8}}}))
    assert "NaN" in src.read_text()  # the pulled file is not strict
    out = tmp_path / "page.md"
    res = CliRunner().invoke(app, ["report", "--json", str(src), "--scene", "strictroom", "--out", str(out)])
    assert res.exit_code == 0, res.output
    written = _strict(out.with_suffix(".json").read_text(encoding="utf-8"))
    assert written[NONFINITE_NULLS] == ["stages.recon.psnr"] and written["stages"]["recon"]["psnr"] is None
    assert not NONFINITE_WORD.search(out.read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    ("flag", "input_name", "out_name"),
    [
        ("--json", "page.json", "page.md"),  # the .json beside the page is the input (the 2026-12 overwrite)
        ("--json", "page.json", "page.json"),  # the page itself is the input
        ("--acceptance", "page.json", "page.md"),
        ("--evidence-map", "page.yaml", "page.yaml"),
    ],
)
def test_report_command_refuses_to_overwrite_an_input(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, flag: str, input_name: str, out_name: str
) -> None:
    # deferred finding F1: `--json docs/results/<scene>.json --out docs/results/<scene>.md` wrote the page's .json over
    # its own input (NaN -> null); a file the command would write that resolves to an input exits 2, nothing written
    work = tmp_path / "work"
    work.mkdir()
    rep = {"scene": "strictroom", "stages": {"recon": {"psnr": NAN, "ssim": 0.8}}}
    src = work / "pulled.json"
    src.write_text(json.dumps(rep))
    target = work / input_name
    if flag == "--json":
        target.write_text(json.dumps(rep))
        args = ["--json", str(target)]
    elif flag == "--acceptance":
        target.write_text(json.dumps({"scene": "strictroom", "gates": []}))
        args = ["--json", str(src), "--acceptance", str(target)]
    else:
        target.write_text("scene: strictroom\n")
        args = ["--json", str(src), "--evidence-map", str(target)]
    before = {p.name: p.read_bytes() for p in work.iterdir()}
    monkeypatch.chdir(work)  # a relative --out still resolves to the input
    res = CliRunner().invoke(app, ["report", *args, "--scene", "strictroom", "--out", out_name])
    assert res.exit_code == 2, res.output
    assert flag in res.output and "nothing written" in res.output
    assert {p.name: p.read_bytes() for p in work.iterdir()} == before  # the input unchanged, no file added


def _tree(root: Path) -> dict[str, bytes]:
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def _edit_stage(root: Path, scene: str = "strictroom") -> Path:
    """`<root>/edit/<scene>/`: the stage index, its manifest and one edit's own `metrics.json` (`demo/`)."""
    d = _stage(root, "edit", {"edits": {"demo": {"path": "demo/metrics.json"}}}, scene)
    (d / "demo").mkdir()
    save_json(d / "demo" / "metrics.json", {"locality_psnr": 37.8})
    return d


@pytest.mark.parametrize(
    ("flag", "stage", "page"),
    [
        ("--add-artifacts", "edit", "metrics.md"),  # the .json beside the page is the edit stage's index
        ("--add-artifacts", "edit", "demo/metrics.md"),  # an edit's own metrics.json
        ("--add-artifacts", "edit", "manifest.md"),  # the stage's manifest
        ("--artifacts", "recon", "metrics.md"),  # a stage `collect` reads
        ("--artifacts", "recon", "manifest.md"),
    ],
)
def test_report_command_refuses_to_overwrite_a_file_it_reads(tmp_path: Path, flag: str, stage: str, page: str) -> None:
    # review M1: `--add-artifacts <root> --out <root>/edit/<scene>/metrics.md` wrote the page's .json over the edit
    # stage's metrics.json; every file read under --artifacts / --add-artifacts counts as an input
    root = tmp_path / "artifacts"
    if stage == "edit":
        _edit_stage(root)
    else:
        _stage(root, "recon", {"psnr": 25.0}, "strictroom")
    src = tmp_path / "pulled.json"
    src.write_text(json.dumps({"scene": "strictroom", "stages": {"recon": {"psnr": 25.0}}}))
    args = ["--artifacts", str(root)] if flag == "--artifacts" else ["--json", str(src), "--add-artifacts", str(root)]
    out = root / stage / "strictroom" / page
    before = _tree(tmp_path)
    res = CliRunner().invoke(app, ["report", *args, "--scene", "strictroom", "--out", str(out)])
    assert res.exit_code == 2, res.output
    assert "reads" in res.output and "nothing written" in res.output
    assert _tree(tmp_path) == before  # every file unchanged, no file added


def test_report_command_refuses_a_hard_link_to_an_input(tmp_path: Path) -> None:
    # review M2: a path that names the input under another spelling resolves elsewhere; the same file is refused
    work = tmp_path / "work"
    work.mkdir()
    src = work / "pulled.json"
    src.write_text(json.dumps({"scene": "strictroom", "stages": {"recon": {"psnr": NAN}}}))
    os.link(src, work / "page.json")
    before = _tree(work)
    res = CliRunner().invoke(app, ["report", "--json", str(src), "--scene", "strictroom", "--out", f"{work}/page.md"])
    assert res.exit_code == 2, res.output
    assert "--json" in res.output and "nothing written" in res.output
    assert _tree(work) == before


def test_report_command_refuses_a_case_variant_of_an_input(tmp_path: Path) -> None:
    # review M2: on a case-insensitive file system (APFS, NTFS) `--json Page.json --out page.md` wrote over Page.json
    work = tmp_path / "work"
    work.mkdir()
    src = work / "Page.json"
    src.write_text(json.dumps({"scene": "strictroom", "stages": {"recon": {"psnr": NAN}}}))
    if not (work / "page.json").exists():
        pytest.skip("case-sensitive file system: page.json is another file")
    before = _tree(work)
    res = CliRunner().invoke(app, ["report", "--json", str(src), "--scene", "strictroom", "--out", f"{work}/page.md"])
    assert res.exit_code == 2, res.output
    assert "--json" in res.output and "nothing written" in res.output
    assert _tree(work) == before


def test_recording_reads_lists_the_files_read_inside_the_block_only(tmp_path: Path) -> None:
    from world2.common.config import load_yaml
    from world2.common.io import recording_reads

    a, b = tmp_path / "a.json", tmp_path / "b.yaml"
    save_json(a, {"x": 1})
    b.write_text("y: 2\n")
    load_json(a)
    with recording_reads() as reads:
        load_json(a)
        load_yaml(b)
    load_json(a)
    assert reads == [a, b]


def test_acceptance_writer_writes_strict_json(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ar, "git_state", lambda repo_root: dict(CLEAN))
    configs = tmp_path / "configs"
    (configs / "evidence").mkdir(parents=True)
    gate = {"id": "M2.simroom_recovery", "milestone": "M2", "text": "recovery", "scope": "synthetic",
            "comparator": ">=", "threshold": 0.8, "binding": True, "requires_stage": "proxy",
            "evidence": {"source": "synthetic_acceptance", "key": "gates.object_recovery.value"}}  # fmt: skip
    (configs / "gates.yaml").write_text(yaml.safe_dump([gate]))
    (configs / "gate_exceptions.yaml").write_text("[]\n")
    (configs / "attestations.yaml").write_text("[]\n")
    source = {"path": "validation/synthetic-acceptance.json", "base": "evidence", "kernel": None, "split_key": None,
              "split": None}  # fmt: skip
    emap = {"scene": "simroom", "kind": "synthetic", "stages": ["proxy"], "synthetic": None,
            "sources": {"synthetic_acceptance": source}}  # fmt: skip
    (configs / "evidence" / "simroom.yaml").write_text(yaml.safe_dump(emap, sort_keys=False))
    decisions = tmp_path / "memory" / "DECISIONS.md"
    decisions.parent.mkdir()
    decisions.write_text("# Decisions\n")
    evidence = tmp_path / "out"
    (evidence / "validation").mkdir(parents=True)
    (evidence / "validation" / "synthetic-acceptance.json").write_text('{"gates": {"object_recovery": {"value": NaN}}}')
    out, docs = tmp_path / "out" / "acceptance", tmp_path / "docs" / "results"
    code = ar.run_acceptance("simroom", evidence, out, configs / "evidence" / "simroom.yaml", docs,
                             configs / "gates.yaml", configs / "gate_exceptions.yaml", decisions,
                             configs / "attestations.yaml", tmp_path, echo=lambda _: None)  # fmt: skip
    assert code in (1, 2)  # a NaN is a verdict on the value, not a configuration error (3)
    for path in (out / "simroom.json", docs / "simroom.acceptance.json"):
        text = path.read_text(encoding="utf-8")
        assert "NaN" not in text and "Infinity" not in text
        written = _strict(text)
        assert written[NONFINITE_NULLS] == ["gates.0.default.value"], path
        assert written["gates"][0]["default"]["value"] is None and written["gates"][0]["status"] == "pending"
    # the page names the value only in the gate's reason (a sentence from the evaluator, kept as it is); the value
    # cell is "—" like any missing value
    page = (out / "simroom.md").read_text(encoding="utf-8")
    reason = "expected a finite number, got nan"
    assert reason in page and written["gates"][0]["default"]["reason"] == reason
    assert not NONFINITE_WORD.search(page.replace(reason, ""))


@pytest.mark.parametrize("name", ["living_room", "mipnerf360_room"])
def test_stored_reports_render_without_nan(tmp_path: Path, name: str) -> None:
    """The stored `report.json` of a results page (read only) renders with no bare nan or inf, before and after the
    strict pass; the strict copy, written in `tmp_path`, parses as strict JSON."""
    stored = load_json(ROOT / "docs" / "results" / f"{name}.json")
    assert not NONFINITE_WORD.search(rp.to_markdown(stored))
    strict = finite_report(stored)
    assert not NONFINITE_WORD.search(rp.to_markdown(strict))
    save_json_strict(tmp_path / f"{name}.json", strict)
    written = _strict((tmp_path / f"{name}.json").read_text(encoding="utf-8"))
    if name == "living_room":  # 20 NaN in the stored file: five planning means under four protocols
        means = {"mean_closest", "mean_drift_deg", "mean_drift_m", "mean_final_dist", "mean_start_dist"}
        protocols = {"planning", "planning_gt", "planning_head", "planning_noreloc"}
        nulls = written[NONFINITE_NULLS]
        assert len(nulls) == 20
        assert {tuple(p.split(".")[1:]) for p in nulls} == {("jepa_plan_eval", p, m) for p in protocols for m in means}
    else:
        assert NONFINITE_NULLS not in written


# ---- GPU-hours split against the scene's declared chain ----------------------------------------------------------

ACCEL = {"recon": "NvidiaTeslaT4", "proxy": "NvidiaTeslaT4", "rollouts": "NvidiaTeslaT4",
         "reloc_real": "NvidiaTeslaT4", "refiner_train": "NvidiaTeslaT4", "eval": None}  # fmt: skip
CHAIN = ["capture", "recon", "proxy", "rollouts", "eval"]


def _gpu_tree(tmp_path: Path, emap: dict[str, Any] | str | None) -> tuple[Path, Path]:
    """Artifacts with recon (1 h) and rollouts (0.25 h) manifests, and a configs root naming an accelerator for
    recon, proxy, rollouts, reloc_real and refiner_train; with `emap`, `configs/evidence/den.yaml` holds it."""
    configs = tmp_path / "configs"
    (configs / "kaggle").mkdir(parents=True)
    for stage, acc in ACCEL.items():
        (configs / "kaggle" / f"{stage}.yaml").write_text(yaml.safe_dump({"accelerator": acc, "timeout_s": 3600}))
    if emap is not None:
        (configs / "evidence").mkdir()
        text = emap if isinstance(emap, str) else yaml.safe_dump(emap, sort_keys=False)
        (configs / "evidence" / f"{SCENE}.yaml").write_text(text)
    art = tmp_path / "artifacts"
    _stage(art, "recon", {"seconds": 3600.0})
    _stage(art, "rollouts", {"seconds": 900.0})
    return art, configs


def _map(scene: str = SCENE, stages: list[str] | None = None) -> dict[str, Any]:
    return {"scene": scene, "kind": "synthetic", "stages": stages or CHAIN, "synthetic": None, "sources": {}}


def test_gpu_hours_splits_not_found_against_the_declared_chain(tmp_path: Path) -> None:
    art, configs = _gpu_tree(tmp_path, _map())
    hours = rp.gpu_hours(art, SCENE, configs)
    assert hours["per_stage"] == {"recon": 1.0, "rollouts": 0.25} and hours["total"] == 1.25
    assert hours["chain"] == CHAIN and hours["chain_source"] == f"configs/evidence/{SCENE}.yaml"
    assert hours["missing"] == ["proxy"]
    assert set(hours["outside_chain"]) == {"reloc_real", "refiner_train"}
    assert set(hours["not_found"]) == set(hours["missing"]) | set(hours["outside_chain"])
    assert hours["outside_chain"] == [s for s in hours["not_found"] if s in hours["outside_chain"]]  # pipeline order


@pytest.mark.parametrize("emap", [None, _map(scene="other"), "scene: [not, a, map\n"])
def test_gpu_hours_without_a_usable_map_keeps_one_list(tmp_path: Path, emap: Any) -> None:
    """No map, a map for another scene or one that does not load: the split fields are null; the sum and the
    not-found list are those of a scene with a map."""
    art, configs = _gpu_tree(tmp_path / "plain", emap)
    hours = rp.gpu_hours(art, SCENE, configs)
    assert hours["chain"] is None and hours["chain_source"] is None
    assert hours["outside_chain"] is None and hours["missing"] is None
    art_m, configs_m = _gpu_tree(tmp_path / "mapped", _map())
    mapped = rp.gpu_hours(art_m, SCENE, configs_m)
    for key in ("per_stage", "total", "not_found", "rule"):
        assert hours[key] == mapped[key], key


def test_gpu_hours_page_shows_the_two_groups(tmp_path: Path) -> None:
    art, configs = _gpu_tree(tmp_path, _map())
    hours = rp.gpu_hours(art, SCENE, configs)
    lines = rp.gpu_hours_section({"gpu_hours": hours})
    outside = ", ".join(hours["outside_chain"])
    assert f"Not part of this scene's chain (not counted): {outside}." in lines
    assert "Declared for this scene, manifest not found (not counted, the total is a lower bound): proxy." in lines
    assert f"The scene's chain is the `stages:` list of `configs/evidence/{SCENE}.yaml`." in lines
    assert not [ln for ln in lines if ln.startswith("Not found (listed, not counted)")]
    assert lines[-2] == rp.GPU_HOURS_LIMITS


@pytest.mark.parametrize("split", [False, True])
def test_gpu_hours_page_of_an_old_record_prints_the_old_line(split: bool) -> None:
    gh: dict[str, Any] = {"per_stage": {"recon": 1.0}, "total": 1.0, "not_found": ["proxy", "reloc_real"],
                          "rule": rp.GPU_HOURS_RULE}  # fmt: skip
    if split:  # written without a map: the split fields are null
        gh.update(chain=None, chain_source=None, outside_chain=None, missing=None)
    lines = rp.gpu_hours_section({"gpu_hours": gh})
    assert "Not found (listed, not counted): proxy, reloc_real." in lines
    assert not [ln for ln in lines if ln.startswith(("Not part of this scene's chain", "Declared for this scene"))]


# ---- real re-localisation: the record's config and arm order ----------------------------------------------------

DEFAULT_TEXT = ("0.10–0.25", "5–12°", "0.1 m and 5°", "0.3 m and 15°", "seed 0")


def _arm(pos: float, rot: float) -> dict[str, float]:
    return {"median_position_m": pos, "worst_position_m": 2 * pos, "median_rotation_deg": rot,
            "worst_rotation_deg": 2 * rot}  # fmt: skip


def _record(**extra: Any) -> dict[str, Any]:
    arms = {"real": _arm(0.21, 3.1), "control_rendered": _arm(0.23, 3.3), "control_no_offset": _arm(0.0, 0.0)}
    arms["control_no_offset"]["within_one_step_share"] = 0.95
    return {"schema": "world2.real-reloc/1", "status": "ok", "n_frames": 40, "arms": arms, **extra}


def _section(tmp_path: Path, record: dict[str, Any]) -> list[str]:
    """The page section of `record`, saved as the stage saves it (sorted keys) and read back by the report."""
    save_json(tmp_path / "artifacts" / "reloc_real" / SCENE / "real-reloc.json", record)
    collected = rp.collect_real_reloc(tmp_path / "artifacts", SCENE)
    assert collected is not None
    return rp.real_reloc_section({"real_reloc": collected})


def _row_order(lines: list[str]) -> list[str]:
    return [ln.split("|")[1].strip() for ln in lines if ln.startswith("| ") and not ln.startswith("| arm |")]


def test_real_reloc_section_reads_a_non_default_config(tmp_path: Path) -> None:
    cfg = rr.record_config(RealRelocConfig(seed=7, offset_m=(0.3, 0.5), offset_deg=(10.0, 20.0), fine_xy_m=0.2,
                                           fine_yaw_deg=8.0, gain_offset=True))  # fmt: skip
    # every number differs from the code's defaults, so each one on the page must come from the record
    cfg["reloc"].update(xy_m=0.6, yaw_deg=30.0)
    record = _record(config=cfg, one_step={"position_m": 0.2, "rotation_deg": 8.0},
                     arm_order=["control_no_offset", "control_gain_only", "real", "control_rendered"])  # fmt: skip
    record["arms"]["control_gain_only"] = _arm(0.11, 2.0)
    lines = _section(tmp_path, record)
    text = "\n".join(lines)
    assert "Reference poses are COLMAP's; the start is the reference moved 0.30–0.50 m and 10–20° in the plane." in text
    assert (
        "Search (the record's settings): steps of 0.6 m and 30°, then a second search from the result at 0.2 m and "
        "8°; start offsets drawn with seed 7."
    ) in text
    fitted = "; the observed image was fitted to the reference render (one gain and offset per channel)"
    assert f"- `real`: the real image, from the offset start{fitted}" in lines
    assert f"- `control_no_offset`: the real image, from the reference itself (no start offset){fitted}" in lines
    assert "- `control_gain_only`: an arm this report's code does not describe (shown under its recorded name)" in lines
    assert "40 held-out frames; control_no_offset within one search step (0.2 m and 8°): 95 %." in lines
    for default in (*DEFAULT_TEXT, rp.NOT_RECORDED):
        assert default not in text, default
    assert _row_order(lines) == ["control_no_offset", "control_gain_only", "real", "control_rendered"]
    labelled = [ln.split("`")[1] for ln in lines if ln.startswith("- `")]
    assert labelled == _row_order(lines)


def test_real_reloc_section_default_config_reads_as_before(tmp_path: Path) -> None:
    one_step = {"position_m": rr.ONE_STEP_M, "rotation_deg": rr.ONE_STEP_DEG}
    record = _record(config=rr.record_config(RealRelocConfig()), one_step=one_step, arm_order=list(rr.ARMS))
    lines = _section(tmp_path, record)
    assert "Reference poses are COLMAP's; the start is the reference moved 0.10–0.25 m and 5–12° in the plane." in lines
    assert "- `real`: the real image, from the offset start" in lines  # gain_offset false: no fitting named
    assert "40 held-out frames; control_no_offset within one search step (0.1 m and 5°): 95 %." in lines


def test_real_reloc_section_without_config_says_not_recorded(tmp_path: Path) -> None:
    record = _record()
    record["arms"]["control_extra"] = _arm(0.5, 9.0)
    lines = _section(tmp_path, record)
    text = "\n".join(lines)
    assert (
        "Reference poses are COLMAP's; the start offsets and the search settings are not recorded in this report."
    ) in lines
    assert (
        "40 held-out frames; control_no_offset within one search step (the step is not recorded in this report): 95 %."
    ) in lines
    assert "Arms, in the record's order:" not in text
    for default in DEFAULT_TEXT:
        assert default not in text, default
    # an older record has no `arm_order` and was saved with sorted keys: the code's order, then the other arms
    assert _row_order(lines) == [*rr.ARMS, "control_extra"]


def test_real_reloc_arm_order() -> None:
    arms = {"c": {}, "b": {}, "a": {}}
    assert rp.real_reloc_arm_order(["b", "a", "gone"], arms) == ["b", "a", "c"]
    assert rp.real_reloc_arm_order(None, {"x": {}, "real": {}, "control_no_offset": {}}) == [
        "real", "control_no_offset", "x"
    ]  # fmt: skip


# ---- the largest move during the settle -------------------------------------------------------------------------

LIMITATION = "the gate checks final rest, penetration and determinism, not the move"


def _sim_report(moved: dict[str, Any] | None) -> dict[str, Any]:
    ss: dict[str, Any] = {"ok": True, "deterministic": True, "max_penetration": 0.0012, "max_speed": 0.004}
    if moved is not None:
        ss["moved"] = moved
    return {
        "scene": SCENE,
        "stages": {
            "proxy": {"n_objects": 3, "n_dynamic": 2, "sim_sanity": dict(ss)},
            "rollouts": {"n_rollouts": 4, "sim_sanity": dict(ss)},
        },
    }


def test_settle_move_names_the_largest_move_and_its_object() -> None:
    assert rp.settle_move({"moved": {"51": 1.489, "25": 0.114}}) == f"1.489 m (object 51); {LIMITATION}"
    assert rp.settle_move({"moved": {"25": 0.114, "7": NAN}}) == f"0.114 m (object 25); {LIMITATION}"
    for ss in ({}, {"moved": {}}, {"moved": {"3": None}}, {"moved": [1.0]}):
        assert rp.settle_move(ss) is None


def test_settle_rows_on_the_scoreboard() -> None:
    with_moved = rp.scoreboard(_sim_report({"51": 1.489, "25": 0.114}))
    settle = [r for r in with_moved if r[2] == rp.SETTLE_MOVE_METRIC]
    assert settle == [
        ["M2", "proxy", rp.SETTLE_MOVE_METRIC, f"1.489 m (object 51); {LIMITATION}"],
        ["M3", "rollouts", rp.SETTLE_MOVE_METRIC, f"1.489 m (object 51); {LIMITATION}"],
    ]
    without = rp.scoreboard(_sim_report(None))
    assert without == [r for r in with_moved if r[2] != rp.SETTLE_MOVE_METRIC]
    assert "largest move" not in rp.to_markdown(_sim_report(None))


def test_settle_gate_has_no_displacement_threshold() -> None:
    raw = yaml.safe_load((ROOT / "configs" / "gates.yaml").read_text(encoding="utf-8"))
    (entry,) = [g for g in raw if g["id"] == "M2.mjcf_settles"]
    assert not re.search(r"moved|displacement|move", json.dumps(entry))
    (gate,) = [g for g in load_register(ROOT / "configs" / "gates.yaml") if g.id == "M2.mjcf_settles"]
    assert gate.evidence.key == "sim_sanity.ok" and gate.comparator == "==" and gate.threshold is True
