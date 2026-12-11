"""Prevent historical/incomplete evidence from reading as verified execution."""

import json
import shutil
from pathlib import Path

import pytest

from world2.eval.report import to_markdown


def test_legacy_astar_result_is_labelled_as_reachability() -> None:
    report = {
        "scene": "test",
        "stages": {"jepa_plan_eval": {"planning": {"n_goals": 20, "success_rate": 1.0, "astar_success_rate": 1.0}}},
    }
    text = to_markdown(report)
    assert "reachability only; execution unverified" in text


def test_unverified_holdout_has_a_visible_warning() -> None:
    report = {
        "scene": "test",
        "stages": {
            "jepa_plan_eval": {
                "held_out": {
                    "trained_split": "rollout",
                    "rollout": {"improvement_at_h4": 0.4, "independence_verified": False},
                }
            }
        },
    }
    assert "holdout independence unverified" in to_markdown(report)


def test_executed_astar_is_identified_as_measured() -> None:
    report = {
        "scene": "test",
        "stages": {
            "jepa_plan_eval": {
                "planning": {
                    "n_goals": 20,
                    "success_rate": 1.0,
                    "astar_success_rate": 0.8,
                    "astar_baseline_kind": "executed",
                }
            }
        },
    }
    text = to_markdown(report)
    assert "16 / 20 (executed)" in text
    assert "reachability only" not in text


# --- provenance of a rebuilt results page (S1 final review A12) ----------------------------------------


def _gate(gate_id: str, source: str, key: str, value: float) -> dict[str, object]:
    evidence = {"source": source, "key": key, "kernel": "owner/k", "sha256": "a" * 64}
    default = {"value": value, "comparator": ">=", "threshold": 0.8, "passes": True, "evidence": evidence}
    return {"id": gate_id, "status": "pass", "binding": True, "default": default, "exception": None}


def _acceptance() -> dict[str, object]:
    gates = [_gate("M4.critic_auroc", "critic_holdout", "critic.auroc_mean", 0.8578),
             _gate("M1.psnr", "recon_metrics", "stages.recon.psnr", 31.87)]  # fmt: skip
    return {"schema": "world2.acceptance/1", "scene": "kitchen", "status": "pass", "gates": gates,
            "counts": {"pass": 2}, "not_in_scope": [], "generated": {}}  # fmt: skip


def _eval_report() -> dict[str, object]:
    critic = {"auroc_mean": 0.8833, "auroc_shuffle": 1.0, "auroc_reverse": 1.0, "auroc_wrong_actions": 0.65,
              "n_clips": 200}  # fmt: skip
    naming = {"n_named": 23, "n_objects": 67, "size_prior": True, "min_views": 2}
    sources = {"name_objects": {"kernel": "owner/name-objects", "version": 7, "status": "done"}}
    return {"scene": "kitchen", "generated": {}, "sources": sources,
            "stages": {"name_objects": naming, "jepa_plan_eval": {"critic": critic}}}  # fmt: skip


def test_page_names_the_eval_kernel_it_was_built_from() -> None:
    text = to_markdown(_eval_report(), eval_kernel="owner/world2-eval-kitchen-clean", eval_version=2)
    status = next(line for line in text.splitlines() if line.startswith("- **Status:**"))
    assert "`owner/world2-eval-kitchen-clean` v2" in status
    assert "eval kernel `" not in to_markdown(_eval_report())  # unnamed when not given


def test_naming_row_names_its_kernel_version_and_settings() -> None:
    row = next(line for line in to_markdown(_eval_report()).splitlines() if "named objects" in line)
    assert "v7" in row and "size prior" in row and "min views 2" in row
    assert "23 of 67" in row


def test_critic_row_is_this_evaluations_own_figure() -> None:
    row = next(line for line in to_markdown(_eval_report()).splitlines() if "critic AUROC" in line)
    assert "this evaluation's 200 clips" in row and "0.883" in row
    assert "gate ≥ 0.8;" not in row  # the gate may read another file; the evidence section says which


def test_gates_read_from_other_files_are_listed_with_their_file() -> None:
    files = {"critic_holdout": "out/validation/remaining-gpu-audit.json", "recon_metrics": "docs/results/kitchen.json"}
    text = to_markdown(_eval_report(), acceptance=_acceptance(), evidence_files=files, page_file=files["recon_metrics"])
    section = text.split("## Gate evidence outside this page", 1)[1].split("\n## ", 1)[0]
    assert "`M4.critic_auroc`" in section and "out/validation/remaining-gpu-audit.json" in section
    assert "0.8578" in section and "critic.auroc_mean" in section
    assert "M1.psnr" not in section  # read from this page
    assert "## Gate evidence outside this page" not in to_markdown(_eval_report(), acceptance=_acceptance())


def test_report_cli_names_the_kernel_and_reads_the_evidence_map(tmp_path) -> None:  # type: ignore[no-untyped-def]
    import json

    from typer.testing import CliRunner

    from world2.cli import app

    eval_json = tmp_path / "kitchen.json"
    eval_json.write_text(json.dumps(_eval_report()))
    acc = tmp_path / "kitchen.acceptance.json"
    acc.write_text(json.dumps(_acceptance()))
    emap = tmp_path / "kitchen.yaml"
    emap.write_text(
        "scene: kitchen\nkind: real\nstages: [recon]\nsynthetic: simroom\nsources:\n"
        f"  recon_metrics: {{path: {eval_json.name}, base: repo}}\n"
        "  critic_holdout: {path: validation/remaining-gpu-audit.json, base: evidence}\n"
    )
    out = tmp_path / "page" / "kitchen.md"  # not beside --json: the page's .json may not overwrite its input
    args = ["report", "--json", str(eval_json), "--scene", "kitchen", "--out", str(out), "--acceptance", str(acc),
            "--eval-kernel", "owner/world2-eval-kitchen-clean", "--eval-version", "2",
            "--evidence-map", str(emap)]  # fmt: skip
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    text = out.read_text()
    assert "`owner/world2-eval-kitchen-clean` v2" in text
    assert "out/validation/remaining-gpu-audit.json" in text


def _committed_page(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path, Path]:
    """A repository at `tmp_path/repo` (the map's `repo` base) whose committed page `docs/results/kitchen.json` is
    the evidence of `M1.psnr`; `M4.critic_auroc` reads another file. The working directory is elsewhere."""
    from world2.common import paths

    repo = tmp_path / "repo"
    (repo / "docs" / "results").mkdir(parents=True)
    page_json = repo / "docs" / "results" / "kitchen.json"
    page_json.write_text(json.dumps(_eval_report()))
    acc = tmp_path / "kitchen.acceptance.json"
    acc.write_text(json.dumps(_acceptance()))
    emap = tmp_path / "kitchen.yaml"
    emap.write_text(
        "scene: kitchen\nkind: real\nstages: [recon]\nsynthetic: simroom\nsources:\n"
        "  recon_metrics: {path: docs/results/kitchen.json, base: repo}\n"
        "  critic_holdout: {path: validation/remaining-gpu-audit.json, base: evidence}\n"
    )
    monkeypatch.setattr(paths, "repo_root", lambda: repo)
    monkeypatch.chdir(tmp_path)  # repo paths resolve under the repository, not under the working directory
    return page_json, acc, emap


def _outside_section(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, json_input: str, out: str) -> str:
    """The page's "outside evidence" section after `world2 report --json <json_input> --out <out>` on the committed
    page of `_committed_page` (`json_input`: `copy`, `committed` or `pulled`; `out`: `committed` or `scratch`)."""
    from typer.testing import CliRunner

    from world2.cli import app

    page_json, acc, emap = _committed_page(tmp_path, monkeypatch)
    src = {"committed": page_json, "copy": tmp_path / "copy" / "kitchen.json", "pulled": tmp_path / "pulled.json"}
    if json_input == "copy":
        src["copy"].parent.mkdir()
        shutil.copyfile(page_json, src["copy"])
    elif json_input == "pulled":
        src["pulled"].write_text(json.dumps(_eval_report()))
    page = page_json.with_suffix(".md") if out == "committed" else tmp_path / "scratch" / "kitchen.md"
    args = ["report", "--json", str(src[json_input]), "--scene", "kitchen", "--out", str(page),
            "--acceptance", str(acc), "--evidence-map", str(emap)]  # fmt: skip
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    return page.read_text().split("## Gate evidence outside this page", 1)[1].split("\n## ", 1)[0]


def test_report_cli_copy_route_keeps_the_page_own_gates_off_the_outside_list(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # the runbook's route since the in-place form is refused (`docs/runbooks/kaggle-run.md` §4): copy the committed
    # .json elsewhere, pass the copy as --json and write the page where it lives; the .json written beside the page
    # is the evidence file, so a gate that reads it is read from this page
    section = _outside_section(tmp_path, monkeypatch, json_input="copy", out="committed")
    assert "`M4.critic_auroc`" in section and "validation/remaining-gpu-audit.json" in section  # another file
    assert "M1.psnr" not in section


def test_report_cli_page_rendered_elsewhere_from_the_committed_json_keeps_its_gates_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # the other route (render from the committed .json into a scratch directory, then copy the page in): the page
    # shows that file's figures, so a gate that reads it is still read from this page
    section = _outside_section(tmp_path, monkeypatch, json_input="committed", out="scratch")
    assert "`M4.critic_auroc`" in section
    assert "M1.psnr" not in section


def test_report_cli_lists_a_gate_whose_file_is_neither_the_page_input_nor_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # a page built from a pulled report.json into a scratch directory is not the committed page: every gate is outside
    section = _outside_section(tmp_path, monkeypatch, json_input="pulled", out="scratch")
    assert "`M1.psnr`" in section and "`docs/results/kitchen.json`" in section
    assert "`M4.critic_auroc`" in section


# --- the Edits section and `world2 report --add-artifacts` (S3-R11, Task 9) ----------------------------------------
# Fixture numbers, shaped like the keys of a real edit stage index and per-edit `metrics.json`; not run evidence.

_SHA = {"proxy": "1" * 64, "jepa_train": "2" * 64}


def _critic(distinct: bool = True) -> dict[str, object]:
    critic: dict[str, object] = {
        "n_pairs_valid": 22,
        "valid_per_class": {"embedded": 8, "floating": 7, "ghost": 7},
        "auroc": {"overall": {"auroc": 0.5625, "lo": 0.4375, "hi": 0.6875, "n_pos": 22, "n_neg": 22}},
        "threshold": None,
    }
    if distinct:
        critic["n_pairs_distinct"] = 21
        critic["distinct_per_class"] = {"embedded": 8, "floating": 7, "ghost": 6}
        critic["auroc_distinct"] = {"overall": {"auroc": 0.5714, "lo": 0.4286, "hi": 0.7143, "n_pos": 21, "n_neg": 21}}
    return critic


def _move_metrics(locality: float = 37.5, passes: bool = False, distinct: bool = True) -> dict[str, object]:
    gates = {
        "source_unchanged": True,
        "locality_psnr_min_db": locality,
        "settle_penetration_m": 0.00012,
        "determinism": True,
        "not_measured": [],
    }
    return {
        "schema": "world2.edit-metrics/1",
        "ops": [
            {"index": 0, "kind": "move", "id": 26, "new_id": None},
            {"index": 1, "kind": "remove", "id": 18, "new_id": None},
        ],
        "locality_psnr_db": {"min": locality, "median": 60.0, "pass": passes, "threshold_db": 40.0},
        "hole_fraction": 0.00012,
        "residue_ratio": {"max": 0.25, "measurable": True, "warn": True, "threshold": 0.1},
        "placement": {"possible": True},
        "settle": {"gate_applies": True, "max_penetration_m": 0.00012, "pass": True},
        "determinism": {"pass": True},
        "source_unchanged": True,
        "critic": _critic(distinct),
        "gates": gates,
        "complete": True,
    }


def _set_metrics() -> dict[str, object]:
    """A set-only edit (Task 8): no site, no clips, no locality, no residue, three gates not measured."""
    not_measured = ["determinism", "locality_psnr_min_db", "settle_penetration_m"]
    gates = {
        "source_unchanged": True,
        "locality_psnr_min_db": None,
        "settle_penetration_m": None,
        "determinism": None,
        "not_measured": not_measured,
    }
    return {
        "schema": "world2.edit-metrics/1",
        "ops": [{"index": 0, "kind": "set", "id": 26, "new_id": None, "fields": ["name"]}],
        "site": None,
        "clips": None,
        "locality_psnr_db": None,
        "hole_fraction": None,
        "residue_ratio": {"max": None, "measurable": False},
        "placement": {"possible": True},
        "settle": None,
        "determinism": None,
        "source_unchanged": True,
        "critic": None,
        "gates": gates,
        "complete": True,
    }


def _edit_root(  # type: ignore[no-untyped-def]
    root, scene: str = "room", edits: dict[str, dict[str, object]] | None = None, status: str | None = "done"
):
    """`<root>/edit/<scene>/` with a stage index, its manifest and one `metrics.json` per edit."""
    import json

    edits = {"demo": _move_metrics(), "tweak": _set_metrics()} if edits is None else edits
    stage = root / "edit" / scene
    for name, metrics in edits.items():
        (stage / name).mkdir(parents=True, exist_ok=True)
        (stage / name / "metrics.json").write_text(json.dumps(metrics))
    index = {
        "schema": "world2.edit-index/1",
        "complete": True,
        "n_edits": len(edits),
        "edits": {n: {"path": f"{n}/metrics.json", "complete": True, "gates": m["gates"]} for n, m in edits.items()},
        "inputs": {k: {"manifest_sha256": v, "status": "done"} for k, v in _SHA.items()},
    }
    (stage / "metrics.json").write_text(json.dumps(index))
    manifest: dict[str, object] = {
        "stage": "edit",
        "scene": scene,
        "commit": "c0ffee" * 6,
        "finished": "2026-11-17T11:48:38+00:00",
    }
    if status is not None:
        manifest["status"] = status
    (stage / "manifest.json").write_text(json.dumps(manifest))
    return root


def _section(text: str) -> str:
    return text.split("## Edits\n", 1)[1].split("\n## ", 1)[0]


def _row(text: str, name: str) -> list[str]:
    line = next(line for line in _section(text).splitlines() if line.startswith(f"| {name} |"))
    return [c.strip() for c in line.strip("|").split("|")]


def test_collect_embeds_per_edit_metrics(tmp_path) -> None:  # type: ignore[no-untyped-def]
    from world2.eval.report import collect

    rep = collect(_edit_root(tmp_path / "artifacts"), "room")
    edits = rep["stages"]["edit"]["edits"]
    assert edits["demo"]["metrics"] == _move_metrics()
    assert edits["tweak"]["metrics"] == _set_metrics()
    assert rep["stages"]["edit"]["missing_edits"] == []
    (tmp_path / "artifacts" / "edit" / "room" / "tweak" / "metrics.json").unlink()
    rep = collect(tmp_path / "artifacts", "room")
    assert rep["stages"]["edit"]["edits"]["tweak"]["metrics"] is None
    assert rep["stages"]["edit"]["missing_edits"] == ["tweak"]


def test_edits_section_from_collect(tmp_path) -> None:  # type: ignore[no-untyped-def]
    from world2.eval.report import collect

    text = to_markdown(collect(_edit_root(tmp_path / "artifacts"), "room"))
    assert "## Edits\n" in text
    after = text.split("## Edits\n", 1)[1]
    assert after.index("\n## All metrics per stage") == after.index("\n## ")  # Edits is right before All metrics
    first = next(line for line in _section(text).splitlines() if line.startswith("| "))
    header = [c.strip() for c in first.strip("|").split("|")]
    assert header == [
        "name",
        "ops",
        "locality min dB (pass)",
        "hole",
        "residue max",
        "placement possible",
        "settle m",
        "determinism",
        "source unchanged",
        "not measured",
        "critic AUROC overall [lo, hi]",
    ]
    rows = [line for line in _section(text).splitlines() if line.startswith("| ") and "---" not in line]
    assert len(rows) == 3  # header + two edits
    demo = _row(text, "demo")
    assert demo == [
        "demo",
        "move 26, remove 18",
        "37.5 (fail)",
        "0.00012",
        "0.25",
        "yes",
        "0.00012",
        "yes",
        "yes",
        "none",
        "0.562 [0.438, 0.688]",
    ]
    tweak = _row(text, "tweak")
    assert tweak == [
        "tweak",
        "set 26",
        "n/m",
        "n/m",
        "n/m",
        "yes",
        "n/m",
        "n/m",
        "yes",
        "determinism, locality_psnr_min_db, settle_penetration_m",
        "n/m",
    ]


def test_failing_locality_reads_fail_and_passing_reads_pass(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """Addendum 5: the cell says what the metrics file says; the section adds no threshold of its own."""
    from world2.eval.report import collect

    edits = {"low": _move_metrics(37.5, False), "high": _move_metrics(45.25, True), "odd": _move_metrics(45.25, False)}
    text = to_markdown(collect(_edit_root(tmp_path / "a", edits=edits), "room"))
    assert _row(text, "low")[2] == "37.5 (fail)"
    assert _row(text, "high")[2] == "45.2 (pass)"
    assert _row(text, "odd")[2] == "45.2 (fail)"  # the file's verdict, not a threshold of the report's


def test_distinct_pairs_line_only_when_the_keys_are_there(tmp_path) -> None:  # type: ignore[no-untyped-def]
    from world2.eval.report import collect

    edits = {"demo": _move_metrics(), "old": _move_metrics(distinct=False), "tweak": _set_metrics()}
    section = _section(to_markdown(collect(_edit_root(tmp_path / "a", edits=edits), "room")))
    assert "demo: 22 valid pairs, 21 distinct; AUROC over distinct pairs 0.571 [0.429, 0.714]" in section
    assert "old:" not in section and "tweak:" not in section
    m = _move_metrics()
    m["critic"]["auroc_distinct"] = None  # type: ignore[index]
    section = _section(to_markdown(collect(_edit_root(tmp_path / "b", edits={"demo": m}), "room")))
    assert "demo: 22 valid pairs, 21 distinct; AUROC over distinct pairs n/m" in section


def test_upstream_line_from_merged_sources(tmp_path) -> None:  # type: ignore[no-untyped-def]
    from world2.eval.report import add_artifacts

    base = {"scene": "room", "generated": {"when": "2026-11-01T00:00:00+00:00"}, "stages": {}, "sources": {}}
    root = _edit_root(tmp_path / "a")
    merged = add_artifacts(base, root, "room", {"edit.jepa_train": "owner/jepa-train-clean"}, {"edit.jepa_train": 4})
    section = _section(to_markdown(merged))
    assert f"jepa_train: owner/jepa-train-clean, version 4, manifest {'2' * 12}" in section
    assert "proxy:" not in section
    merged = add_artifacts(base, root, "room", {"edit.proxy": "owner/proxy"}, {})
    assert f"proxy: owner/proxy, version not recorded, manifest {'1' * 12}" in _section(to_markdown(merged))
    plain = _section(to_markdown(add_artifacts(base, root, "room", {}, {})))
    assert "manifest" not in plain


def _fixed_eval_report() -> dict[str, object]:
    return {**_eval_report(), "generated": {"commit": "0123456789abcdef", "when": "2026-11-01T00:00:00+00:00"}}


def test_no_edit_stage_leaves_page_unchanged() -> None:
    """The pages without an `edit` stage are byte-equal to their output before Task 9 (hashes taken at 167abda):
    the fixture with every argument `world2 report` takes, and the committed room report (any `edit` stage the room
    page gains later is dropped first) as `world2 report --json` renders its body."""
    import hashlib
    import json
    from pathlib import Path

    files = {"critic_holdout": "out/validation/remaining-gpu-audit.json", "recon_metrics": "docs/results/kitchen.json"}
    page = to_markdown(
        _fixed_eval_report(),
        acceptance=_acceptance(),
        eval_kernel="owner/world2-eval-kitchen-clean",
        eval_version=2,
        evidence_files=files,
        page_file=files["recon_metrics"],
    )
    fixture_sha = "a7e4c84fbfa2f866d34013093111403cb5b132b0bdb17c10d73e030d179d2966"
    assert hashlib.sha256(page.encode()).hexdigest() == fixture_sha
    room = json.loads((Path(__file__).resolve().parents[1] / "docs" / "results" / "mipnerf360_room.json").read_text())
    room = {**room, **{k: {s: v for s, v in room[k].items() if s != "edit"} for k in ("stages", "sources")}}
    page = to_markdown(room, eval_kernel="shengruan/world2-eval-mipnerf360-room-clean", eval_version=3)
    # the settle caveat rows (one under proxy, one under rollouts) came after the hash; the rest is unchanged
    settle = [ln for ln in page.splitlines(keepends=True) if "| largest move during the settle |" in ln]
    assert len(settle) == 2 and all("0.384 m (object 11)" in ln for ln in settle)
    page = "".join(ln for ln in page.splitlines(keepends=True) if ln not in settle)
    room_sha = "fe53cc6f696a6bfdf344fec0c908fc47913e610a4a03f0e369d9d7f5db70b424"
    assert hashlib.sha256(page.encode()).hexdigest() == room_sha
    assert "## Edits" not in page


def test_all_metrics_prints_only_the_edit_index_scalars(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """Risk line: the per-edit detail lives in `## Edits`, not in `## All metrics per stage`."""
    from world2.eval.report import collect

    text = to_markdown(collect(_edit_root(tmp_path / "a"), "room"))
    block = text.split("### edit\n", 1)[1]
    assert "| n_edits | 2 |" in block and "| complete | True |" in block
    assert "edits." not in block and "metrics" not in block.replace("| metric | value |", "")


# --- `world2 report --add-artifacts` --------------------------------------------------------------------------------


def _canon(v: object) -> str:
    import json

    return json.dumps(v, sort_keys=True, separators=(",", ":"))


def _base_report(path) -> dict[str, object]:  # type: ignore[no-untyped-def]
    """A base report with the nine pre-edit stages, its sources at `/kaggle/input/…` paths as the eval kernel writes."""
    import json

    from world2.eval.report import STAGES

    stages = [s for s in STAGES if s not in ("edit", "reloc_real")][:9]
    rep = {
        "scene": "room",
        "generated": {"commit": "d52fcfd3c79a" + "0" * 28, "when": "2026-11-16T10:00:00+00:00"},
        "stages": {s: {"value": i, "nested": {"a": [1, 2]}} for i, s in enumerate(stages)},
        "sources": {
            s: {
                "path": f"/kaggle/input/notebooks/owner/{s}/artifacts/{s}/room/metrics.json",
                "kernel": f"owner/{s}",
                "version": 1,
                "commit": "abc",
                "status": "done",
                "finished": "2026-11-10T00:00:00+00:00",
            }
            for s in stages
        },
    }
    path.write_text(json.dumps(rep))
    return rep


def _cli(*args: str):  # type: ignore[no-untyped-def]
    from typer.testing import CliRunner

    from world2.cli import app

    return CliRunner().invoke(app, ["report", *args])


def test_add_artifacts_adds_edit_and_keeps_existing(tmp_path) -> None:  # type: ignore[no-untyped-def]
    import json

    base = _base_report(tmp_path / "room.json")
    root = _edit_root(tmp_path / "artifacts")
    out = tmp_path / "page" / "room.md"
    res = _cli(
        "--json", str(tmp_path / "room.json"), "--add-artifacts", str(root), "--scene", "room", "--out", str(out)
    )
    assert res.exit_code == 0, res.output
    written = json.loads(out.with_suffix(".json").read_text())
    assert set(written["stages"]) == {*base["stages"], "edit"}  # type: ignore[arg-type]
    for s in base["stages"]:  # type: ignore[attr-defined]
        assert _canon(written["stages"][s]) == _canon(base["stages"][s])  # type: ignore[index]
        assert _canon(written["sources"][s]) == _canon(base["sources"][s])  # type: ignore[index]
    assert written["generated"] == base["generated"]
    assert written["stages"]["edit"]["edits"]["demo"]["metrics"] == _move_metrics()
    src = written["sources"]["edit"]
    assert src == {
        "path": "edit/room/metrics.json",
        "kernel": None,
        "commit": "c0ffee" * 6,
        "status": "done",
        "finished": "2026-11-17T11:48:38+00:00",
        "added_by": "report --add-artifacts",
    }
    assert "## Edits" in out.read_text()


def test_add_artifacts_status_is_read_not_defaulted(tmp_path) -> None:  # type: ignore[no-untyped-def]
    from world2.eval.report import add_artifacts

    base = {"scene": "room", "generated": {}, "stages": {}, "sources": {}}
    merged = add_artifacts(base, _edit_root(tmp_path / "a", status=None), "room", {}, {})
    assert merged["sources"]["edit"]["status"] is None


def test_add_artifacts_duplicate_stage_exits_2(tmp_path) -> None:  # type: ignore[no-untyped-def]
    import json

    _base_report(tmp_path / "room.json")
    root = _edit_root(tmp_path / "artifacts")
    (root / "proxy" / "room").mkdir(parents=True)
    (root / "proxy" / "room" / "metrics.json").write_text(json.dumps({"n_objects": 3}))
    out = tmp_path / "page" / "room.md"
    res = _cli(
        "--json", str(tmp_path / "room.json"), "--add-artifacts", str(root), "--scene", "room", "--out", str(out)
    )
    assert res.exit_code == 2, res.output
    assert "proxy" in res.output
    assert not out.exists() and not out.with_suffix(".json").exists()


def test_add_artifacts_requires_json(tmp_path) -> None:  # type: ignore[no-untyped-def]
    root = _edit_root(tmp_path / "artifacts")
    out = tmp_path / "page" / "room.md"
    res = _cli("--artifacts", str(root), "--add-artifacts", str(root), "--scene", "room", "--out", str(out))
    assert res.exit_code == 2, res.output
    assert not out.exists() and not out.with_suffix(".json").exists()


def test_add_artifacts_keeps_acceptance_markers(tmp_path) -> None:  # type: ignore[no-untyped-def]
    import json

    from world2.eval.docs_sync import ACCEPTANCE, _markers, extract_block

    _base_report(tmp_path / "room.json")
    acc = tmp_path / "room.acceptance.json"
    acc.write_text(json.dumps(_acceptance()))
    root = _edit_root(tmp_path / "artifacts")
    out = tmp_path / "page" / "room.md"
    res = _cli(
        "--json",
        str(tmp_path / "room.json"),
        "--add-artifacts",
        str(root),
        "--scene",
        "room",
        "--out",
        str(out),
        "--acceptance",
        str(acc),
    )
    assert res.exit_code == 0, res.output
    text = out.read_text()
    start, end = _markers(ACCEPTANCE)
    assert text.count(start) == 1 and text.count(end) == 1
    assert "M4.critic_auroc" in extract_block(text, ACCEPTANCE, str(out))


def _strings(v: object) -> list[str]:
    if isinstance(v, str):
        return [v]
    if isinstance(v, dict):
        return [s for k, x in v.items() for s in (str(k), *_strings(x))]
    if isinstance(v, list):
        return [s for x in v for s in _strings(x)]
    return []


def test_add_artifacts_writes_no_absolute_path(tmp_path) -> None:  # type: ignore[no-untyped-def]
    import json
    from pathlib import PurePosixPath, PureWindowsPath

    _base_report(tmp_path / "room.json")
    root = _edit_root(tmp_path / "artifacts")
    out = tmp_path / "page" / "room.md"
    res = _cli(
        "--json",
        str(tmp_path / "room.json"),
        "--add-artifacts",
        str(root),
        "--scene",
        "room",
        "--out",
        str(out),
        "--add-kernel",
        "edit=owner/world2-edit-room",
        "--add-version",
        "edit=1",
        "--add-kernel",
        "edit.jepa_train=owner/jepa-train",
        "--add-version",
        "edit.jepa_train=3",
    )
    assert res.exit_code == 0, res.output
    written = json.loads(out.with_suffix(".json").read_text())
    assert written["sources"]["edit"]["path"] == "edit/room/metrics.json"
    added = _strings(written["stages"]["edit"]) + _strings(written["sources"]["edit"])
    assert added
    for s in added:
        assert not PurePosixPath(s).is_absolute() and not PureWindowsPath(s).is_absolute(), s
        assert str(tmp_path) not in s and str(tmp_path.resolve()) not in s, s


def test_add_kernel_and_version_land_in_sources(tmp_path) -> None:  # type: ignore[no-untyped-def]
    import json

    _base_report(tmp_path / "room.json")
    root = _edit_root(tmp_path / "artifacts")
    out = tmp_path / "page" / "room.md"
    common = ["--json", str(tmp_path / "room.json"), "--add-artifacts", str(root), "--scene", "room", "--out", str(out)]
    res = _cli(
        *common,
        "--add-kernel",
        "edit=owner/world2-edit-room",
        "--add-version",
        "edit=1",
        "--add-kernel",
        "edit.jepa_train=owner/jepa-train",
        "--add-version",
        "edit.jepa_train=3",
    )
    assert res.exit_code == 0, res.output
    src = json.loads(out.with_suffix(".json").read_text())["sources"]["edit"]
    assert src["kernel"] == "owner/world2-edit-room" and src["version"] == 1
    assert src["upstream"] == {"jepa_train": {"kernel": "owner/jepa-train", "version": 3}}
    assert "`owner/world2-edit-room`" in out.read_text()
    out.unlink()
    out.with_suffix(".json").unlink()
    for bad in (
        ["--add-kernel", "proxy=owner/p"],
        ["--add-version", "recon.jepa_train=2"],
        ["--add-version", "edit=one"],
        ["--add-kernel", "edit"],
        ["--add-kernel", "edit.=owner/x"],
    ):
        res = _cli(*common, *bad)
        assert res.exit_code == 2, (bad, res.output)
        assert not out.exists() and not out.with_suffix(".json").exists()


# --- fix round 1: an added stage is marked (F1), an empty merge is refused (F2) -----------------------------------

ADDED_STATUS = (
    "(9 stages found: recon, proxy, name_objects, rollouts, jepa_features, jepa_train, jepa_plan_eval, refiner_probe, "
    "refiner_train; 1 stage added with `world2 report --add-artifacts` from its own kernel's pulled output: edit)"
)
ADDED_SOURCES = (
    "Which kernel output each stage of this page reflects (the chain the eval kernel mounted). A stage marked "
    '"added" was not mounted by the eval kernel: it was merged with `world2 report --add-artifacts` from that '
    "stage's own pulled output."
)


def _merge_cli(tmp_path):  # type: ignore[no-untyped-def]
    base = _base_report(tmp_path / "room.json")
    root = _edit_root(tmp_path / "artifacts")
    out = tmp_path / "page" / "room.md"
    common = ["--json", str(tmp_path / "room.json"), "--add-artifacts", str(root), "--scene", "room", "--out", str(out)]
    res = _cli(*common, "--add-kernel", "edit=owner/world2-edit-room", "--add-version", "edit=1")
    assert res.exit_code == 0, res.output
    return base, out


def test_added_by_marks_only_the_added_source(tmp_path) -> None:  # type: ignore[no-untyped-def]
    import json

    base, out = _merge_cli(tmp_path)
    written = json.loads(out.with_suffix(".json").read_text())
    assert written["sources"]["edit"]["added_by"] == "report --add-artifacts"
    marked = [s for s, src in written["sources"].items() if "added_by" in src]
    assert marked == ["edit"]
    for s in base["stages"]:  # type: ignore[attr-defined]
        assert _canon(written["sources"][s]) == _canon(base["sources"][s])  # type: ignore[index]


def test_added_stage_is_named_as_added_on_the_page(tmp_path) -> None:  # type: ignore[no-untyped-def]
    _, out = _merge_cli(tmp_path)
    text = out.read_text()
    assert ADDED_STATUS in text
    assert "10 stages found" not in text
    assert ADDED_SOURCES + "\n" in text
    assert "| edit (added) | `owner/world2-edit-room` | 1 |" in text
    assert "| recon | `owner/recon` |" in text


def test_rerendering_a_merged_json_gives_the_same_page(tmp_path) -> None:  # type: ignore[no-untyped-def]
    _, out = _merge_cli(tmp_path)
    page = out.read_text()
    again = tmp_path / "again" / "room.md"
    res = _cli("--json", str(out.with_suffix(".json")), "--scene", "room", "--out", str(again))
    assert res.exit_code == 0, res.output
    assert again.read_text() == page


def test_locally_collected_edit_stage_is_not_marked(tmp_path) -> None:  # type: ignore[no-untyped-def]
    from world2.eval.report import collect

    rep = collect(_edit_root(tmp_path / "artifacts"), "room")
    assert "added_by" not in rep["sources"]["edit"]
    text = to_markdown(rep)
    assert "(1 stages found: edit)" in text and "added with" not in text and "(added)" not in text
    assert "(the chain the eval kernel mounted).\n" in text


def test_empty_merge_exits_2_and_writes_nothing(tmp_path) -> None:  # type: ignore[no-untyped-def]
    from world2.eval.report import ReportMergeError, add_artifacts

    _base_report(tmp_path / "room.json")
    empty = tmp_path / "artifacts"
    empty.mkdir()
    out = tmp_path / "room.md"
    out.write_text("old page\n")
    before = (tmp_path / "room.json").read_bytes()
    res = _cli(
        "--json", str(tmp_path / "room.json"), "--add-artifacts", str(empty), "--scene", "room", "--out", str(out)
    )
    assert res.exit_code == 2, res.output
    assert out.read_bytes() == b"old page\n" and (tmp_path / "room.json").read_bytes() == before
    try:
        add_artifacts({"stages": {}, "sources": {}}, empty, "room", {}, {})
    except ReportMergeError as e:
        assert str(empty) in str(e) and "no stage found under" in str(e)
    else:
        raise AssertionError("an empty merge must raise")
