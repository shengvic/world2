"""Prevent historical/incomplete evidence from reading as verified execution."""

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
    out = tmp_path / "kitchen.md"
    args = ["report", "--json", str(eval_json), "--scene", "kitchen", "--out", str(out), "--acceptance", str(acc),
            "--eval-kernel", "owner/world2-eval-kitchen-clean", "--eval-version", "2",
            "--evidence-map", str(emap)]  # fmt: skip
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    text = out.read_text()
    assert "`owner/world2-eval-kitchen-clean` v2" in text
    assert "out/validation/remaining-gpu-audit.json" in text
