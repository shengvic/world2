# World2 capture sprints and Kaggle validation — implementation plan

> **For agentic workers** — Use `superpowers:subagent-driven-development` or `superpowers:executing-plans` when implementation is requested. Track each step with its checkbox.

**Status** — S6 has 9/14 checked on synthetic data. Field work remains gated. **Last updated** — 2026-12-21. **Related** — [Roadmap](../../04-roadmap-and-risks.md#what-happens-next) · [ADR-052](../../../memory/DECISIONS.md#adr-052--360-first-for-installation-phones-for-scale-2026-12-16)

**Goal** — Under [ADR-054](../../../memory/DECISIONS.md#adr-054--adr-053-accepted-installation-and-pilot-exits-accepted-2026-12-16), install one measured zone internally for the project owner. Then test phone-only setup and maintenance at [small sites](../../05-prd.md#proposed-zone-definitions).

**Architecture** — Keep the MacBook available for coordination and review. Send parallel CPU work to private Kaggle CPU workers and use free T4 workers for the stages that execute GPU code. Keep separate decisions for engineering completion, a successful field trial and release approval.

**Tech stack** — Python 3.11+, `uv`, pytest, private Kaggle scripts, World2 stage manifests and the existing CI matrix.

**Spec** — [PRD §§7–8 and 11](../../05-prd.md#8-definition-of-done) · [S6](../../specs/S6-360-footage.md) · [S6b](../../specs/S6b-phone-at-scale.md) · [Kaggle runbook](../../runbooks/kaggle-run.md#review-a-completed-run-on-a-busy-mac)

## Readiness and definition of done

Sprint numbers below describe delivery order. S4, S6 and S6b are product spec IDs. These five sprints have different workloads. Estimate field time after rehearsal and pilot design.

| Sprint and plan | Status | Evidence required to finish |
|---|---|---|
| [1 · Ingest a panorama](2026-12-16-s6-installation.md#sprint-1) | Passed on [synthetic inputs](../../specs/S6-360-footage.md#63-cutting-views) | S6-A1–A3. Detect projection, compare each crop with a direct render, reproduce the same frame names and `views.json`. |
| [2 · Separate training and validation](2026-12-16-s6-installation.md#sprint-2) | Passed on [synthetic inputs with supplied poses](../../results/s6-sprint2.md) on T4. | S6-A5, A6 and the grouping and mask cases of A13. Zero shared panorama IDs. Changing a masked pixel leaves losses and scores unchanged. |
| [3 · Register and measure](2026-12-16-s6-installation.md#sprint-3) | [Synthetic CPU rehearsal passed](../../results/s6-sprint3.md). A4, A7, A8 and A13 checked. A9 open. | Inspect capture alone on a registered export after Q11. Synthetic controls cover part of A11. Review the provisional compute estimate before any full run. |
| [4 · Deliver one measured zone](2026-12-16-s6-installation.md#sprint-4) | A10–A12 and A14 open. Field execution needs A9 and permission. | S6-A10–A12 and A14. Verify M1–M4, scale, opening claims, compute, coverage gaps, effort, cost, replay and private approval against one revision. Recheck all fourteen criteria. |
| [5 · Test the phone workflow](2026-12-16-s6b-phone-pilot.md) | Fixture work can start after the site record stabilizes. Field work remains gated. | S6b-A1–A8, FR-F4/F5 and FR-E6. Verify the full paired comparison, a separate phone-only site, reviewed changes and rollback. Complete the matched pilot and record the decision. |

[S6 §7](../../specs/S6-360-footage.md#7-acceptance-criteria) has **9 of 14 checked**
(A1–A8 and A13). A9–A12 and A14 remain open. The [Sprint 1 implementation](2026-12-16-s6-installation.md#sprint-1)
routes projection first and records deterministic crops, masks and original source identities.
[Sprint 2](../../results/s6-sprint2.md) verified panorama hold-out and valid-pixel
processing through the CUDA trainer, SAM 2 and scoring. Flat scenes retain their
image-index split. [Sprint 3](../../results/s6-sprint3.md) recovered the eight
synthetic camera positions, rejected a turn in place and checked scale against a
held-out length. Field acceptance, the guided phone pilot and qualification of the
general validation worker below remain open.

**Sprint 4 update, 21 December.** The [synthetic report and replay checks](../../results/s6-sprint4.md)
preserve the requested area and all exclusions. Field work starts with owner
approval under Q11 and a registered capture-only rehearsal. A9–A12 and A14
remain open.

## Global constraints

- Keep [the original room check](../../runbooks/living-room-verification.md#10-acceptance-and-next-decisions) separate. Independently check original v3 object 20 (date: owner to set). Object 64 is a simulation edit. Hold the second room and viewer variants pending a distinguishing result and owner ruling. The living-room walk needs authorization, camera height and an independent length.
- Scope for this planning pass is documentation. Keep the completed phone campaign closed. Existing permissions for compute, transfers, recordings, contributor access, publication and spending remain unchanged.
- Preserve OpenCV camera axes, `wxyz`, z-up, stable object IDs, `cameras.json` and `scene_program.json` v1. Keep raw data, location identifiers, credentials, splats, weights, rollouts and private decisions out of Git. Leave the shared capture drive read-only.
- Tests must support CPU execution without a GPU or model downloads. Keep `make check-fast` under two minutes under NFR-2. Prepare dependencies before the timed run. Preserve the local reference checks below.
- All thresholds marked `[estimate]` are proposed. Freeze the measurement protocol before judging held-out results. A changed threshold, protocol or artifact contract needs an ADR and fresh applicable evidence. No new binding gate is created here.

## Where each job runs

| Place | Work | Evidence to inspect |
|---|---|---|
| MacBook | Design, edits, focused failing tests, job coordination, local privacy screening and small downloads. Reserve full local work for required checks. | Diffs, short logs, identities, metrics and selected clips. Keep the regular Chrome S5 reference measurement here. |
| Private Kaggle CPU | Synthetic images, projection and grouping tests, CPU regression batches, geometry, current CPU SIFT, naming, reporting and pilot arithmetic. | Source digest, test selection and counts, resource use, output hashes, failure reasons. |
| Private Kaggle T4 | GPU smoke when dependencies change, gsplat reconstruction, SAM 2 proxy, rendering, V-JEPA features, training, planning and approved GPU comparisons. | Actual accelerator, device count, versions, stage manifests, resumed work, runtime, metrics and memory. |
| CI | Python 3.11 and 3.13 CPU checks and end-to-end runs, plus viewer checks. | Passing jobs for the exact commit. Keep `make docs-check` explicit. |

**Current capability.** The [uploader](../../../src/world2/kaggle/cli.py) archives `HEAD`. The [kernel template](../../../kaggle/templates/run.py.j2) launches one pipeline stage and does not run arbitrary development tests. A HEAD archive omits uncommitted changes. The [Sprint 3 worker](../../results/s6-sprint3.md) used a pinned synthetic package for a fixed suite. The [general worker](#task-c1--validate-a-candidate-on-a-private-cpu-worker) remains proposed.

**Offline check on December 16.** Rendered default and proposed metadata in temporary folders using `render_kernel` with numeric placeholder dataset versions. Parsed all eighteen scripts. The proposed chain requested three CPU stages and six T4 stages. This verifies configuration only. Account quota, worker availability, speed and real-scene quality remain unmeasured.

| Order | Worker | Stages and mounts |
|---|---|---|
| 1 | CPU | `capture` with `upstream=[]` for an explicitly permitted input mounted by version. The stock `fetch_data` dependency belongs to another workflow. Use the [verified mount procedure](../../runbooks/kaggle-run.md#s6-capture-rehearsal). |
| 2 | T4 | `recon` then `proxy`, each reading the approved capture. |
| 3 | CPU | `name_objects` from capture and proxy. Check the program identity against the replay. |
| 4 | T4 | `rollouts` → `jepa_features` → `jepa_train` → `jepa_plan_eval`. Reuse the additional mounts in the stage YAML files. |
| 5 | CPU | `eval` with the preceding eight stages explicitly selected. Omit the default refiner sources. Inspect the private report and verify every required upstream identity. |

Use [Kaggle’s kernel CLI](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels.md) for the `NvidiaTeslaT4` selection and filtered downloads. The selection can allocate two T4s. Check actual devices and available quota before reserving a run. Treat these as separate quantities.

- **Scene target** — ≤ 6 GPU-hours `[estimate]` per dense or 360° chain without a refiner. S6 is provisional until rehearsal. Its layout permits up to 1,440 views `[estimate]` versus 610 input frames and 3.0707 h on [f1214](../../runbooks/living-room-verification.md#9-work-completed-and-time-used). An increase requires an ADR. Follow [S4 §6.5](../../specs/S4-phone-capture.md) and sum unrounded accelerator-stage manifest seconds divided by 3,600. A missing manifest, missing duration or mismatched declared chain leaves the result pending.
- **Resource usage** — Separately record wall time, device count, allocated GPU-hours across all attempts, startup, interruptions, failed jobs and observed quota change. Check the account quota and the approved allocation separately. Keep rehearsal, smoke, repeat checks and failed attempts visible.
- **Run discipline** — One coordinator submits jobs. Pin numeric source, wheel, model and permitted input versions. Check completed upstream versions and digests because kernel references can resolve to a newer output. On mismatch, stop dependent work. Resume from a verified compatible checkpoint. Keep heavy queues remote if the T4 is unavailable.

## Team and completion rules

The proposed GPT-6.3 Astra lead integrates shared files and controls compute. A capture engineer owns views and registration. An evaluation engineer owns splits, masks and diagnostics. An independent reviewer reproduces a planted failure and a clean run. These roles are proposed. No workers have been dispatched. The lead owns `stages.py` integration, the plan for evidence and any permitted submissions. Agree on source identity and file ownership before parallel work starts. Rotate reviewers without adding nested work on the same files.

| Work package | Proposed owner | Review boundary |
|---|---|---|
| C1 and source packaging | Lead | Reviewer reproduces a stale or missing input and checks the failure. |
| S6 Tasks 1–2, 5–7 | Capture engineer | Evaluation engineer independently checks camera geometry and the flat control. Lead handles any permitted transfer. |
| S6 Tasks 3–4 and 8 | Evaluation engineer | Capture engineer checks parent identity, masks and units. Reviewer reconciles all manifests. |
| S6 Task 9 and S6b Task 3 | Lead | Reviewer tests a mismatched replay, denied publication and rollback. |
| S6b Tasks 1–2 | Capture engineer | Reviewer checks a revoked task, bad alignment and a hidden target. |
| S6b Tasks 4–5 | Evaluation engineer and pilot owner | Independent observer records the real reference. Reviewer recomputes the decision from all assigned checks. |

The first review can start when the routing matrix, the exact `views.json` example, and the negative test for overlapping source IDs are agreed. The capture and evaluation engineers can then work independently. Keep review of the resulting integration separate from its authors.

| Decision | Required evidence |
|---|---|
| Change complete | A CPU test failed for the intended reason, then passed. Run `make check` before a recorded or merged commit and `make e2e-cpu` before a PR. Update the affected spec with the change, record applicable ADRs and append a session note. Review only the intended diff. |
| Step complete | All mandatory default checks pass. Download and verify remote evidence. Regenerate affected results, README and evaluation docs from the same run. Confirm clean commit and CI on 3.11 and 3.13. Exceptions require an accepted ADR. |
| Local acceptance | [M0.check_green](../../../src/world2/eval/check_record.py) requires a clean, current commit, a local `make check` and matching CI. Use `make check-record` when eligible. A remote receipt cannot assert `--local-green`. |
| v1.0 | Close the [evidence gaps](../../04-roadmap-and-risks.md#what-happens-next) and all P0 work under [PRD §8](../../05-prd.md#8-definition-of-done). Require independent S4 and S6 reports, honest splits, consistent pages, edit and viewer exports, and the new S3-A13 report (FR-E8). A v1.0 living-room result relying on C3 B must name the ADR-054 exception. |
| S3 work alongside Sprint 4 | The evaluation engineer owns [S3-R13](../../specs/S3-object-edit.md#55-metrics). The reviewer checks that executed A* uses identical start/goal pairs before and after the edit and reports goals reached, path changes and refusals. Retain a blocked request in the fixture. No numerical gate. |
| v1.1 | Complete v1.0, Sprint 5 including latent comparison (FR-E6), and resolve prior P1 work by completion or ADR. A complete safe trial and recorded decision can satisfy FR-K8 without expansion. Missing evidence or safety failure blocks exit. |

**Decision owners.** The project owner accepted the release allocation (Q10, ADR-054) and still confirms the eligible export, permitted location, camera height and independent reference (Q11), and any authorized compute scope. The site owner controls access and retention. The pilot owner fixes Q17 before staff assignments. The independent reviewer checks the evidence. No successful engineering test removes these holds.

## Review focus

1. An uncommitted change is absent from the tested source. A different digest invalidates the receipt.
2. A default job mounts unrelated scene data. Tests must only see approved code and synthetic fixtures.
3. A test selector matches nothing. Empty or incomplete runs cannot be green.
4. A retried kernel changes upstream results. Compare actual versions and hashes before the next stage.
5. CPU-only work accidentally requests an accelerator. Reject the metadata before dispatch.

## Task C1 — Validate a candidate on a private CPU worker

The fixed synthetic jobs completed two parts of this plan. The proposed general
interfaces and worker qualification below remain open. C1 is separate from the
fourteen S6 acceptance criteria.

- [x] Run the [isolated capture suite](../../runbooks/kaggle-run.md#s6-capture-rehearsal) on a private CPU worker with one versioned code input, no scene mount and no GPU.
- [x] Check the committed package and worker receipt for the [revised synthetic run](../../results/s6-sprint3.md). All 47 files matched, 34 tests passed without skips and 35 altered records were rejected locally.

**Still required for the general worker**

**Files** — Create `experiments/sprint_checks.py`, `experiments/sprint_checks_kernel.py` and `tests/test_sprint_checks.py`. Update `experiments/README.md` and [the runbook](../../runbooks/kaggle-run.md). Reuse the existing [kernel metadata builder](../../../src/world2/kaggle/cli.py) for testing the nine-stage configuration. Keep the completed campaign scripts unchanged.

**Interfaces** — In `experiments/sprint_checks.py` define `pack_candidate(base: str, paths: tuple[str, ...], out: Path) -> str`, `check_job(job: dict[str, object], expected: dict[str, object]) -> None` and `verify_check(receipt: dict[str, object], expected: dict[str, object]) -> None`. The kernel exposes `run_check(root: Path, suite: str, output: Path) -> int`. These names are proposed.

- [ ] Write tests for local source identity, isolated inputs, test completion, dependency drift and CPU metadata. Use a temporary fixture repository with one modified file and a new test. Assert the following cases with pytest fixtures.

```python
def test_candidate_changes_digest(candidate, edit_one_test):
    first = candidate()
    edit_one_test()
    assert candidate() != first


@pytest.mark.parametrize("problem", ["wrong_hash", "no_tests", "interrupted", "wrong_version"])
def test_receipt_rejected(receipt_with, expected, problem):
    with pytest.raises(ValueError):
        verify_check(receipt_with(problem), expected)


@pytest.mark.parametrize("problem", ["private_media", "extra_mount", "gpu", "upstream_drift"])
def test_wrong_job_rejected(job_with, expected, problem):
    with pytest.raises(ValueError):
        check_job(job_with(problem), expected)
```

- [ ] Run `uv run pytest -q tests/test_sprint_checks.py`. Confirm missing interfaces or the intended assertion failure. Avoid any upload while developing the checks.
- [ ] Build the candidate from a reviewed base plus exact, reviewed additions, replacements and deletions. Include test fixtures and needed docs, exclude unrelated changes, caches, secrets, real captures, weights and Git metadata. Refuse unexpected paths and symlinks. Produce a deterministic inventory of relative names, file modes and SHA-256 values. Label a candidate separately from a committed build.
- [ ] Generalize the fixed CPU-only kernel to accept exactly one approved candidate input, a numeric version and no scene or model mounts. Install CPU and dev dependencies before running the fixed suite. Use `make check-fast`, `make check`, `make e2e-cpu` or the named synthetic tests in these plans. Exclude `make check-record`. Never pass arbitrary shell text from a task sheet.
- [ ] Verify receipts across the supported suites with source and inventory digests, suite, worker, tool versions, start/end times, exit status, tests collected and outcomes, and sanitized log hashes. For end-to-end verification require the generated SimRoom acceptance result. For tests require positive collection and the expected cases. Keep failed or interrupted runs visible.
- [ ] Test the example stage metadata offline with `render_kernel(..., out_root=temporary_directory)`, dummy numeric pins and a stub that fails on any network call. Assert private status, the table’s exact CPU/T4 allocation and upstream sets, and no refiner. Run `uv run pytest -q tests/test_sprint_checks.py tests/test_stages_and_kaggle.py`. Require all selected tests to pass.
- [ ] When a private synthetic check is authorized, prove one deliberately failing candidate and one corrected candidate on the worker. Verify both receipts against their exact inputs. The general worker remains unproven until both runs are verified. A remote run is inconclusive for tests that need an actual Git checkout or the reference Mac.
- [ ] Apply the change checklist above. After review, the proposed commit is `Checks: verify private CPU test runs against a candidate snapshot`. Keep publication and job submission separate.

## Replanning triggers

Re-estimate Sprint 4 once the capture rehearsal yields an actual frame budget, model sizes, seam errors and runtime. Re-estimate Sprint 5 after specifying the cohort and reviewer capacity. Expand only at agreed quality, completion and timing with fewer visits per assignment and lower cost per verified outcome than matched 360° visits. Otherwise retain managed installation.
