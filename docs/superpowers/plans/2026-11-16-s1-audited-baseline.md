# S1 — Audited baseline: implementation plan

- **Status:** in progress (started 2026-11-16)
- **Last updated:** 2026-11-16
- **Related:** `docs/specs/S1-audited-baseline.md` (the binding spec), `docs/03-eval-plan.md` §2, `docs/05-prd.md` §8, `memory/DECISIONS.md` (ADR-016, ADR-019, ADR-023, ADR-024)

**Spec:** `docs/specs/S1-audited-baseline.md`. Where this plan and the spec disagree, the spec wins.
Each task below names the spec sections it implements; read those sections, not the whole plan.

## Global Constraints

These bind every task. They are copied from the spec and `CLAUDE.md`.

- Statuses are exactly `pass`, `fail`, `pending`, `exception`. Missing or unreadable evidence is
  `pending`, never `pass` (S1-R3). A report must never turn missing evidence into a pass.
- An exception needs an accepted ADR and a passing measurement under the protocol that ADR names.
  The default-protocol value stays in the report beside it (S1-R4). An exception whose own
  measurement fails or is missing is `fail` or `pending`, not `exception`.
- A gate is never reworded so that a failure reads as a pass. Thresholds in `docs/03` §2 do not
  change. A gate that passes only under a named protocol shows `exception`, never `pass`.
- Every verdict records the evidence path, its SHA-256, the key read and the value (S1-R5).
- A number is never typed into evidence by hand or copied from prose. A value that exists only in
  a runbook or a log is `pending` until it is re-derived from a downloaded output file.
- Earlier result files and failed experiments stay as they are (ADR-016). Nothing under `out/`
  is edited or deleted.
- Exit codes: `fail` → 1 if any binding gate fails; else `pending` → 2 if any binding gate is
  pending; else `pass` → 0. Logged (non-binding) gates never change the exit code.
- Gates are data in `configs/gates.yaml`, not code. Out-of-scope gates are listed under
  `not_in_scope` with a reason and get no status.
- Real data never goes in git (`data/`, `artifacts/`, `out/`). Committed JSON holds numbers and
  hashes only, with no local absolute path.
- `make check` (ruff, ruff format, mypy, pytest) passes before every commit. New behaviour has a
  CPU test that failed before the change (write the test first). CPU tests need no GPU and no
  download. Code style: 120 columns, type annotations on functions, `snake_case`.
- A doc that describes changed behaviour changes in the same commit. Every doc keeps its header
  block (Status / Last updated / Related).
- Commit messages follow the history: a descriptive subject with a component prefix
  (`Eval:`, `Docs:`). Do not push.

## Design rulings (made by the orchestrator; spec §10 leaves these to the builder)

- `src/world2/eval/gates.py` sits beside `acceptance.py`. `evaluate_synthetic` in `acceptance.py`
  stays as the producer of SimRoom evidence and is not rewritten.
- The report assembly and the command live in a second new module,
  `src/world2/eval/acceptance_report.py`; `gates.py` holds the register, the loader, comparators,
  status logic, exception resolution, the ADR check and hashing. Neither module imports a GPU stack.
- `docs/03` §2 gets a gate-ID column (`ID`) so that the register and the table can be compared
  mechanically in both directions (S1-A2). Adding the column changes no gate text and no threshold.

---

### Task 1: Gate register, loader and status logic

**Spec sections:** §4 (S1-R1, R3, R4, R5, R6), §5.1, §5.2 (exceptions, refusal rules), §5.3
(status and exit-code convention only). **Acceptance criteria covered:** S1-A2, and the logic
behind S1-A3, S1-A4, S1-A5 (their command-level tests come in Task 2).

**Files**

- Create `configs/gates.yaml`: every gate in `docs/03-eval-plan.md` §2 as one entry, in the schema
  of spec §5.1. Start from the proposed ID table in §5.1 and complete it from `docs/03` §2: one
  entry per separately checkable condition (a row that states two conditions, such as PSNR and
  SSIM, becomes two entries). `M4.blocked_auroc` is `binding: false` (logged).
- Create `configs/gate_exceptions.yaml` as an empty list with a header comment that names the
  schema of spec §5.2. Entries are added by later tasks.
- Create `src/world2/eval/gates.py`.
- Create `tests/test_gates.py`.
- Modify `docs/03-eval-plan.md` §2: add the `ID` column to the gates table.

**What `gates.py` provides** (names are binding, so later tasks can rely on them)

- `Gate` and `GateException`: frozen dataclasses for one register entry and one exception entry.
- `load_register(path) -> list[Gate]` and `load_exceptions(path) -> list[GateException]`. A
  malformed file (missing field, unknown comparator, unknown scope, duplicate ID, an exception
  that names an unknown gate) raises `GateRegisterError` with the entry named in the message.
- `accepted_adrs(decisions_path) -> set[str]`: the ADR IDs in `memory/DECISIONS.md` whose status
  is accepted. Read the file to learn how status is written there; ADR-023 and ADR-024 must be
  found accepted, ADR-021 and ADR-022 must not.
- `check_exceptions(exceptions, accepted)`: raises `GateRegisterError` when an exception cites an
  ADR that is missing or not accepted (S1-A4 logic).
- `Measurement`: a value with its evidence record (`path`, `sha256`, `key`), or the reason it is
  missing. `sha256_file(path)`.
- `evaluate_gate(gate, default, exception=None, exception_measurement=None, split=None) -> dict`:
  returns one entry of the report's `gates` list in the shape of spec §5.3. Rules:
  - no default measurement → `pending`;
  - default passes → `pass`;
  - default fails, no exception → `fail`;
  - default fails, exception with a passing measurement → `exception`, with both values shown;
  - default fails, exception measurement missing → `pending`; exception measurement fails → `fail`;
  - a learned-model gate records `split`; a window split is recorded as `legacy` (S1-R6). Decide
    from the spec and the existing split code (`src/world2/jepa/splits.py`) how a gate is marked
    as a learned-model gate in the register, and say what you chose in your report.
- `overall_status(gate_results) -> tuple[str, int]`: the status and exit code of the convention
  in Global Constraints; only binding gates count.
- `verify_hashes(report, evidence_root) -> list[dict]`: re-hash every evidence file a report
  names and return the gates whose file changed or disappeared (S1-A5 logic).

**Tests** (literal fixtures only: small YAML and JSON written into `tmp_path`; no scene data)

- every status rule above, including the exception cases and the exit codes;
- a logged gate that fails does not change the overall status;
- each malformed-register case raises `GateRegisterError`;
- an exception citing a missing ADR, and one citing an ADR that is only proposed, both raise;
- `verify_hashes` reports a changed file and a deleted file;
- S1-A2: a test that parses the `ID` column of the `docs/03` §2 table and the committed
  `configs/gates.yaml` and fails when either holds an ID the other lacks; the test also loads the
  committed register and exception files through the loaders.

**Out of scope for this task:** reading real evidence files, the evidence map, the report writer,
the command, `make` targets, the README and results pages.

---

### Task 2: Evidence map, report and command for SimRoom

**Spec sections:** §5.2 (evidence), §5.3, §4 (S1-R2, R5, R11). **Acceptance criteria covered:**
S1-A1, S1-A3, S1-A4, S1-A5 at command level.

**Files**

- Modify `src/world2/eval/gates.py`, `configs/gates.yaml`, `tests/test_gates.py` (evidence
  reference vocabulary below).
- Create `src/world2/eval/acceptance_report.py`, `tests/test_acceptance_report.py`.
- Create `configs/evidence/simroom.yaml`, `configs/evidence/simroom.e2e.yaml`,
  `configs/attestations.yaml` (empty list with a schema comment).
- Modify `src/world2/cli.py` (new command `acceptance`; `e2e-cpu` writes the SimRoom evidence),
  `Makefile` (`acceptance` target; `e2e-cpu` runs the report), `docs/03-eval-plan.md` only if a
  register change needs it, `docs/runbooks/validation-first.md` (how to run the command).

**Evidence reference vocabulary** (extends Task 1; the downloaded files hold no single key for
four gates, and a verdict must point at the downloaded file itself, never at a hand-made copy)

- An evidence reference is `{source, key}` or `{source, keys: [...], reduce}`. A `key` is a dotted
  path and may hold one `*` segment, which selects every child of a mapping or list; a `*` key
  needs `reduce`. `reduce` is one of `max` (numbers), `all_equal` (true when every selected value
  is equal), `distinct` (the sorted list of distinct values). A selected value that is missing
  makes the measurement missing. The report records `key` or `keys`, and `reduce`.
- A gate or an exception gives exactly one of `threshold` and `threshold_key`. `threshold_key` is
  a dotted path in the same source; the report records the value read as `threshold` and the path
  as `threshold_key`. A missing threshold value makes the gate `pending`.
- `==` accepts a boolean threshold or a list of strings (for `distinct`).
- Register changes that use it: `M1.resume_steps` (`all_equal` over the final step counts of the
  full and the resumed run), `M5.lpips` (refined LPIPS `<` `threshold_key` proxy LPIPS, so both
  numbers show), `M6.report_regenerated` (`sources.*.status`, `distinct`, `== ["done"]`; it is no
  longer an attestation). `M1.ply_opens` and `M3.silhouette_alignment` stay attestations.
- Give each `scope: synthetic` gate a `requires_stage`: `proxy` for `M2.simroom_recovery`,
  `synthetic_pose` for the two COLMAP gates, `synthetic_dense_alignment` for the depth and
  silhouette gates.
- Replace placeholder keys in the register with the key names the stage `metrics.json` files
  really use (read the producers and `out/e2e/artifacts/<stage>/simroom/metrics.json`). Keys for
  files that only real scenes have are settled in Task 3.

**Loader hardening carried from the Task 1 review** (same file, each with a test)

- An exception's `comparator` and `threshold` must equal its gate's; a difference is a
  `GateRegisterError`. An exception changes the protocol, never the threshold.
- A malformed field of any YAML type (a list where a string is expected, for `scope`,
  `comparator`, and the like) raises `GateRegisterError`, never `TypeError`.
- A missing register or exceptions file raises `GateRegisterError` that names the path.
- `verify_hashes` reports an evidence path that is absolute or leaves the evidence root as a
  problem for that gate, and does not read it.

**Evidence map** `configs/evidence/<scene>.yaml` (loaded and validated by `acceptance_report.py`;
a malformed map is a configuration error)

```yaml
scene: simroom
kind: synthetic              # synthetic | real
stages: [proxy, synthetic_pose, synthetic_dense_alignment]   # what requires_stage is checked against
synthetic: null              # real scenes: the scene whose map supplies scope: synthetic gates
sources:
  synthetic_acceptance:
    path: validation/synthetic-acceptance.json   # relative to the base
    base: evidence           # evidence (the --evidence-root, default) | repo (a committed file)
    kernel: null             # remote run reference, e.g. "owner/kernel-name v3"
    split_key: null          # dotted path in the file that states the split kind (rollout | window)
    split: null              # declared split, used only when the file predates the split record
overrides:                   # optional, per gate: a full evidence reference that replaces the register's
  M4.latent_gain: {source: clean_eval, key: held_out.rollout.improvement_at_h4}
```

- A gate whose source is not in the map, whose file is missing or unreadable, or whose key is
  absent is `pending` with the reason. Paths never leave their base (reject `..` and absolute paths).
- A learned-model gate takes its split from `split_key` in the file; `split` in the map is the
  fallback and the report then says `split_declared: true`. Neither → `unknown`.
- Attestations: `configs/attestations.yaml` is a list of `{gate, scene, who, when, source, sha256,
  note}`. A gate whose evidence source is `attestations` passes only with an entry for that gate
  and scene. When `source` names a map source whose file is present, its hash must equal `sha256`,
  else `pending` ("attested file changed"). No entry → `pending`. The evidence record points at
  the attestations file and carries `who`, `when` and the attested hash. Nobody adds an entry in
  this task.

**Scope rules**

- `kind: synthetic`: only `scope: synthetic` gates are evaluated, and only those whose
  `requires_stage` is in `stages`. Every other gate is listed under `not_in_scope` with a reason
  that says why (scene-scope and repo-scope gates are measured in real-scene reports; a stage this
  profile does not run).
- `kind: real`: scene gates whose `requires_stage` the map declares are evaluated, the others are
  `not_in_scope` ("scene declares no <stage> stage"). Repo gates are evaluated from this map's
  sources. Synthetic gates are evaluated through the map named by `synthetic:` (its sources, its
  stages, the same evidence root), carry `"reference": "<that scene>"`, and count toward status.
- `counts` covers binding gates only. Logged gates are listed with `binding: false`.

**Command**

```
uv run world2 acceptance --scene <scene> [--evidence-root out] [--out out/acceptance]
    [--evidence-map configs/evidence/<scene>.yaml] [--docs-out docs/results | --no-docs]
    [--require-clean] [--verify]
make acceptance SCENE=<scene>
```

- Writes `<out>/<scene>.json` and `.md` (schema `world2.acceptance/1`, spec §5.3) and, unless
  `--no-docs`, `<docs-out>/<scene>.acceptance.json`: the same report with every evidence `path`
  removed (source name, hash, key and kernel stay). No absolute path appears in either file.
- `generated` is `{commit, when, dirty}`; `dirty` means tracked files differ from HEAD (untracked
  files do not count). `--require-clean` on a dirty tree is a configuration error.
- Exit code: the report's (0 pass, 1 fail, 2 pending). A configuration error (malformed register,
  exceptions or map; an exception whose ADR is missing or not accepted; `--require-clean` on a
  dirty tree) prints the reason, writes no file and exits 3.
- `--verify` re-hashes the evidence named in the existing `<out>/<scene>.json`, prints each gate
  whose file changed or disappeared, writes nothing, and exits 1 on any mismatch, else 0 (S1-A5).

**SimRoom and `make e2e-cpu`** (S1-A1, S1-R11)

- `world2 e2e-cpu`, after its last stage of a full run, calls `evaluate_synthetic` on the proxy
  stage's program and the capture stage's ground-truth program and writes
  `<out>/validation/synthetic-acceptance.json`. The e2e run has no COLMAP cameras; do not pass any.
- `configs/evidence/simroom.e2e.yaml` declares only `stages: [proxy]`. `make e2e-cpu` then runs
  `world2 acceptance --scene simroom --evidence-map configs/evidence/simroom.e2e.yaml
  --evidence-root out/e2e --out out/e2e/acceptance --no-docs`, and `make` fails when it exits non-zero.
- `configs/evidence/simroom.yaml` is the full SimRoom map (evidence root `out/`):
  `synthetic_acceptance` is `validation/synthetic-acceptance.json`. The depth sources come in Task 5,
  so `M3.depth_alignment` is `pending` there for now; do not invent a source for it.

**Tests** (literal fixtures in `tmp_path`; the committed maps are loaded by a test)

- each reducer, the `*` key, `threshold_key`, and their missing-value cases;
- the scope rules for both kinds, including a by-reference synthetic gate in a real-scene report;
- split from `split_key`, declared split, and unknown;
- attestation: no entry, a matching entry, a changed file;
- command level, through the typer app: S1-A3 (deleted evidence → `pending`, exit 2; failing value
  → `fail`, exit 1), S1-A4 (exit 3, no file written), S1-A5 (`--verify` names the gate), the docs
  copy has no `path` and no absolute path, `--require-clean`;
- the SimRoom e2e report on a fixture evidence root passes with exit 0.
- Run `make e2e-cpu` once and paste its last lines and exit code into the report (S1-A1).

**Out of scope for this task:** room and garden maps, exception entries, the dense profile, results
pages, the README, `make docs-check`, the trend file (S1-R12, unscheduled).

---

### Task 3: Evidence maps and reports for room and garden

**Spec sections:** §5.2, §5.4 (last two bullets), §6 (the ADR-023 entry), §9. **Acceptance
criteria covered:** S1-A6; S1-A12 for `M1.resume_psnr`.

**Files**

- Create `configs/evidence/mipnerf360_room.yaml`, `configs/evidence/mipnerf360_garden.yaml`.
- Modify `configs/gates.yaml` (real keys), `configs/gate_exceptions.yaml` (the ADR-023 entry),
  `docs/03-eval-plan.md` (only the `Measured by` cell of a row whose file name changes).
- Create `src/world2/eval/check_record.py`; modify `src/world2/cli.py` (`check-record`), `Makefile`
  (`check-record`), tests for both.
- Generated and committed: `docs/results/{simroom,mipnerf360_room,mipnerf360_garden}.acceptance.json`.

**Rules**

- Read every evidence file before naming a key. Never copy a number from prose, and never edit,
  move or delete anything under `out/` (ADR-016). A source whose file is absent stays in the map
  and its gates are `pending`; do not make the file.
- The evidence root is `out/`. `docs/results/<scene>.json` (the 2026-11-09 eval kernel report) is
  a `base: repo` source; its `sources.<stage>.kernel` values are the kernel references.
- The task report lists, per scene, every binding gate that is `pending` or `fail`, with the file
  that would settle it (spec §8 step 3).

**Room** (`mipnerf360_room`; stages: recon, name_objects, proxy, rollouts, jepa_features,
jepa_train, jepa_plan_eval, refiner_probe, refiner_train, refiner_eval, eval; `synthetic: simroom`)

| Gate | File (under `out/` unless marked) | Where the value is |
|---|---|---|
| `M0.smoke_ok`, `M0.smoke_minutes` | `kaggle/smoke/simroom/artifacts/smoke/simroom/metrics.json` | `ok`; `seconds` (the stage wrote seconds: the register threshold becomes `600` with a comment "10 min"; docs/03 keeps "< 10 min") |
| `M0.check_green` | `validation/check-record.json` | `all_green` (see below; absent today → `pending`) |
| `M1.psnr`, `M1.ssim`, `M2.named_objects`, `M2.mask_iou`, `M2.mjcf_settles`, `M3.determinism`, `M3.penetration`, `M5.lpips`, `M6.report_regenerated` | repo: `docs/results/mipnerf360_room.json` | under `stages.<stage>` and `sources.*.status` |
| `M1.resume_steps`, `M1.resume_psnr` (default) | `validation/remaining-gpu-results/artifacts/validation/mipnerf360_room/metrics.json` | `resume.*` |
| `M1.resume_psnr` (exception) | `validation/gpu-diagnostic-audit.json` | `paired_psnr_differences_db.*`, `reduce: max` |
| `M3.throughput` | `validation/throughput-verification.json` | `allocated_gpu_hours` |
| `M4.latent_gain`, `M4.pose_error`, `M4.planning` | `validation/clean-room-evaluation/artifacts/jepa_plan_eval/mipnerf360_room/metrics.json` | `held_out.rollout.improvement_at_h4`, `pose_err_m`, `success_rate`; `split_key: held_out.trained_split` |
| `M4.critic_auroc` | the same clean-evaluation file if its producer shows `critic.auroc_mean` is measured on rollouts the checkpoint never trained on; otherwise `validation/remaining-gpu-audit.json` `critic.auroc_mean` | say in the report which one and why, with both values |
| `M4.blocked_auroc` (logged) | the file and key that ADR-013 and the docs/03 row mean | say which, with the offline and the closed-loop value |
| `M5.probe_memory`, `M5.probe_step_time` | `kaggle/refiner_probe/mipnerf360_room/artifacts/refiner_probe/mipnerf360_room/probe.json` | `peak_gb`, `s_per_step` |
| `M1.ply_opens`, `M3.silhouette_alignment` | `configs/attestations.yaml` | no entry → `pending`; add none |

**Garden** (`mipnerf360_garden`; the room's stages without the three refiner stages)

- `docs/results/mipnerf360_garden.json` (repo) for the M1, M2, M3 and M6 rows and `M4.latent_gain`;
  `reliability/results/garden/artifacts/reliability/garden/artifacts/jepa_plan_eval/mipnerf360_garden/metrics.json`
  for pose error, planning and the critic, with `split_key: checkpoint_split`. Where a file states no
  split, declare `split: window` in the map. Every learned-model gate must come out labelled `legacy`.
- Garden has no resume, throughput or blocked-head evidence: those gates are `pending`. It declares
  no refiner stage: the M5 gates are `not_in_scope`.

**Exception entry** — add `M1.resume_psnr` to `configs/gate_exceptions.yaml`: `adr: ADR-023`,
`protocol: shared-prefix`, evidence = the three pair differences with `reduce: max`, the gate's own
comparator and threshold. The room report must then show `exception` with the default 0.1535 dB
beside it (S1-A12). Do not add the `M3.depth_alignment` entry (Task 5).

**Check record** (`M0.check_green`: "`make check` green locally and on CI, 3.11 + 3.13")

- `make check-record` runs `make check` and, only when it passes, `uv run world2 check-record
  --out out/validation/check-record.json`. The file holds `commit`, `dirty`, `when`, `python`,
  `local: {green: true}`, `ci: {run_id, conclusion, url, jobs: [{name, conclusion}]}` and `all_green`.
- CI is read with `gh run list --commit <commit> --workflow ci.yml --json databaseId,conclusion,url`
  and `gh run view <id> --json jobs`. `all_green` is `true` only when the tree is clean, the local
  check passed and that run's conclusion is `success` with a 3.11 and a 3.13 job both `success`;
  it is `false` when CI failed; it is `null` (→ `pending`) when `gh` is missing, fails, or shows no
  run for that commit. Tests replace the `gh` call with a fake; no test touches the network.
- Do not run `make check-record` against the network in this task and do not push: the branch is
  not on the remote, so `M0.check_green` stays `pending` until the owner allows a push.

**Reports** — run `world2 acceptance` for `simroom`, `mipnerf360_room` and `mipnerf360_garden` and
commit the three `docs/results/*.acceptance.json`. Expected today: room `pending` (check record,
two attestations, the depth gate) with no `fail`; garden `pending`; SimRoom `pending` (depth,
silhouette). A different result is a finding to report, not something to tune.

**Tests** — the committed maps load and name only known gates and sources; the committed
exceptions pass `check_exceptions` against `memory/DECISIONS.md`; a fixture copy of the room map
gives `exception` for `M1.resume_psnr` with the default value kept; the garden fixture labels a
learned gate `legacy`; the check record's three outcomes (`true`, `false`, `null`).

---

### Task 4: Results pages, README scoreboard and `make docs-check`

**Spec sections:** §5.4, §4 (S1-R7). **Acceptance criteria covered:** S1-A7, S1-A8.

**Files**

- Create `src/world2/eval/docs_sync.py`, `tests/test_docs_sync.py`, `docs/results/simroom.md`.
- Modify `src/world2/eval/report.py` and `src/world2/cli.py` (`report --acceptance`, new command
  `docs-sync`), `Makefile` (`docs-sync`, `docs-check`, `check`), `README.md`,
  `docs/results/mipnerf360_room.md`, `docs/results/mipnerf360_garden.md`, `docs/results/README.md`.

**Generated blocks** — everything between a start and an end marker is owned by the generator;
text outside the markers is never touched.

- Results page: `<!-- acceptance:start -->` … `<!-- acceptance:end -->` holds the scene's gate
  table from `docs/results/<scene>.acceptance.json`: one row per gate in register order (ID, value,
  comparator and threshold, status, split label, evidence source and the first 12 hex digits of its
  hash), an exception row showing the ADR, the protocol and the default result beside the exception
  result, logged gates marked as logged, by-reference gates marked with their scene, then the
  `not_in_scope` list with reasons, the counts, and the commit the report was generated at.
  `world2 report --acceptance <file>` renders the same block when it writes a page. SimRoom gets a
  short page that holds only a header and the block.
- README: `<!-- scoreboard:start -->` … `<!-- scoreboard:end -->` replaces the hand-written
  scoreboard table. Rows are gates in register order, columns are the scenes found in
  `docs/results/*.acceptance.json` (sorted), a cell shows value and status (and `legacy` where the
  report says so), and a last row gives each scene's counts and status. Nothing in a generated
  block depends on the clock or on file order.
- `uv run world2 docs-sync` rewrites the blocks; `--check` writes nothing, prints a diff for each
  stale block and exits 1. `make docs-check` runs the check; `make check` becomes
  `lint typecheck test docs-check`. A page or README without its markers is an error.

**README prose** (S1-A8) — remove the claim that every gate is met on `room`; state the counts the
reports give and link the reports. Any number that stays outside the markers must be one the
reports hold; otherwise delete it or move it under a "2026-11-09 milestone run (window split)" label.

**Tests** — a test runs the check against the repository itself, so CI's `make test` covers it
without a workflow change; on a `tmp_path` copy, changing one scoreboard number makes `--check`
exit 1 and name the block (S1-A7), `docs-sync` then restores it byte for byte, and a missing
marker is an error; block rendering for an exception row, a `legacy` row, a by-reference row and a
`not_in_scope` list.

---

### Task 5: Committed dense profile, its one run, and the two exception entries

**Spec sections:** §6, §5.2 (the dense-profile evidence rule), §4 (S1-R8). **Acceptance criteria
covered:** S1-A11, S1-A12.

**Files**

- Create `configs/validation/synthetic-dense.yaml`, `src/world2/eval/dense_alignment.py`,
  `configs/synthetic_dense_alignment.yaml` and `configs/kaggle/synthetic_dense_alignment.yaml`
  (follow how `smoke` is configured), `tests/test_dense_alignment.py`.
- Modify `src/world2/stages.py` (stage `synthetic_dense_alignment`, scene `simroom`, no upstream),
  `src/world2/eval/gates.py` and `acceptance_report.py` (the profile rule below),
  `configs/gate_exceptions.yaml` (the ADR-024 entry), `configs/gates.yaml` and
  `configs/evidence/simroom.yaml` (the depth sources), `docs/runbooks/validation-first.md`.

**The profile** — `configs/validation/synthetic-dense.yaml` holds exactly the recorded protocol
(ADR-024; the 2026-11-13 run): SimRoom at 256 × 192 with the robot removed, untextured proxy
assets at `spacing: 0.03`, `renderer_eps2d: 0.05`, and 20 views: the 16 SimRoom cameras with no
object moved, then every fourth camera with object 2 moved to position `[1.5, 0.7, 0.45]`,
quaternion `[1, 0, 0, 0]`. Gate: the median depth error of every view is below 0.02 m.

**The runner** (`dense_alignment.py`, called by the stage)

- Reads the profile file from the repository path, with no parameter that can change a profile
  value. A stage config or CLI override that names a profile key makes the stage fail before it
  renders. The renderer takes `eps2d` through its constructor (no patching of `gsplat`).
- Renders the 20 views twice: once with the default smoothing (the renderer's own default, 0.3)
  and once with the profile's. Per view it records `alignment_metrics` (depth error, coverage,
  per-object silhouette IoU, segmentation agreement).
- Writes `metrics.json` with: `profile: {path, sha256, values}`, `overrides: []`, `commit`,
  `renderer`, `device`, library versions, `n_views`, and for `default` and `dense` each
  `eps2d`, `pass_views`, `worst_view_median_m`, `min_object_iou`, `per_view`.
- On a machine with no CUDA it runs the CPU renderer; that is what the tests use, on a tiny
  profile fixture (small image, coarse spacing, two views). The committed profile is run on a
  Kaggle T4 by the orchestrator, not by the implementer and not in CI.

**The profile rule** (spec §5.2) — an exception entry may name `profile: <repo path>`. Its
measurement counts only when the evidence file's `profile.sha256` equals the SHA-256 of that
committed file and its `overrides` is an empty list; otherwise the exception measurement is
missing with the reason, and the gate keeps its default verdict or `pending`. The report records
the profile path and hash in the exception block.

**Register and map** — `M3.depth_alignment` default: `default.worst_view_median_m` of the run's
`metrics.json`; the ADR-024 exception: `dense.worst_view_median_m`, `protocol: synthetic-dense`,
`profile: configs/validation/synthetic-dense.yaml`. Source path in `configs/evidence/simroom.yaml`:
`kaggle/synthetic_dense_alignment/simroom/artifacts/synthetic_dense_alignment/simroom/metrics.json`.
Until the run exists both are missing and the gate is `pending`.

**Tests** — the committed profile parses and has 20 views; the runner on the tiny fixture writes
every field above; an override of a profile key fails; the profile rule: matching hash and no
override → `exception`; changed hash → not `exception`; non-empty `overrides` → not `exception`.

**After review, the orchestrator** uploads the source snapshot, pushes the kernel once, pulls the
output, and regenerates the three reports and the generated doc blocks. If the run does not give
20 of 20, the gate stays `pending` or `fail`, the profile is not touched, and the owner is told.

---

### Task 6: Document corrections and step closure

**Spec sections:** §5.5, §7 (S1-A9, S1-A10). Test counts in `CLAUDE.md` and the runbooks, the PRD
§5 table, the spec status line, the session log.

**Files** — `docs/03-eval-plan.md`, `docs/05-prd.md`, `docs/specs/S1-audited-baseline.md`,
`docs/04-roadmap-and-risks.md`, `docs/runbooks/validation-first.md`,
`docs/runbooks/scene-reliability.md`, `docs/01-architecture.md` (the eval component gains the
register and the acceptance report), `CLAUDE.md`, `README.md` (outside the markers only),
`memory/GLOSSARY.md`, `memory/SESSION_LOG.md`. No code.

- **docs/03 §2, "Accepted exceptions"** (S1-A9): for each of ADR-023 and ADR-024 state the result
  the committed reports show (status, exception value, default value beside it), and name the
  profile file and the run for ADR-024. Remove "still owed" only if the report shows `exception`.
  Every number is read from `docs/results/*.acceptance.json`.
- **PRD §5** (S1-A9): bring the table to what the three reports say (counts, statuses, what is
  `pending` and on whom it waits). PRD §8 and §11: tick or annotate only what the reports prove.
- **Test count**: replace the stale "latest checks" count in `CLAUDE.md` and the two runbooks with
  the count the final `make check` prints. A dated historical sentence keeps its number.
- **Spec S1**: header `Last updated`, and a short "Build state" note listing S1-A1 … A12 with
  met or open, each with its evidence (a test name, a file, a command). An open criterion says
  what it waits on. Do not mark the spec accepted; that is the owner's.
- **CLAUDE.md**: rewrite "Current phase" so it gives the audited state (per-scene counts, what
  is open), names the new commands in "Dev commands" (`acceptance`, `docs-check`, `check-record`)
  and the register in "Invariants".
- **Glossary**: gate register, evidence map, attestation, exception (gate), legacy split.
- **Session log**: one entry for 2026-11-16 (what changed, next, open threads).
- Finish with `make check` and `make e2e-cpu`; paste both tails into the report (S1-A10, local half).
