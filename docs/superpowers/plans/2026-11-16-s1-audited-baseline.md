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
S1-A1, S1-A3, S1-A5 at command level.

Detail is fixed by the orchestrator after the evidence survey; see the task brief.

---

### Task 3: Evidence maps and reports for room and garden

**Spec sections:** §5.2, §5.4 (last two bullets), §9. **Acceptance criteria covered:** S1-A6.

Detail is fixed by the orchestrator after the evidence survey; see the task brief.

---

### Task 4: Results pages, README scoreboard and `make docs-check`

**Spec sections:** §5.4, §4 (S1-R7). **Acceptance criteria covered:** S1-A7, S1-A8.

Detail is fixed by the orchestrator after Task 3; see the task brief.

---

### Task 5: Committed dense profile, its one run, and the two exception entries

**Spec sections:** §6, §5.2 (the dense-profile evidence rule), §4 (S1-R8). **Acceptance criteria
covered:** S1-A11, S1-A12.

Detail is fixed by the orchestrator after the evidence survey; see the task brief.

---

### Task 6: Document corrections and step closure

**Spec sections:** §5.5, §7 (S1-A9, S1-A10). Test counts in `CLAUDE.md` and the runbooks, the PRD
§5 table, the spec status line, the session log.

Detail is fixed by the orchestrator after Task 5; see the task brief.
