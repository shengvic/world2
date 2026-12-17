# S6b guided phone capture — Sprint 5 implementation plan

> **For agentic workers** — Use `superpowers:subagent-driven-development` or `superpowers:executing-plans` for authorized implementation. Work through the checkboxes in dependency order.

**Status** — Proposed v1.1 work. **Last updated** — 2026-12-16 (ADR-054). **Related** — [Sprint overview](2026-12-16-capture-sprints.md) · [S6 handoff](2026-12-16-s6-installation.md#sprint-4)

**Goal** — Test whether invited staff can set up a [small site](../../05-prd.md#proposed-zone-definitions) by phone and check changes economically. Under [ADR-054](../../../memory/DECISIONS.md#adr-054--adr-053-accepted-installation-and-pilot-exits-accepted-2026-12-16), record a decision even when the pilot finds no savings.

**Architecture** — Use a private task sheet, a permitted return channel and a reviewer’s local report. Link each check to one approved revision. Build a candidate on a copy only when the evidence supports a change.

**Tech stack** — Python 3.11+, typed private records, pytest, OpenCV, the existing S3–S6 pipeline, private Kaggle CPU workers and approved T4 jobs.

**Spec** — [S6b §§3–8](../../specs/S6b-phone-at-scale.md#7-acceptance-criteria) · [PRD §8 and Q17](../../05-prd.md#8-definition-of-done) · [S4 capture guide](../../runbooks/phone-capture.md)

## Global constraints

- Apply the [shared compute and completion rules](2026-12-16-capture-sprints.md#global-constraints). Treat Sprint 5 as three milestones. Finishing the fixtures leaves the field criteria open. v1.1 requires a completed v1.0.
- S6b reuses the S6 site record and S4 dense capture path. A new small site may begin with a phone alone. A short check requires an approved parent. A second device in one room cannot satisfy FR-F5.
- Keep data private. Check permissions before recording, transfer, processing and promotion. Screen for people and sensitive details before any transfer. Use only permitted retention and removal procedures. A site owner controls access. Contributors need no repo access.
- Preserve per-session calibration, OpenCV axes, `wxyz`, z-up, stable revision IDs and `scene_program.json` v1. Match across revisions using geometry and context.
- Avoid public uploads, automatic merging, a native app, a new viewer, S7/S8 generation and physical robot control in this pilot. Use private CPU workers for fixture batches and arithmetic. Reserve T4s for authorized dense runs, rendering and learned planning. The reviewer stays in control of promotion. The proposed `PilotPolicy` and `validate_protocol` live in `src/world2/contributions.py`. Define the policy fields in 5A using fixtures, then freeze their real values at 5B.

## Review focus

1. A task expires after a reviewer approves it. Check permission again immediately before promotion.
2. Two attempts use the same clip. Record real workload once and credit at most one outcome.
3. A changed object is used as an alignment landmark. Reject contaminated or ill-conditioned fits.
4. A later revision becomes active while a candidate builds. Leave that active version untouched.
5. A matched group has zero verified tasks. Report unit cost as unmeasured.

## 5A · Prove the workflow on synthetic controls

### Task 1 — Assign and triage private tasks

**Files** — Create `src/world2/contributions.py`, `tests/test_contribution_tasks.py` and a draft task sheet in `docs/runbooks/phone-capture.md`. Reuse `src/world2/capture/preflight.py`. The sheet contains instructions only.

**Interfaces** — `validate_task(task: Assignment, parent: SiteRevision | None, now: datetime) -> None` and `triage(task: Assignment, attempt: Attempt) -> Feedback`. Use the [S6b §4.1 fields](../../specs/S6b-phone-at-scale.md#41-private-records), including session, lens, source SHA-256 and permission deadline. The proposed outcome is proceed, specific retake, stop or escalate.

- [ ] Write `test_reject_before_processing` for wrong zone, expiry, revoked rights, unapproved return channel and a missing or mismatched check parent. Assert no downstream work. Add `test_retry_history` with a duplicate source, real retake and exhausted attempt limit. Check billing and single credit.
- [ ] Run `uv run pytest -q tests/test_contribution_tasks.py`. Confirm the missing validation. Implement assignment checks before decoding and again before reuse. Test withdrawal and removal of disallowed raw and derived copies.
- [ ] Add cases for blur, stationary pan, obstruction, missing landmarks and lens change. Assert corrective guidance or a stop. Keep setup on S4’s dense profile. Calibrate a separate short-check profile on distinct fixtures. Record warning dispositions.
- [ ] Rerun the module with `tests/test_preflight.py`, inspect the task sheet and prepare `Capture: validate private tasks and actionable retakes`. Covers S6b-A1, the fixture part of A2 and retries in A6.

### Task 2 — Align observations independently and classify changes

**Files** — Create `src/world2/capture/session_alignment.py` and `tests/test_session_alignment.py`. Reuse `src/world2/common/camera.py`. Add reviewed evidence types to `src/world2/contributions.py`.

**Interfaces** — `align_session(session: Session, parent: SiteRevision, policy: PilotPolicy) -> AlignmentEvidence` and `review_observation(evidence: AlignmentEvidence, visibility: Visibility) -> ReviewAction`. Fit on distributed fixed landmarks. Test on a disjoint set and record residuals and uncertainty. Never fit to the moving object or withheld tape length.

- [ ] In `test_review_matrix`, exercise unchanged, moved and obscured objects against both 360° and phone parents. Expect logged no change, a candidate on a copy or unresolved with a retake. Verify that a hidden footprint can never establish clearance.
- [ ] Run `uv run pytest -q tests/test_session_alignment.py` and observe the missing decisions. Add cases for mixed intrinsics, insufficient translation, absent units, contaminated landmarks, ambiguous IDs and a planted bad transform. Require unresolved or rejected outcomes.
- [ ] Implement one calibration per camera session, independent residual checks and explicit correspondence review for old and new footprints. Preserve existing geometry on uncertainty or disagreement.
- [ ] Rerun the module and inspect per-case evidence. Prepare `Capture: verify phone observations against fixed landmarks`. S6b-A4 and A5 still need the field comparisons below.

### Task 3 — Verify changes, publish privately and restore

**Files** — Extend `src/world2/installation.py`. Reuse `src/world2/proxy/edit.py` and `src/world2/eval/planning_eval.py`. Add `tests/test_revision_promotion.py` and `tests/test_edited_planning.py`.

**Interfaces** — `promote(candidate: SiteRevision, expected_parent: str, review: Decision) -> SiteRevision` and `restore(revision_hash: str, review: Decision) -> SiteRevision`. Under one writer lock, re-read the active parent and rights, verify the candidate and switch the private pointer atomically. Restore only permitted, intact prior packages.

- [ ] Write `test_stale_writer`, `test_revoked_after_review`, `test_failed_build` and `test_restore_by_hash`. Assert the active program and replay hashes stay paired under conflict, failure or rollback. Verify actor, time and reason.
- [ ] Run `uv run pytest -q tests/test_revision_promotion.py tests/test_edited_planning.py`. Verify failures before implementation. Include a fixture where one required report is invalidated and a proposed update must remain pending.
- [ ] Verify S3 edit locality, scale, unaffected regions, reproducible simulation and matching replay. Retain the v1.0 paired A* report (FR-E8). For v1.1 FR-E6, compare A* and latent planning on the edited world with the original predictor frozen. Pin matched goals, program hashes, predictor digest, seed and evaluation protocol. Record before/after differences, skipped and completed trials. Rebuilds need applicable M1–M4 and cost checks.
- [ ] Run the tests again with `tests/test_edit_program.py`. Require no publication on unverified, unchanged, stale, conflicting or unauthorized input. Prepare `Installation: protect reviewed updates and rollback`. Covers S6b-A6 and the synthetic part of A7.

## 5B · Validate setup at two physical places

### Task 4 — Freeze the field protocol and collect independent evidence

**Files** — Add a blank protocol and evidence checklist to `docs/specs/S6b-phone-at-scale.md`. Create `tests/test_pilot_protocol.py`. Keep the filled protocol, records and measurements private.

**Interface** — `validate_protocol(policy: PilotPolicy) -> None` in `src/world2/contributions.py`. Record a digest before assignment. Material changes create a new cohort and separate results.

- [ ] Write `test_incomplete_protocol_blocks_assignment`. Remove each required field in turn. Run `uv run pytest -q tests/test_pilot_protocol.py` before and after validation is implemented. No omission can silently become an unlimited allowance.
- [ ] Complete the following decision record with the owner and reviewer **before field use**. Fixture values cannot answer Q17.

| Decision | Required entry |
|---|---|
| Access and privacy | Authorized sites, invited roles, permitted devices, transfer method, retention, withdrawal and reviewer. Verify independent comparison of original v3 object 20 (date: owner to set) and release of the second-room hold before a different site. Keep viewer variants on hold. |
| Comparison | Eligible tasks, assignment unit, sample size and justification, matching, order, observation window, retake limits and how independent reference observations stay blind to candidate labels. |
| Quality | Alignment, visibility and change tolerances calibrated on separate cases, completion and accuracy limits, maximum turnaround and reviewer capacity. |
| Economics | Comparable labour, incentives, travel, compute, storage and overhead rates. Define how reference work, uncertainty and missing observations affect the decision. |
| Compute | Private job scope, permitted inputs, budget, device allocation, operator and stop rules. Apply the [S6 compute target](../../specs/S6-360-footage.md#68-the-run-and-its-gates) to 360° builds. It stays provisional until rehearsal. Raising it requires an ADR. |

- [ ] **When authorized**, run the full v1.1 comparison even if a small check followed rehearsal. Compare a full phone walk with a translated 360° walk in one unchanged zone. Alternate order. Build independently. Use one predeclared footprint, opening list, grid and withheld references. Record opening error in cm, unknown floor in m², missing openings, time, retries, corrections and revisits. Include [S6 opening checks](../../specs/S6-360-footage.md#68-the-run-and-its-gates) for any clearance claims. Report operator time, retakes and cost per accepted site separately.
- [ ] **When the second-site hold is lifted**, verify a non-engineer can perform phone-only setup at a different place. Require S4 registration and real-photo control, M1–M4, complete cost evidence, independent scale within 10% `[estimate]` at each own-place scene and the S6 private handoff. Record any fallback. This supplies S6b-A2/A3 and FR-F4/F5.
- [ ] Recheck unchanged, moved and obscured cases with the same and a different device model against both baseline types. Include an independent reference and a repeat 360° comparison for moves. Demonstrate the reviewed edit and FR-E6, withheld promotion, stale-parent protection and rollback. Inspect the evidence for S6b-A4–A7. Prepare `Pilot: document paired installation and second-site checks` with permitted aggregate results only.

## 5C · Decide whether to expand

### Task 5 — Count assignments and compare repeat visits

**Files** — Create `src/world2/eval/phone_pilot.py` and `tests/test_phone_pilot.py`. Update the pilot protocol and `docs/03-eval-plan.md` with reviewed definitions. Build the calculator during 5A so that counting rules are known before 5B.

**Interfaces** — `summarize(assignments: Sequence[Assignment], attempts: Sequence[Attempt], decisions: Sequence[Decision], policy: PilotPolicy) -> PilotSummary` and `compare(phone: PilotSummary, repeat_360: PilotSummary, policy: PilotPolicy) -> PilotDecision`.

- [ ] Write `test_counting_example`, `test_zero_verified` and `test_no_saving_without_match`. Use the [S6b §6 example](../../specs/S6b-phone-at-scale.md#6-does-this-scale) with 10 assignments, 8 replies, one retake, 5 remote verifications, 3 verifications after visits and 2 unanswered tasks.

```python
assert (result.clips, result.verified, result.remote_verified) == (9, 8, 5)
assert result.visits_per_assignment == pytest.approx(3 / 10)
assert result.cost_per_verified == pytest.approx(all_operating_costs / 8)
assert unverified_group.cost_per_verified is None
```

- [ ] Run `uv run pytest -q tests/test_phone_pilot.py`. Verify a failing count first. Implement a ledger that counts all unique assignments and all actual effort, including retries, failures, reviews, non-responses and fallback visits. Include routine reference costs. Separate pilot-only reference work.
- [ ] Rerun for no denominator, duplicates, late replies, missing references, unequal coverage and false approvals. Require a timely independent match to count a verified outcome. Report accuracy, unresolved cases, review minutes, throughput and turnaround by device, site and baseline type.
- [ ] **Exit test for S6b-A8** — Verify the paired setup evidence and repeat-check ledger against the frozen protocol. Match by zone, change type and time window. Record the decision and reasons. Test a complete negative outcome that closes A8 without expansion. Missing evidence, an undefined comparison, false or unsupported clearance, unauthorized promotion or failed rollback must block exit and expansion.
- [ ] **Expansion decision** — Require all quality, coverage, completion, capacity, timing, sample and uncertainty limits. Both actual visits per assignment and cost per verified outcome must fall versus matched repeat 360° surveys. Otherwise retain managed installation. Limit any recommendation to the tested cohort.
- [ ] Apply the shared checklist, reconcile S6b-A1–A8 with the evidence and prepare `Eval: compare verified phone checks with repeat surveys`. Record v1.1 release readiness separately from the pilot decision.

## Required evidence by task

The task numbers refer to this plan. Keep a criterion open until its complete evidence is reviewed.

| Requirement | PRD | Tasks | Acceptance checks | Evidence |
|---|---|---|---|---|
| S6b-R1 | FR-K1 | 1, 3 | S6b-A1 | Permission, expiry and withdrawal checks at intake and publication |
| S6b-R2 | FR-K2 | 1, 4 | S6b-A2 | Non-engineer trial with corrective feedback |
| S6b-R3 | FR-K3, FR-F4, FR-F5 | 4 | S6b-A3 | Second physical site, phone only, independently verified scale |
| S6b-R4 | FR-K4 | 2, 4 | S6b-A4 | Cross-device calibration with withheld landmarks |
| S6b-R5 | FR-K5 | 2, 4 | S6b-A5 | Moved, unchanged and hidden cases on both baseline types |
| S6b-R6 | FR-K6 | 1, 3, 4 | S6b-A6 | Single credit and safe handling of stale or conflicting evidence |
| S6b-R7 | FR-K7, FR-E6 | 3, 4 | S6b-A7 | Approved copy, planning evaluation and restoration by hash |
| S6b-R8 | FR-K8 | 4, 5 | S6b-A8 | Paired setup evidence, matched ledger, protocol checks and recorded decision, including a negative outcome |
