# S6b — Guided phone capture at scale

- **Status:** proposed for v1.1 under [ADR-052](../../memory/DECISIONS.md#adr-052--360-first-for-installation-phones-for-scale-2026-12-16). [ADR-054](../../memory/DECISIONS.md#adr-054--adr-053-accepted-installation-and-pilot-exits-accepted-2026-12-16) accepts the separate expansion decision and the restart rule, not this spec. No pilot, fieldwork or contributor access is authorized by this spec.
- **Last updated:** 2026-12-16 (pilot exit, expansion and the accepted restart rule)
- **Related:** [PRD](../05-prd.md) G9, FR-F4/F5, FR-E6, FR-K1–K8, NFR-1/3/4/5, Q17 · [S4 flat capture](S4-phone-capture.md) · [S6 installation](S6-360-footage.md) · [Evaluation plan](../03-eval-plan.md)

## 1. What a contributor can do

A site operator invites someone who already works in the zone. The contributor needs a
phone, a task and a private return path. A maintainer handles scene configuration and compute.
An authorized reviewer decides whether the evidence supports a new simulation revision.

| Task | Starting point | Contributor action | Useful outcome |
|---|---|---|---|
| Set up a [small site](../05-prd.md#proposed-zone-definitions) | Permission for a new zone, no parent | Follow the dense [phone guide](../runbooks/phone-capture.md), measure camera height and record an independent length. | A first private revision with a scale check, coverage map, unresolved areas and replay. A prior 360° visit at this site is unnecessary. |
| Check a known area | An approved 360° or phone revision | Walk past stable landmarks on both sides of the target. Show it from offset positions, including where it was previously seen. | A reviewed change proposal, a verified no-change observation or a request for more evidence. |

For example, a supervisor needs to know whether a shelf still occupies a particular bay.
The task names the bay and two nearby fixed features to include in the walk. If cartons hide
the bay, mark it unknown. If the shelf moved, verify the old and new footprints before
proposing the move. A reviewer can request a second angle without remapping the building.

## 2. Scope and dependencies

The proposed internal installation is [S6](S6-360-footage.md). S6b reuses its private site record
and the S4 quality checks. The existing S4 `paths` option fits one camera to several clips.
Separate phones, lenses or sessions need separate calibration and registration. The existing
[phone run](../runbooks/living-room-verification.md) establishes neither cross-device accuracy
nor contributor throughput.

Start with authorized site staff or partner teams. A task sheet, private file exchange and
local reviewer report suffice for the trial. There is no requirement for accounts, public
uploads, a native app, a global map or unattended fusion. A short check cannot bootstrap a
full world. Sparse reconstruction and generated completion stay in S7/S8. No revision
certifies a physical route or controls a robot.

## 3. Requirements and evidence

All rows are proposed P0 for v1.1. The tests in §7 must link to the task, input hashes,
configuration, decisions and outputs used. The field evidence stays private.

| Requirement | PRD | Observable outcome | Test |
|---|---|---|---|
| S6b-R1 | FR-K1 | Only a permitted task in the specified zone enters processing. | S6b-A1 |
| S6b-R2 | FR-K2 | A contributor receives usable capture instructions and specific feedback before costly work. | S6b-A2 |
| S6b-R3 | FR-K3, FR-F4, FR-F5 | A dense phone walk at a second place produces the same handoff as a 360° install. | S6b-A3 |
| S6b-R4 | FR-K4 | Independent camera sessions can be localized and checked against a known zone. | S6b-A4 |
| S6b-R5 | FR-K5 | The reviewer can distinguish change, no change and insufficient coverage. | S6b-A5 |
| S6b-R6 | FR-K6 | Retries, duplicate evidence, conflicts and stale parents have deterministic outcomes. | S6b-A6 |
| S6b-R7 | FR-K7, FR-E6 | The approved state changes only after checks and can be restored. | S6b-A7 |
| S6b-R8 | FR-K8 | Complete the protocol, record the result and decide whether to expand under §6. | S6b-A8 |

## 4. Task and capture contract

### 4.1 Private records

Keep the following records alongside the private artifacts. These are proposed fields and
do not change `cameras.json` or `scene_program.json` v1.

| Record | Minimum contents |
|---|---|
| Assignment | Unique task ID, opaque site and zone IDs, `setup` or `check`, requested observation, time window, responsible reviewer, permission scope and retention deadline. A check pins the approved revision ID and program SHA-256. Setup requires no existing revision for that zone. |
| Attempt | Task and attempt IDs, pseudonymous contributor, time, source SHA-256, session, device and lens profile, pre-flight record and action. Keep every retry under its original task. |
| Evidence | Parent identity, independent session calibration, transform, fit and held-out landmark IDs, residuals, visibility of target and reference, proposed object correspondence, reason and uncertainty. |
| Decision | Reviewer, time, reason, verified outcome or next action, affected region and candidate hash if any. Link to the separately collected reference check during the pilot. |
| Revision | [S6 §6.11](S6-360-footage.md#611-private-installation-record) plus input evidence IDs, prior revision, checks and rollback reference. A phone setup begins a new history. |

The site owner must authorize recording, storage, review and the permitted return channel.
Check permission before capture, processing and promotion. Inspect clips locally for bystanders
and sensitive details before transfer. Reject material outside the approved scope. Stop use
on revocation or expiry and apply the agreed deletion policy to raw and derived copies.
Suspend affected revisions until review if required evidence is withdrawn. Keep only
permitted audit data. No private images, personal identifiers, precise locations, clips,
splats or task records enter Git. Reports in the repository contain aggregate numbers only.

### 4.2 Instructions and feedback

1. Confirm the assigned zone, privacy conditions, task type and examples of the required
   landmarks. Record with one fixed lens per session. For setup, follow S4 §5. For a check,
   include fixed features before and after the target with visible sideways motion.
2. Run local checks for decode, orientation, projection, lighting, blur, motion and overlap.
   Use the S4 dense profile for setup. Measure a separate short-walk profile on fixtures
   before field use. A short walk must show the target and the specified context. It cannot
   bypass a failed dense build or relax the existing S4 thresholds.
3. Return an actionable result. For blur, ask for steadier movement in better light. For a
   stationary pan, ask the contributor to move sideways. For missing landmarks, name which
   side to include. For a privacy issue, stop transfer. A warning requires a recorded
   disposition before further processing.
4. After a retake, keep the history and charge its time to this assignment. If the task
   reaches its time or attempt limit, the reviewer schedules a trained survey or leaves
   it unresolved. Limits are fixed in the pilot plan before the first assignment.

### 4.3 Two processing paths

**Setup.** A maintainer runs one dense S4 chain using scene configuration alone. Check
registration in one model, the S4 real-photo control, M1–M4, the full compute sum and an
independent taped length under S4 §6.6. Issue the private site record and S5 replay only
after review. Complex or inaccessible zones can return to the managed 360° path. Count
that outcome as a fallback in the setup cohort.

**Check.** Localize each session against the pinned revision using fixed, spatially distributed
features outside the suspected change. Fit a transform into the existing metric frame.
Test it on landmarks withheld from the fit. Never use the suspected moving object or the
independent tape reference to force alignment. Log the calibration, transform, residuals,
overlap and rejected observations. Reject ill-conditioned or ambiguous fits. Missing units,
inadequate translation, missing reference features or a failed validation leave the task
unresolved. A registration percentage alone cannot establish a change.

Preserve OpenCV camera axes, `wxyz` quaternions and z-up world coordinates. Object IDs are
stable in a revision. Across independent reconstructions, match using geometry and context,
record the correspondence and have the reviewer confirm it. A repeated integer ID or object
name alone provides no correspondence.

## 5. Review and rollback

| Evidence at review | Action | Effect on the current site |
|---|---|---|
| Stable alignment and the same visible state | Record verified no change, time and observed extent. | Keep the approved geometry and its hash. |
| Supported difference with visible prior and current footprints | Prepare a candidate on a copy. Check identity, location and affected surroundings. | Hold until review and validation finish. |
| Occlusion, weak registration, uncertain identity or missing views | Mark the area unverified. Ask for a specific retake or a trained 360° visit. | Preserve the parent and flag the area as unresolved. Absence of evidence never clears space. |
| Duplicate task or repeated source | Link to the existing attempt. Record genuine extra work once. | No extra outcome or independent corroboration. |
| Conflicting observations, changed parent or withdrawn permission | Hold the proposal. Recheck permissions, re-localize against the latest revision if eligible or escalate. | No automatic merge or overwrite. |

Group compatible reviewed changes against a single parent. Run expensive stages on the
candidate revision, never by default on every incoming clip. Record affected areas,
unchanged-region checks, scale, repeatable simulation and replay hash. Use S3 edit checks
and compare A* with latent planning on edits using the frozen original predictor (FR-E6).
Rebuilds must pass the applicable M1–M4 and cost checks. Carry forward only evidence
whose inputs are unchanged. Missing or invalidated evidence leaves the candidate pending.

Before publication to the private folder, verify the active parent and permissions again.
Switch the active reference only if both still match the reviewed decision. Keep the prior
approved package available under the retention policy. If a check fails, leave the active
reference untouched. A rollback restores a still-permitted prior revision by hash, records
who did it and why, and verifies replay and program identities together.

## 6. Does this scale?

Agree the protocol in PRD Q17 before assignment. Record permitted sites, device and operator
mix, task types, sample size, observation window, retake limits, reference method, pricing
basis, quality and turnaround limits and how uncertainty affects the decision. Calibrate
on separate cases. Freeze tolerances for alignment, visibility and change detection before
evaluating held-out tasks.

**Compare installations separately.** Run the full comparison in v1.1, even if an
optional small check followed the S6 rehearsal. In one authorized zone with a fixed layout, use a
full phone walk and a translated 360° walk. Alternate their order across trials. Define
the target footprint, openings and common coverage grid in advance. Build independently
and hold back the same reference lengths until reviewers have recorded the estimates.
Measure absolute opening errors in centimetres and unknown floor area in square metres
within that footprint. Log capture, upload, processing, correction time and actual revisits.
Keep a missing opening in the coverage count. This test cannot satisfy FR-F5 or establish
a universal site-size limit.

**Compare ongoing checks.** Match guided phone checks to repeat 360° surveys by zone, change
type and time window. Randomize within comparable groups where feasible. An independent
checker records the state without seeing the proposed label. Include unchanged, known
moved and deliberately obscured cases. Use a full 360° rescan as a comparator for a moved
object. Judge each method against the independent observation. Report the cost of pilot-only
reference collection separately for both groups. Include any reference visits that routine
operations would still require in operational costs.

| Measure | Calculation for each group |
|---|---|
| Coverage and completion | Start with all unique assigned checks. Report on-time attempts, no response, first-pass yield, retakes, rejected, unresolved and late tasks. Count an assignment at most once in the verified total. |
| Verified outcome | A timely reviewer decision of change or no change that agrees with the independent reference. Divide by all assigned checks. Separately report verified tasks completed without an operator visit. An escalation alone earns no credit. |
| Accuracy | Count false changes among known unchanged cases, missed changes among known changed cases, and approvals of obscured or unsupported areas. Show denominators, abstentions and missing references. |
| Visits and workload | Count actual operator visits per assigned check, including fallback visits. Compare matched groups directly. Log review minutes, tasks per reviewer-hour, processing time, GPU-hours and median and tail turnaround. |
| Unit cost | Sum contributor time for all attempts, incentives, triage, review, travel, fieldwork, compute, storage and allocated overhead on the same basis. Divide by verified outcomes. Report setup cost per accepted site separately. |

Record both the share of assignments that received a timely response and the share of
those responses independently resolved without a visit. Their product gives verified
no-visit outcomes per assignment when each task counts once. Compare actual visits
between groups to estimate visits saved. An unanswered task is never a saving by itself.

**Counting example, illustrative only.** Of 10 assigned checks, 8 receive timely replies,
5 are verified remotely, 3 more are verified by 3 fallback visits and 2 remain unanswered.
One person sends a retake. There are 9 clips, 5/10 remote resolutions, 8/10 verified
outcomes and 3/10 visits per assignment. Divide all operating costs by 8. Only a matched
comparison can establish how many visits were saved.

A zero denominator is **unmeasured**. Preserve failures, missing references and abandoned
tasks in the ledger. Report results by site, baseline type and device family with counts and
uncertainty. Separate the cost of one initial 360° installation from repeat maintenance.

**Pilot exit (FR-K8).** Follow the frozen protocol and record the evidence, decision and
reason. A complete negative result can close this item. Keep exit open for missing required
evidence, an unmeasurable comparison or an incomplete protocol. False or unsupported clearance,
unauthorized promotion or failed rollback blocks exit and expansion. Stop and investigate.

**Restart rule (accepted, ADR-054, PRD Q17).** A pilot with a safety failure stays on
record and can never close FR-K8. Record the cause, verify the fix
and obtain owner authorization before starting a new pilot. Only the new pilot can close
FR-K8 on its own evidence. Never pool results across the two pilots.

**Expansion.** Require the agreed quality, completion, time, sample and uncertainty limits
and both fewer operator visits per assignment and lower cost per verified outcome than
matched repeat 360° surveys. Otherwise retain managed installation. Evidence supports only
the tested sites and devices. Other v1.1 requirements still apply.

## 7. Acceptance criteria

- [ ] **S6b-A1** CPU fixtures reject wrong-zone, expired, revoked and unapproved tasks before
  processing. Test withdrawal after review and removal of disallowed copies.
- [ ] **S6b-A2** Non-engineers complete a guided task without repository access. Blurred,
  stationary, obstructed and wrong-lens examples yield a specific corrective action or stop.
- [ ] **S6b-A3** At a second physical place, staff use only a phone for the dense walk.
  Inspect the M1–M4, scale, compute and handoff evidence. Verify FR-F4 across places.
- [ ] **S6b-A4** Compare repeat walks on the same phone and a different model against an
  unchanged zone. Check independent calibration and held-out residuals. Mixed intrinsics,
  ambiguous landmarks and a planted bad transform cannot create an accepted change.
- [ ] **S6b-A5** Test the unchanged, moved and hidden cases against both 360° and phone
  baselines. Confirm visible changes with independent evidence and keep hidden areas
  unresolved. A deliberately mismatched object ID must be detected.
- [ ] **S6b-A6** Replay a duplicate, a conflict, a failed retake and a stale task. Verify
  single credit, recorded fallback and unchanged parent bytes.
- [ ] **S6b-A7** Demonstrate a reviewed change with applicable reports and FR-E6. Simulate
  a simultaneous newer revision and a failed build. Neither can overwrite the active
  package. Restore the previous approved program and replay by hash.
- [ ] **S6b-A8** Inspect the paired installation comparison. Recompute §6 from all assigned
  checks, including retries, non-response and fallback. Verify adherence to protocol and
  the recorded decision. A complete safe trial with no savings qualifies for exit only.
  Reproduce the counting example. Separate fixtures for an undefined cost, missing
  evidence and each safety failure must leave exit open. Under the restart rule,
  reject a restart missing any prerequisite and any pooled result. Verify that a qualifying
  new pilot can close FR-K8 while the failed pilot remains on record.

## 8. Build order and stop conditions

1. Build private task and decision fixtures, feedback and cost arithmetic on CPU.
2. Exercise alignment, identity, occlusion, stale writes and rollback on synthetic controls.
3. Once authorized, compare setup methods in one unchanged zone. A different site waits
   for the original v3 object 20 comparison (date: owner to set) and explicit release of
   the second-room hold. Keep viewer variants on hold. No new GPU work is implied.
4. Apply §6. Record a complete negative finding and retain managed installation if the
   expansion conditions fail. Missing evidence leaves exit open. After a safety failure,
   stop and investigate. A new pilot must follow the restart rule in §6.
