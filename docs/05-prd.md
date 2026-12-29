# 05 — Product requirements (PRD)

- **Status:** proposed 2026-11-13 (ADR-021); release plan proposed 2026-11-14 (ADR-022). The owner set the 360°-first priority on 2026-12-16. [ADR-052](../memory/DECISIONS.md#adr-052--360-first-for-installation-phones-for-scale-2026-12-16) revises the release allocation. [ADR-053](../memory/DECISIONS.md#adr-053--installation-and-pilot-exits-2026-12-16) adds the exit rules. The owner accepted both on 2026-12-16 ([ADR-054](../memory/DECISIONS.md#adr-054--adr-053-accepted-installation-and-pilot-exits-accepted-2026-12-16), Q10). Gates quoted from `docs/03-eval-plan.md` are accepted and unchanged. Every number tagged `[estimate]` is a first proposal the owner has not confirmed (§11). The owner's answers of 2026-11-14 to §11 Q3, Q4, Q5 and Q9 are accepted decisions (ADR-023 … ADR-026), and so are the answers of 2026-11-16 on the paid GPU and on who records the step-4 clip (ADR-027, ADR-028; Q16 and the rest of Q4). Q8 was answered on 2026-12-14 (ADR-051)
- **Last updated:** 2026-12-29 (SimRoom silhouette approved by the owner and benchmark reports made again, §§5–9), 2026-12-20 (merged source and S6 criteria, synthetic S6 pose recovery and geometry), 2026-12-19 (clean reports in §5 and S6 extraction in §7), 2026-12-18 (S4 comparison in §8), 2026-12-17 (Q9, ADR-055, phone repairs and paired edit report), 2026-12-16 (installation, pilot and the ADR-054 rulings, §§1–11), 2026-12-15 (private phone comparison in §8), 2026-12-14 (Q8, FR-G4 and evidence), 2026-12-12 (the viewer rows of §5 and §6: the owner accepted ADR-033, ADR-049, so S5-A12 reads met; after review: FR-A2's state names the pending `M1.ply_opens`, the §8 annotation says item 3 is not shown for room's `M5.lpips`, and §6's first sentence says milestone runs; after the merges of PR #13 to #17: the §5 heading, the acceptance-reports, own-capture and Repository rows, §6 steps 1 and 5, FR-D4 and the §8 annotation: `M0.check_green` recorded at `f977b87`, and the room and garden reports carry the logged `M2.settle_displacement`; §10: ADR-048 C3 option B built, not run; §10: the CPU check for ADR-048 C3 E sampled 2 of 20 goals, so option B is next; state brought up to the reports and the build: §5 heading and rows for edit, own capture, viewer and the repository, §6 step 5, the §7 State columns, the §8 annotation); 2026-12-11 (§6 step 4 and §10: ADR-044 part C ruled by the owner, ADR-048, accepted; after PR #9: §6 step 1, the acceptance-reports and Repository rows and the CPU-checks row of §9: `M0.check_green` recorded at `9ca062d`; §6 step 4 and §10: ADR-044 part C written up as ADR-047, proposed); 2026-12-10 (after PR #7: §6 step 1, the acceptance-reports and Repository rows and the CPU-checks row of §9: `M0.check_green` recorded at `9b66c11`; after PR #5: §6 steps 1, 3, 4 and 5, the acceptance-reports and Repository rows, the CPU-checks row of §9 and the owner dependencies: PR #5 merged, `M0.check_green` recorded at `91d6b75`, S5-A11 met); 2026-12-09 (§6 step 4: ADR-044 B1 to B4 accepted by ADR-045, part C open); 2026-12-07 (§6 step 4, FR-F3 and the re-localisation row of §9: ADR-041 in place of ADR-039; NFR-2 and the CPU-checks row: ADR-040; §6 step 4: ADR-044 in place of ADR-042); 2026-12-04 (S4 state: §6 step 4, FR-F1 to FR-F3, the re-localisation row of §9)
- **Related:** `docs/00-mundo-analysis.md`, `docs/01-architecture.md`, `docs/03-eval-plan.md` (gates, audited numbers), `docs/04-roadmap-and-risks.md` (milestones, risks), [S1–S8](specs/) including [S6](specs/S6-360-footage.md) and [S6b](specs/S6b-phone-at-scale.md), `memory/DECISIONS.md` (ADR-016, ADR-021, ADR-022, ADR-023 … ADR-028)

## How to read this

Start with [which capture a site needs](#which-capture-does-a-site-need), then check the
[engineering dependencies](#6-roadmap) and [release criteria](#8-definition-of-done).
The [architecture](01-architecture.md) describes the pipeline. [Step specifications](specs/)
detail the requirements. Roles and commercial assumptions are hypotheses for the pilot.

- [The evaluation plan](03-eval-plan.md) governs measured results. A binding gate affects
  acceptance. A logged diagnostic remains visible without deciding the verdict. An ADR
  governs changes to gates. Proposed numerical targets carry `[estimate]` until confirmed.
- Releases are cumulative. Each retains all earlier gates. Physical robot execution would
  require a separate project (§6).

## 1. Problem

A site owner wants to test an actual layout change in simulation. The team needs a world it
can measure, edit and replay. When furniture moves, repeating the entire installation for
each check could cost more than the information is worth. Asking every contributor to learn
a 360° rig would also restrict who can help.

**v1.0 · One measured zone.** The proposed installation is internal. The project owner is
the site owner. The second-room hold leaves the existing living room as the candidate.
After rehearsal, a new 360° walk still needs permission, measured camera height and an
independent taped length. The owner receives a private replay and a map of gaps.

The [room comparison](results/mipnerf360_room.edit-comparison.md) reports 15/20 goals reached
before the edit and 16/20 after, two changed plans and no refusals. The current edit demo misses
locality (37.81 dB against 40 dB `[estimate]`). The critic also gave a negative result on
impossible edits (AUROC 0.573). Neither establishes that a physical route is clear.

**v1.1 · Guided phone pilot.** Invited staff set up a small site by phone or check a change
against a reviewed installation. A reviewer verifies the evidence, requests a retake or
refers the task to an operator. Compare latent planning on edits here (FR-E6).

### Proposed zone definitions

Classify the requested footprint before capture. Count distinct doorways and passages
on the requested routes. Inspect their edges and approaches on a walkthrough.

- **Small site** — At most 50 m² `[estimate]` of floor and at most 2 openings `[estimate]`,
  with both sides and approaches of each visible from offset positions on the normal walk.
- **Complex zone** — Floor area or opening count exceeds its limit, or an obstruction
  hides a required edge or approach so the operator must take another route.

These are pilot routing assumptions. Leave incomplete surveys unclassified. The living
room lacks an independent survey of area, openings and occlusion. Its planning
grid measures usable simulated floor. The complex-zone claim remains untested.

### Evidence behind the choice

- The [Mundo paper](https://arxiv.org/html/2611.37932v1) and [published inference code](https://github.com/Luo-Yihang/Mundo)
  provide a reference for building an editable world from imagery. Our installation and
  maintenance costs need their own test.
- [Niantic Spatial’s Scaniverse guidance](https://www.nianticspatial.com/en/blog/scaniverse)
  suggests mobile scanning for smaller spaces up to 500 m² and 360° cameras for large
  areas (checked 2026-12-16). This is context for the trial. World2 has no validated area limit.
- The [phone trial](runbooks/phone-capture.md) needed four takes to reach the initial
  registration target. Registration alone did not close S4. The pilot must count the work of
  contributors, reviewers and fallback operators, including unsuccessful attempts.

## 2. Goals and non-goals

### Goals

G6 is the first installation outcome. G1–G5 remain v1.0 requirements. G9 tests whether phone capture scales in v1.1. IDs stay stable across revisions.

| # | Release | Goal (outcome) | How we know |
|---|---|---|---|
| G1 | v1.0 | **Retain the flat capture control.** Reproduce a measured world from a team phone recording. | S4 meets M1–M4 with a new scene YAML and no code changes. Keep this evidence separate from S6. |
| G2 | v1.0 | **Numbers that can be trusted.** Each published figure traces to an inspected default run or named exception. | No binding failure or pending verdict remains. Disclose logged findings. The README, results and evaluation plan agree with the reports. |
| G3 | v1.0 | **Compare edits.** Move, remove or add an object in simulation. | S3 produces paired programs, rollouts and renders. Report locality, physical checks and matched A* outcomes (FR-E8). |
| G4 | v1.0 | **The world is shareable.** A person with only a browser can look around the place, replay a rollout and propose an edit. | The viewer loads an exported bundle and holds the frame-rate target on the reference device (S5). |
| G5 | v1.0 | **It stays free and reproducible.** The team can reproduce a scene on the free Kaggle T4. | ≤ 6 GPU-hours per dense or 360° scene `[estimate]`, provisional for S6 until rehearsal. Keep `make check-fast` under 2 minutes and rollouts byte-identical per seed. |
| G6 | v1.0 | **Install one measured zone.** An operator delivers an internal simulation from stitched 360° video. | A registered clip passes S6 including M1–M4, grouped hold-out, masking and an independent scale check. The site owner receives a private revision with replay and gaps. |
| G9 | v1.1 | **Test phone capture.** Assess setup and maintenance by staff. | S6b demonstrates phone-only setup at a second place plus reviewed changes against both capture types. Record the decision under FR-K8, including a negative result. |
| G7 | v2.0 | **A world from a few photos.** A handful of photos gives a simulated world that says what it did not see. | A world from ≤ 8 photos `[estimate]` withheld from each benchmark scene meets the S7 exit: coverage map, unknown floor blocked, quality reported against the dense reference. |
| G8 | v2.0 | **A world from one photo, honestly labelled.** The parts no photo saw are generated once, marked, and never presented as observed. | One photo becomes splat, scene program, rollouts and report on a T4; every Gaussian and object carries its provenance; the structural gates pass (S8). |

### Non-goals

**Out of v1.0, planned for a later release**

| Not in v1.0 | Release | Why it waits |
|---|---|---|
| Guided phone setup, reviewed updates and a second physical place | v1.1 (S6b, FR-F4/F5) | First establish the quality of a private baseline. The S4 engineering trial exercises flat input in v1.0. |
| Reading raw `.insv` directly and learned operator masking | v1.1 (P1) | v1.0 uses the camera maker’s stitched equirectangular MP4 export and a geometric mask with inspection. |
| Worlds from a few photos | v2.0 (S7) | Needs a feed-forward geometry model in place of COLMAP and a splat recipe that holds up with few views. Today a dense capture is required (`docs/04` §4). |
| Worlds from a single image, and filling areas no photo saw | v2.0 (S8) | Needs a generative prior and a way to mark what was generated. It builds on S7 and on the hole measurement in S3. |

**Out of every planned release**

| Not doing | Why |
|---|---|
| Driving a real robot | A potential spinoff project (§6), not a release. It needs hardware, a safety case and its own definition of done. Nothing in §8 depends on it. |
| Diffusion video as the main renderer | The splat is the renderer by design. The Wan2.1 refiner stays optional and gated per scene (ADR-011, ADR-012). The generative step in v2.0 runs once at build time and is baked into the splat; nothing is generated at render time. |
| Articulated objects, object meshes everywhere, learned mass and friction | Boxes are enough for navigation and for the edit demo; each of these is a separate project. |
| One predictor across many scenes | The predictor is trained per scene on that scene's own rollouts. |
| A hosted service, accounts, an open contributor marketplace or a global map | Private, site-authorized tasks and static handoff files suffice to test the two capture paths. |
| Automatic merging of uploads into a live site or physical clearance certification | A reviewer approves each revision for simulation. Missing or generated evidence cannot establish real-world clearance. |
| A head-to-head benchmark against Mundo | The public implementation provides a design reference. A fair comparison would require matched data, tasks and splits. |

## 3. Personas and user stories

In v1.0 the project owner reviews the operator’s internal installation. In v1.1 a reviewer can
assign checks to staff who already visit the site. These roles may be filled by the same
organization. The researcher and simulation engineer set the quality requirements.

| Persona | Who | Needs | Would walk away if |
|---|---|---|---|
| **Scene builder / installation operator** | A trained team member or integrator | A 360° guide, early rejection reasons, a metric reference and a repeatable build | A full visit produces unusable geometry without warning |
| **Site owner / reviewer** | Person responsible for a zone and its approved simulation | Private handoff, observed coverage, change evidence and rollback | An unreviewed upload can replace a working site |
| **Phone contributor** | Invited site staff or a partner, from v1.1 | A scoped task, framing prompts and an actionable retake request | A special camera, a GPU account or code changes are required |
| **Researcher** | Works on embodied AI or world models; wants a persistent, editable test bed with a simulator and a latent planner | Reproducible numbers, honest splits, a documented contract (`scene_program.json`), runs on a free GPU | A headline number turns out to depend on a non-default setting or a leaky split |
| **Simulation engineer** | Uses the world to test navigation or to try layouts | Deterministic rollouts, MJCF export, an edit interface, a physics check after each edit | Edits corrupt the source scene or behave differently on each run |
| **Viewer** | An invited internal collaborator with a private link or folder | Opens in a browser, looks right, can replay and nudge an object | It needs an install, or takes minutes to load |
| **Maintainer** | The owner and the coding agents working in this repository | One definition of done, gates as data, CPU-only tests, docs that match code | "Done" keeps meaning something different in each session |

**v1.0 stories**

- As an **operator**, I want to check a stitched 360° walk locally before spending GPU time,
  so I can correct missing overlap, bad resolution or visible people while still on site.
- As a **site owner**, I want the replay, independent measurement, unknown areas and revision
  together so I can decide which simulations to try and which areas need another pass.
- As a **scene builder**, I want the separate flat recording to use the same reporting rules
  so that I can tell which capture passed.
- As a **researcher**, I want every reported number to name the run, the split and the settings it
  came from, so that I can reproduce it and trust the comparison.
- As a **researcher**, I want a failed gate to stay visibly failed until an ADR accepts it, so that
  the scoreboard never claims more than was measured.
- As a **simulation engineer**, I want to move, remove or add an object with a small edit file and
  get before/after rollouts from one command, so that I can compare layouts.
- As a **simulation engineer**, I want A* to try the same start/goal pairs before and after
  an edit and report goals reached, path changes and refusals (FR-E8).
- As a **simulation engineer**, I want placement and settle checks to flag impossible edits.
  Report the critic score separately so I can see its limitations.
- As a **viewer**, I want to open a folder or link in my browser, look around, play a rollout and
  drag an object, so that I can give feedback without installing anything.
- As a **maintainer**, I want one command that prints pass, fail, pending or exception for every
  gate, so that each session starts from the same picture of what is left.

**Later stories**

- (v1.1) As a **researcher**, I want A* and latent planning compared on the edited world
  with the original predictor frozen (FR-E6).
- (v1.1) As a **phone contributor**, I want to record a small site without waiting for an
  operator or a 360° camera and receive a specific instruction if my walk is unusable.
- (v1.1) As a **phone contributor**, I want to check one changed area against a known reference
  without remapping the building.
- (v1.1) As a **reviewer**, I want to see the prior state, evidence and uncertainty side by side,
  send back a task or revert a revision, and know how many visits we actually saved.
- (v2.0) As a **scene builder**, I want a world from the few photos I have of a place I cannot
  revisit, so that a missing capture does not end the project.
- (v2.0) As a **researcher** or **simulation engineer**, I want every part of a world labelled as
  observed or generated, so that an invented wall is never mistaken for a measured one.
- (v2.0) As a **viewer**, I want to switch on a view that shows which parts were generated, so that
  I know what I am looking at.

## 4. Scope by release

### Which capture does a site need?

| Site request | Start with | What the site owner receives | When to escalate |
|---|---|---|---|
| Install one measured zone internally | Trained 360° operator, overlapping walk | Reviewed site revision, private replay, coverage map and unresolved openings | Recheck uncertain scale before handoff. Repeat missed areas or narrow the approved extent for coverage gaps. |
| Start a [small site](#proposed-zone-definitions) in the pilot | Guided dense phone walk by authorized staff | The same installation record, without an initial 360° visit | Call an operator if staff cannot cover the required viewpoints or verify scale. |
| Recheck one opening or object | Targeted phone clip tied to the last approved revision | A reviewed observation, change proposal or specific recapture request | Escalate conflicting, ambiguous or widespread changes to a new survey. |

**Later commercial work.** A customer installation requires a paid contract and a licence
check on every model and dataset used before work begins (ADR-027/028). Pricing remains a
hypothesis. Test a baseline review priced per zone, with the operator visit
quoted separately. For small sites, test remote setup. For recurring work, test a reviewed
update per site. Track time, corrections and actual visits before setting prices. A raw
upload has no independent acceptance value.

### Proposed releases

| Release | Theme | In | Out (moves to) |
|---|---|---|---|
| **v1.0** | One measured zone | Internal stitched 360° installation (S6), S1–S5, separate S4 flat control, A* before/after an edit (FR-E8) and private replay. | Staff capture, cross-site checks, latent planning on edits and direct raw import (v1.1). |
| **v1.1** | Guided phone pilot | Phone-only setup at a second place, reviewed checks, paired comparison and pilot decision (S6b). Check scale across places, measure latent planning on edits and resolve carried P1 work. | Sparse or generated input (v2.0). Open crowdsourcing remains outside scope. |
| **v2.0** | Less capture | Worlds from a few photos (S7); worlds from one photo, completion of areas no photo saw, and provenance on everything generated (S8). | — |

Out of every release: the second non-goals table in §2; real-robot execution (potential spinoff,
§6); the retrospective list (§6); public hosting of an own-place world, which the owner has not
granted (ADR-025). No release is a public release, and no licence is chosen, until an ADR changes
that (ADR-026). Re-training the predictor after an edit is not scheduled.

## 5. Where the product stands (2026-12-29)

The [stored reports](results/) for Room, Garden and SimRoom use clean commit
`d71781d61a6c`. The `living_room` entry preserves the 4 December first run at
`3f2153a`. The later private comparison is separate (§8).

| Capability | Audited evidence | State |
|---|---|---|
| Acceptance reports | Binding gates: Room 25 pass, 2 exceptions. Garden 23 pass, 1 exception. SimRoom 4 pass, 1 exception. The three original PLYs and the [SimRoom silhouette comparison](results/simroom.md#direct-silhouette-review) are attested. | No binding gate is pending or failing. Logged findings stay listed in each report. |
| Reconstruction quality | room 31.87 dB / 0.937, garden 25.08 dB / 0.802 (gate 24 / 0.80) | met |
| Camera poses from COLMAP | 52/52 views, 0.98 mm / 0.017° median on the textured reference | met |
| Reconstruction resume | Room 0.1535 dB independent and 0.0746 dB shared. Garden 0.05946 dB independent and 0.03992 dB shared. Limit 0.10 dB. | Room uses the ADR-023 exception. Garden passes directly. |
| Scene program | SimRoom recovered 8/8 objects with the correct classes (gate 80%). Mask IoU 0.53 Room, 0.58 Garden (gate 0.5). | met |
| Object names | room 23 names (name_objects v7, step-2 run, size prior on); the spot check ≈ 21 right was made on the 24 names of v3; garden 28 names, ≈ 15 right | gate (≥ 6 names) met; precision uneven |
| Rollouts | 1,000 × 64 frames in 1.587 GPU-hours on room and 1.40491 on Garden. Limit 4 GPU-hours per scene. | met |
| Depth alignment | default smoothing: 8/20 views pass at 0.03 m spacing, worst 2.36 cm; committed dense profile (`eps2d=0.05`): 20/20, worst 1.745 cm, run v1 of `world2-synthetic-dense-alignment-simroom` at 70f0b10 with no override | `exception` (ADR-024, dense-profile) on the reference scene simroom; the default result fails and stays beside it |
| Latent predictor | 35.01 % better than copy-last at h=4 (gate 30 %); pose 6.52 cm (gate 30 cm) | met (room, rollout split) |
| Planning | room 20/20 vs executed A* 16/20; garden 20/20 vs 19/20 without re-localisation | met; garden M4 gates read split `legacy` in its report |
| Critic | AUROC 0.8578 on 30 unseen rollouts (gate 0.8); wrong-action 0.5844 | met; weak on wrong actions |
| Blocked-motion detection | closed-loop AUROC 0.237, recall 0/5 (`docs/runbooks/scene-reliability.md`); the register's logged gate `M4.blocked_auroc` reads the offline 0.9614 on room (pass) and is `pending` on garden (no blocked head) | **fails closed-loop** (outside the register; logged, not binding, ADR-013); subject of S2 |
| Refiner (optional) | LPIPS 0.364 vs 0.792 on 30 held-out clips | met on room; not run on garden |
| Shared capture registry | 22 captures registered, `verify --full` clean (ADR-020) | done |
| Object edit (S3) | room demo `-s3demo-v2` (move 26, remove 18), four logged gates: `S3.source_unchanged`, `S3.settle_penetration` (0.000106 m) and `S3.determinism` pass, `S3.locality_psnr` fails (37.81 dB against 40 dB `[estimate]`); critic on impossible edits AUROC 0.573 (interval 0.454–0.684, 23 valid pairs; `docs/03` §4.7) | built, on `main` since PR #3 (2026-11-23), not accepted; the locality gate fails and the critic result is negative |
| Own-place capture (S4) | `living_room` (the owner's clip of 2026-12-03): 16 pass · 1 fail · 6 pending · 1 exception · 9 not in scope; the binding `M4.planning` reads 0.0 from zero episodes (20 of 20 requested goals skipped); logged: `S4.registered_frac` 0.926 pass, `S4.real_reloc_position` 0.2242 m fail, `S4.gpu_hours` 2.254 of 6 pass | built, on `main` since PR #5 (2026-12-10), not accepted; report **`fail`**. ADR-048 (accepted 2026-12-11) rules ADR-044 part C; its build is on `main` since PR #13 and #16 (2026-12-12). The stored `living_room` report is unchanged and has no `M2.settle_displacement` row; ADR-048 accepts neither S4 nor a threshold |
| Browser viewer (S5) | All twelve criteria have evidence. The [S5-A10 run](results/viewer.md) on the owner’s M1 Pro Mac and Chrome 158 met the targets on 2026-12-14. | built, formal acceptance open |
| 360 footage input | [Synthetic extraction](specs/S6-360-footage.md#63-cutting-views) produced 12 calibrated views per panorama. [T4 tests](results/s6-sprint2.md) verified a disjoint 105/15 split and masks. The [CPU rehearsal](results/s6-sprint3.md) solved 96 views at eight positions and measured a withheld metre as 1.000064 m. | [9 of 14 checked](specs/S6-360-footage.md#7-acceptance-criteria) (A1–A8, A13). A9–A12 and A14 need field evidence. |
| Guided phone setup and updates | A flat capture guide and CPU pre-flight exist. No approved revisions, cross-device checks or measured contributor pilot exist. | S6b unbuilt (v1.1) |
| Few-view and single-image input | `capture/vggt.py` is a stub that raises `NotImplementedError` (ADR-006); no completion step, no provenance field | not built (v2.0) |
| Repository | Local checks on `d71781d61a6c` (2,466 passed, 6 deselected), `make e2e-cpu` and [CI run 52474304076](https://github.com/shengvic/world2/actions/runs/52474304076) for Python 3.11, Python 3.13 and the viewer. | passed on the reported revision |

## 6. Roadmap

The historical milestone runs used about 21 of 35 planned GPU-hours ([roadmap §1](04-roadmap-and-risks.md#1-milestones)).
The owner approved steps 1–5 on 2026-11-09. ADR-052 keeps those engineering steps and their
IDs. Under the accepted allocation (ADR-054), S6 installs one measured zone internally for
the project owner. The zone is the existing living room.
Commercial installs require the [contract and licence checks](#which-capture-does-a-site-need) in §4.

| Step | Release | Outcome | Spec | State | Exit (short form; the spec is binding) | Needs | GPU-h `[estimate]` |
|---|---|---|---|---|---|---|---|
| 1 | v1.0 | Audited baseline | `docs/specs/S1-audited-baseline.md` | Built 2026-11-16. S1-A10 verified at `d71781d61a6c`. S1-A11 met on 2026-12-29. The owner has not accepted the step. | acceptance report generated; the two failing gates shown as exceptions under ADR-023 and ADR-024, the second after one passing run from the committed dense profile; README and results pages regenerated; work committed, CI green | maintainer and owner review the [closure plan](04-roadmap-and-risks.md#what-happens-next) | 0–0.5 |
| 2 | v1.0 | Scene reliability | `docs/specs/S2-blocked-motion.md` | naming and re-localisation audited; blocked motion open | detection meets its thresholds on untouched episodes, **or** the head is retired by ADR after a bounded attempt | step 1 | ≤ 4 |
| 3 | v1.0 | Object-edit demo | `docs/specs/S3-object-edit.md` | built 2026-11-18, on `main` since PR #3 (2026-11-23), not accepted (the four S3 gates are logged; room demo `-s3demo-v2`: `S3.locality_psnr` fails at 37.81 dB, the critic on impossible edits is negative at AUROC 0.573 over 23 valid pairs); ADR-029 … ADR-031 proposed, amendments (m)–(p) await the owner | edit a copy, measure locality, physics and critic, [paired A* outcomes](results/mipnerf360_room.edit-comparison.md) reported (FR-E8) | step 1 | ≤ 2 |
| 4 | v1.0 | Flat phone control | `docs/specs/S4-phone-capture.md` | built and reviewed 2026-12-04, on `main` since PR #5 (`91d6b75`, merged by the owner 2026-12-10), not accepted: the owner's clip (two landscape clips, recorded 2026-12-03) ran capture to eval as `living_room`; acceptance `fail` (16 pass, 1 fail, 6 pending, 1 exception, 9 not in scope): the binding `M4.planning` reads 0.0 from zero episodes (20 of 20 requested goals skipped), and the logged `S4.real_reloc_position` fails at 0.2242 m. ADR-041 (accepted 2026-12-07) is the measurement record and accepts neither S4 nor a threshold; ADR-044 (in place of ADR-042) holds the contract changes: the owner accepted its B1 to B4 on 2026-12-09 (ADR-045), which accepts neither S4 nor a threshold, and its part C was ruled by the owner on 2026-12-11 (ADR-048, accepted, on ADR-047's write-up), which also accepts neither S4 nor a threshold and keeps every S4 gate logged; since ADR-045 the logged `S4.gpu_hours` is judged only on a complete sum. Since ADR-043 (2026-12-07) a zero-episode evaluation is not a measurement: a report made again from this evidence would read `M4.planning` `pending`; the stored report is kept | one team capture passes M1–M4 with only a new scene YAML; real-photo re-localisation measured | the owner's clip, recorded to the guide (S4 §5) | ≤ 6 |
| 5 | v1.0 | Browser viewer | `docs/specs/S5-browser-viewer.md` | built 2026-11-17, on `main` since PR #3 (2026-11-23), not accepted (S5-A1 … A9 met, A12 met since 2026-12-12, A10 met on 2026-12-14, A11 met on `main` at `91d6b75`, 2026-12-10); ADR-032 proposed, ADR-033 accepted by the owner on 2026-12-12 (ADR-049); the CI viewer job is on `main` and green (run 48950746406), and no owner review of it is recorded | bundle export; view, replay, move-edit export; frame-rate target met | step 3 (edit file format) | 0 |
| 6 | v1.0 | One measured zone | [S6](specs/S6-360-footage.md) | 9/14 checked (A1–A8 and A13). A9 requires a registered capture rehearsal. A10–A12 and A14 cover the run, measurements, report and private handoff. | registered 360° walk passes M1–M4 with panorama splits, operator masking, independent scale and private site handoff | S4 capture checks, S5 replay and Q11 (registered export, permission, height, withheld length and opening references with tolerances) | ≤ 6 `[estimate]` provisional until rehearsal |
| 6b | v1.1 | Guided phone pilot | [S6b](specs/S6b-phone-at-scale.md) | proposed, unbuilt | staff create a second site and resolve checks against both baseline types with review, fallback, rollback and a recorded pilot decision | S4 checks, S6 revision record, approved pilot (§11 Q17) | ≤ 6 per dense build, track all attempts |
| 7 | v2.0 | Few-view worlds | `docs/specs/S7-few-view-worlds.md` | pose stub only (`capture/vggt.py`) | a world from ≤ 8 photos `[estimate]` withheld from each benchmark scene; coverage map; unknown floor blocked; quality reported against the dense reference; backend chosen by a T4 probe | steps 1 and 4; owner: §11 Q12, Q14 | ≤ 8 |
| 8 | v2.0 | Single-image worlds and completion | `docs/specs/S8-single-image-worlds.md` | not started | a world from one photo runs end to end on a T4; provenance on every Gaussian and object; structural gates pass; generated fraction reported; probe go/no-go by ADR | step 7; step 3 (hole measurement); owner: §11 Q13, Q14 | ≤ 12 |

### Sequencing and scope

- S1 audits evidence. S2 stays bounded. S3 provides edit controls and the A*
  comparison. The owner recorded the independent S4 trial on 2026-12-03. S5 supplies replay.
- Rehearse S6 on an authorized registered export before requesting a new walk. A small,
  separately authorized comparison may challenge the capture choice before the full S6 run.
  A new walk needs permission, measured camera height and an independent length.
- On [f1214](runbooks/living-room-verification.md#8-learning-planning-and-re-localisation-on-the-candidate),
  free floor after inflation was 0.15 m² at the default 0.1 cut and 14.16 m² with C3 B
  (0.005). Keeping S4 therefore probably relies on C3 B, which ADR-054 accepts as
  an exception for v1.0 living-room results (§8).
- Keep the second room and viewer variants on hold pending the independent check of
  original v3 object 20 (date: owner to set) and an explicit decision to lift the hold.
  S6b owns the full same-zone comparison and phone-only setup at a different place.
  A targeted check needs a reviewed baseline of either kind.
- Releases exit in order (§8). The first S8 experiment (filling a hole after an edit) depends
  only on S3. It cannot supply missing evidence for S6 or S6b.

No deadline is set (§11 Q6). The original estimates in working sessions were one for S1, two
to three each for S2 and S3, two plus capture for S4, three to four each for S5 and S6, four
to six for S7 and six to ten for S8. Re-estimate S6 after rehearsal and S6b after defining
the pilot. The original S6 estimate excluded site handoff.

### Potential spinoff: real-robot execution

Not a release. It has no step, no gate and no place in §8. It is written down so that the idea is
not lost and so that the main line does not close the door on it.

- **What it would be.** Use the world of a place as the test bed and the map for a real robot in
  that same place: plan in the world, execute on hardware, compare the two. It comes from the
  "Real robot policies" line in `docs/04` §4.
- **Why it is outside.** It needs hardware and a safety case. Its users and its definition of done
  differ from this product's. Its schedule depends on things this project does not control.
- **What the main line keeps stable for it.** `scene_program.json` v1 and the MJCF export, metric
  scale (FR-F4), real-photo re-localisation (FR-F3), the occupancy grid and A*, the planner's
  action DSL, `cameras.json`, and deterministic rollouts. Each of these is a requirement for its
  own sake. **No requirement in this PRD may be justified by the spinoff alone.**
- **Before it could start.** v1.0 is done; one own-place scene has passed its scale check;
  real-photo re-localisation has been measured on that scene; hardware and a person who owns
  safety have been named.
- **One rule it would inherit.** A robot acts only on observed geometry. A world, or a region of a
  world, whose provenance is `generated` (S8) is never a basis for real motion.
- **How it would be run.** Under its own PRD and its own definition of done. Starting it is the
  owner's decision (§11 Q15).

### Retrospective: tuning after a release

Not a release and not a step. It is the list of tuning work that refines results a release has
already published. An item is taken up after that release ships (owner decision 2026-11-14,
ADR-024).

- **An item adds no capability.** It makes a released result better, or it removes an exception.
- **It is outside every definition of done (§8).** No release waits for it.
- **A published number is never edited in place.** A retrospective result is a new dated run. It
  is shown beside the released one, with its source and config hash.
- **An item enters a release only by ADR.** If it lets a gate pass on defaults, a superseding ADR
  retires the exception.

| ID | Item | Refines | How it is judged | State |
|---|---|---|---|---|
| RT-1 | **Per-asset projection smoothing.** In one image, proxy objects made from meshes are rendered with 0.05-pixel smoothing and trained splats with 0.3 (S1 §6.2 option b). | The M3 depth exception (ADR-024). The rollout frames of released scenes. Through those frames, the refiner's conditioning video, where a scene has a refiner. | SimRoom depth alignment on the default profile: 20/20 views under 2 cm. Held-out PSNR and SSIM of each real scene unchanged within 0.1 dB `[estimate]`. Rollouts still byte-identical per seed. Where a scene has a refiner: LPIPS before and after on the same held-out clips. A refiner trained on frames rendered the old way may need its LoRA re-trained first; the report says which was done. | not started; earliest after v1.0 |

## 7. Requirements

**P0** is required for the named release. **P1** can slip to the next release. **P2** is
unscheduled and the design must leave it possible. Only an ADR can move a requirement
between releases. The state column cites the evidence available for each row. F1–F3
retain the first phone run of 2026-12-04. Groups H and K reflect the 2026-12-16 proposal.
A measured criterion alone cannot establish release acceptance.

### A. Build a world from a capture

| ID | Requirement | Rel | Pri | Acceptance criterion | State |
|---|---|---|---|---|---|
| FR-A1 | For flat input, accept a folder of photos or one ordinary `.mp4` (by path or by registry capture ID) and produce frames and `cameras.json` without benchmark poses. | v1.0 | P0 | Given a capture that follows the guide, when `capture` runs with only a new scene YAML, then ≥ 90 % `[estimate]` of the ingested frames are registered in one model and the manifest records the capture ID, hash and registered fraction. Below the threshold the stage fails and says why. | run on `living_room` (S4, 2026-12-04) with a new scene YAML only: `S4.registered_frac` 0.926 passes (logged); the capture stage measures lens distortion and undistorts the frames (S4 §6.3) |
| FR-A2 | Reconstruct a Gaussian splat of the place. | v1.0 | P0 | PSNR ≥ 24 dB and SSIM ≥ 0.80 on held-out views; `splats.ply` opens in SuperSplat. | PSNR and SSIM met on room and garden, and on `living_room` (27.63 dB / 0.930); the owner approved the three original PLY files on 2026-12-14 (ADR-051). The f1214 and 17 December PLY files remain pending. |
| FR-A3 | A killed reconstruction resumes to the same result. | v1.0 | P0 | Same final step count, PSNR within 0.1 dB. | Room `exception` under ADR-023 (0.0746 dB shared prefix, 0.1535 dB default). [Garden passed](results/mipnerf360_garden.verification.md#restart) at step 7,000 with gaps of 0.03992 and 0.05946 dB respectively. Stored `living_room` pending. The separate f1214 run matched steps but missed at 0.33380 dB. [T4 repair](results/living_room.repair.md#full-t4-verification) matched steps and had zero gap. |
| FR-A4 | Produce `scene_program.json` v1 (objects, planes, names) and MJCF that loads and settles. | v1.0 | P0 | SimRoom: ≥ 80 % of objects at 3D IoU ≥ 0.5 with the right class. Real scene: ≥ 6 named objects and median proxy-vs-mask IoU ≥ 0.5. | Met on original reports. The f1214 median missed at 0.49436. The [repaired proxy](results/living_room.repair.md) reached 0.53420. Naming was outside this check. |
| FR-A5 | Object names are mostly right. | v1.1 | P1 | ≥ 70 % `[estimate]` correct on a fixed-ID spot check of at least 20 named objects per scene. | room ≈ 21/24; garden ≈ 15/28 |
| FR-A6 | Superseded. Group H covers 360° installation, K covers guided phone capture and I covers sparse input. | — | — | — | — |

### B. Simulate and render

| ID | Requirement | Rel | Pri | Acceptance criterion | State |
|---|---|---|---|---|---|
| FR-B1 | Rollouts are deterministic and physically sane. | v1.0 | P0 | Same seed and program hash → byte-identical `rollout.npz`; penetration ≤ 2 cm after a 2 s settle. | met |
| FR-B2 | One call renders aligned rgb, depth, proxy and segmentation. | v1.0 | P0 | Depth median absolute difference < 2 cm against the simulator on SimRoom. | `exception` (ADR-024, dense profile: 1.745 cm, 20/20 views); the default 2.362 cm fails as written and is shown beside it |
| FR-B3 | Rollout generation is fast enough to train on. | v1.0 | P0 | 1,000 rollouts × 64 frames within 4 GPU-hours. | Room passed in 1.587 GPU-hours and [Garden](results/mipnerf360_garden.verification.md#throughput) in 1.40491. |
| FR-B4 | Optional refiner for photoreal video. | v1.0 | P1 | Probe < 14 GB and < 8 s/step; LPIPS(refined) < LPIPS(proxy) on held-out clips. | met on room |

### C. Predict, plan and judge

| ID | Requirement | Rel | Pri | Acceptance criterion | State |
|---|---|---|---|---|---|
| FR-C1 | The latent predictor beats a copy-last baseline. | v1.0 | P0 | ≥ 30 % lower error at h=4 on rollouts never used in training. | met on room (35.01 %) |
| FR-C2 | The pose head tracks the robot. | v1.0 | P0 | < 0.3 m at the planning horizon. | met (6.52 cm) |
| FR-C3 | The planner reaches goals without reading the simulator's pose. | v1.0 | P0 | ≥ 50 % of 20 goals within 0.5 m, dead-reckoned, with executed A* reported beside it. Target ≥ 90 % on every scene `[estimate]`. | met on room (20/20); garden 20/20 on legacy weights; `living_room` `fail` in its stored report (0.0 from zero episodes; under ADR-043 a report made again reads `pending`, not measurable) |
| FR-C4 | The critic separates real from corrupted clips. | v1.0 | P0 | AUROC ≥ 0.8 on unseen rollouts. | met (0.8578) |
| FR-C5 | The position estimate does not count motion the world refused. | v1.0 | P0 | Detection meets the S2 thresholds on untouched episodes, or the head is retired by ADR and re-localisation carries the estimate. | S2 built, on `main` since PR #3, not accepted: the room evaluation ended with the exit `open` (probe pooled recall 0.2741, precision 0.0851), so the head is neither kept nor retired; `M4.blocked_motion` reads `pending` on room; ADR-035 proposed. Documented exception accepted for v1.0, default kept (ADR-054) |
| FR-C6 | Garden numbers come from a clean rollout split. | v1.1 | P1 | Garden retrained with rollout-disjoint splits, or its numbers stay labelled "legacy split" wherever they appear. | legacy weights |

### D. Evidence and reporting

| ID | Requirement | Rel | Pri | Acceptance criterion | State |
|---|---|---|---|---|---|
| FR-D1 | One acceptance report per scene. | v1.0 | P0 | Each gate has a value, threshold, evidence file and hash, and one of `pass`, `fail`, `pending`, `exception`. Missing evidence is `pending`, never `pass`. Exit code is non-zero unless every applicable binding gate is `pass` or `exception`. | built (S1): one report per scene under `docs/results/` for room, garden, simroom and `living_room` |
| FR-D2 | Public numbers are generated, not typed. | v1.0 | P0 | The README scoreboard and results pages are produced from the same run as the acceptance report and say the same thing. | built (S1): the README scoreboard and the results-page gate blocks are generated from the reports, and `make docs-check` fails on a stale block |
| FR-D3 | Learned-model numbers use honest splits. | v1.0 | P0 | Train and evaluation rollouts are disjoint and the split identity is in the manifest. | room done; garden legacy |
| FR-D4 | The repository is in a checked, committed state. | v1.0 | P0 | `make check` and `make e2e-cpu` green on a committed revision; CI green on Python 3.11 and 3.13. | passed on `d71781d61a6c` with [CI run 52474304076](https://github.com/shengvic/world2/actions/runs/52474304076) and local checks |

### E. Edit the world (S3)

| ID | Requirement | Rel | Pri | Acceptance criterion | State |
|---|---|---|---|---|---|
| FR-E1 | Move, remove and add objects through an edit file. | v1.0 | P0 | The edit applies to a copy; the source program and splat are byte-identical afterwards; object IDs stay stable. | built (S3); room demo: `S3.source_unchanged` passes (logged) |
| FR-E2 | One command shows the result. | v1.0 | P0 | Before/after programs, rollouts, renders, a side-by-side video and `metrics.json` from a single reproducible command. | built (`world2 edit`); room demo `-s3demo-v2` ran on a T4 |
| FR-E3 | Edits are local and honest. | v1.0 | P0 | Pixels outside the object's before and after footprints match the original at ≥ 40 dB PSNR `[estimate]`; never-seen area exposed by the edit is measured and reported. | room demo: 37.81 dB at the worst view, `S3.locality_psnr` fails (logged); hole fraction 0.00012 reported. [View 8 inspected](results/mipnerf360_room.edit-comparison.md#worst-view-fr-e3). ADR-054 D6 covers this demo only. |
| FR-E4 | The edited world obeys physics. | v1.0 | P0 | Settles with penetration ≤ 2 cm; the edited rollout is deterministic. | room demo: 0.000106 m, `S3.settle_penetration` and `S3.determinism` pass (logged) |
| FR-E5 | Measure whether the critic notices an impossible edit. | v1.0 | P0 measure, P1 threshold | Report AUROC for impossible versus possible edits over ≥ 20 pairs. Proposed target ≥ 0.70 `[estimate]`. | Negative result of 0.573 (interval 0.454–0.684) over 23 valid room pairs. See [§10](#10-risks-and-dependencies). |
| FR-E6 | Measure latent planning after an edit. | v1.1 | P0 | Compare A* with the latent planner on the edited scene using the frozen original predictor. | not built |
| FR-E7 | Articulated edits (drawers, doors). The fill of never-seen areas this row used to carry is now FR-J2. | — | P2 | — | — |
| FR-E8 | Compare A* before and after an edit. | v1.0 | P0 report | Run the same start/goal pairs on the original and edited worlds. Report goals reached, path changes and refusals with reasons (S3-R13, S3-A13). No pass threshold or new gate. | [Door-width study](results/door-width.md) followed by the [room report](results/mipnerf360_room.edit-comparison.md), 2026-12-17. 15/20 → 16/20, two plans changed, no refusals. |

### F. Flat capture control and cross-site checks (S4)

| ID | Requirement | Rel | Pri | Acceptance criterion | State |
|---|---|---|---|---|---|
| FR-F1 | A team flat capture runs end to end independently of S6. | v1.0 | P0 | Capture → report with only a new scene YAML; the M1–M4 real-scene gates pass. | run 2026-12-04 on `living_room` with a new scene YAML only; acceptance `fail`: `M4.planning` reads 0.0 from zero episodes (20 of 20 requested goals skipped) |
| FR-F2 | Bad captures are rejected early. | v1.0 | P0 | A CPU pre-flight check gives pass, warn or fail with a reason in under 2 minutes `[estimate]`, before any GPU stage. | built (`world2 capture-check`); 40 s to 209 s on the owner's four recordings, at most 52 s a clip |
| FR-F3 | The splat matches the real camera, not only its own renders. | v1.0 | P0 | Held-out real frames re-localise against the splat within 10 cm and 5° median `[estimate]`. | measured on `living_room`: 0.2242 m and 3.299° median; position fails, and the rendered control misses it too, so the miss cannot be put on the photos alone (ADR-041) |
| FR-F4 | Check metric scale across places. | v1.1 | P0 | Verify one independent length per own-place scene within 10 % `[estimate]` using S4 §6.6. FR-H9 already requires this for the v1.0 installation. | not measured |
| FR-F5 | Demonstrate a different physical place. | v1.1 | P0 | An invited contributor sets up a second place by phone alone under the real-scene gates. A different camera, file or visit at the same place does not count. | not run |

### G. Share the world (S5)

| ID | Requirement | Rel | Pri | Acceptance criterion | State |
|---|---|---|---|---|---|
| FR-G1 | Export a viewer bundle from existing artifacts. | v1.0 | P0 | Static files only; the bundle names the program hash it was built from. | built (S5); S5-A1 … A3 met |
| FR-G2 | View and replay in a browser. | v1.0 | P0 | The viewer shows the splat with object boxes and names and replays a recorded rollout in step with the recorded poses. | built (S5); S5-A4, A5, A7 and A9 met |
| FR-G3 | Propose an edit from the browser. | v1.0 | P0 | Moving an object exports an edit file in the S3 format; the bundle is never modified. | built (S5); S5-A6 and A8 met |
| FR-G4 | It is fast enough to use. | v1.0 | P0 | ≥ 30 frames/s at 1280 × 720 on the reference device and first frame within 10 s on a local network `[estimate]`. | S5-A10 measured 59.88 fps median and 2.852 s to first frame on the local server. |
| FR-G5 | Public hosting; remove and add in the browser; robot rendered as a splat. Public hosting is of a benchmark scene only and needs an ADR that supersedes ADR-026 first; an own-place world is not hosted publicly (ADR-025). | v1.1 | P1 | — | — |

### H. Managed 360° installation (S6, v1.0)

[S6 §7](specs/S6-360-footage.md#7-acceptance-criteria) records nine checked criteria.
The synthetic checks cover A1–A8 and A13. A9, A10, A11, A12 and A14 remain open.
The synthetic scale controls exercise part of A11. Field measurements are still required.

| ID | Requirement | Rel | Pri | Acceptance criterion | State |
|---|---|---|---|---|---|
| FR-H1 | Accept stitched equirectangular MP4 by path or registry ID. | v1.0 | P0 | Confirm the projection, emit pinhole frames and unchanged `cameras.json` plus panorama groups. Refuse a contradictory projection. | A1 and A3 passed on synthetic clips. Flat capture stayed unchanged (A8). |
| FR-H2 | Cut pinhole views from each panorama with exactly known intrinsics. | v1.0 | P0 | On a synthetic panorama of SimRoom, each cut view matches the directly rendered view at ≥ 35 dB PSNR `[estimate]`. Views carry pinhole intrinsics with zero distortion. | A2 passed on [12/12 synthetic views at 45.12–47.67 dB](specs/S6-360-footage.md#63-cutting-views). |
| FR-H3 | Views cut from one panorama are posed together. | v1.0 | P0 | Under the rig constraint the views of a panorama share one centre exactly. Under the fallback the spread of their centres is reported and ≤ 2 cm median `[estimate]`. | A4 passed. [96 synthetic views](results/s6-sprint3.md) shared eight rig centres. Field registration and any fallback spread remain open. |
| FR-H4 | Hold out whole panoramas. | v1.0 | P0 | Split by source frame identity. Any missing group or overlap between training and held-out views fails validation. Record the split in the manifest. | A5 passed. [105 training and 15 validation panoramas](results/s6-sprint2.md) shared no source. A13 counts original samples. |
| FR-H5 | Keep the operator and stick out of the world. | v1.0 | P0 | Exclude masked pixels from features, training, segmentation and scoring. Report coverage loss and inspect the output. Defer learned masking to v1.1 P1. | A6 passed with [synthetic T4 masking](results/s6-sprint2.md). The installed scene still needs a visual check. |
| FR-H6 | Run a registered 360° walk through the full pipeline. | v1.0 | P0 | A new scene YAML suffices. M1–M4 pass on real data, ≥ 90 % `[estimate]` of sampled panoramas register in one model and the chain uses ≤ 6 GPU-hours `[estimate]`, provisional until rehearsal (§9). | A13 passed on 108/120 and 107/120 boundary cases. A9 awaits Q11. The real chain and its report (A10 and A12) remain open. |
| FR-H7 | Check the 360° walk before GPU work. | v1.0 | P0 | Name the projection and effective view resolution. Reject inadequate resolution or rotation without translation and explain the retake. | A7 and the A13 motion controls passed on [synthetic walks and turns](results/s6-sprint3.md). Field preflight awaits Q11. |
| FR-H8 | Read raw `.insv` directly. | v1.1 | P1 | The two fisheye images become pinhole views without a stitched export `[verify]`. | not built |
| FR-H9 | Hand over a measured, private installation. | v1.0 | P0 | Check a held-out taped length within 10 % `[estimate]` from distinct translated centres, independent of camera height. For simulated clearance, check each opening against tape and withhold uncertain claims. The proposed absolute width error ≤ 2 cm `[estimate]` has no derivation yet ([S6 §6.8](specs/S6-360-footage.md#68-the-run-and-its-gates)). Trace source, zone, program hash, replay and coverage gaps to one reviewed revision. | Synthetic controls exercised scale and openings. Real tape checks (A11) and private handoff (A14) remain open. |

### I. Few-view worlds (S7, v2.0)

| ID | Requirement | Rel | Pri | Acceptance criterion | State |
|---|---|---|---|---|---|
| FR-I1 | Accept 2–12 photos `[estimate]` with no dense capture. | v2.0 | P0 | With `pose_source: feedforward` the capture stage gives frames, `cameras.json` and an initial point cloud. Pose error is reported after similarity alignment to the dense COLMAP reference. | stub (`capture/vggt.py`) |
| FR-I2 | A splat that holds up from few views. | v2.0 | P0 | PSNR, SSIM and LPIPS on held-out real views, overall and inside the observed region. It beats the dense-recipe trainer run on the same few views. | not built |
| FR-I3 | The world says what it did not see. | v2.0 | P0 | View counts per Gaussian and per floor cell; one "observed fraction" in the manifest and the report. | dense coverage controls exist (ADR-048). S7 observation counts remain unbuilt |
| FR-I4 | Unknown floor is not free floor. | v2.0 | P0 | Cells under the coverage threshold are blocked in the occupancy grid; no planned route crosses one; a CPU test proves it. | not built |
| FR-I5 | The world still passes the structural scene gates. | v2.0 | P0 | MJCF loads and settles; rollouts are deterministic; penetration within the limit; proxy-vs-mask IoU ≥ 0.5 on the input views. Object recall against the dense scene program is reported. | not built |
| FR-I6 | Quality is measured on a view-count ladder. | v2.0 | P0 | 3 / 6 / 12 / 24 views `[estimate]`: reconstruction at every rung, the full chain at one rung per scene. The product metric is "views needed for a usable world". | not built |
| FR-I7 | Metric scale from one declared number. | v2.0 | P0 | Camera height or one known length sets the scale; without it the world is labelled unscaled and the scale gate is `pending`. Within 10 % `[estimate]` of the dense reference. | not built |
| FR-I8 | The geometry backend is chosen by a probe. | v2.0 | P0 | A T4 probe (peak under 14 GB, within a time budget `[estimate]`) gives go or no-go, recorded by ADR. The model's licence is recorded in the manifest. | not built |
| FR-I9 | Free space agrees with the dense world. | v2.0 | P0 report; threshold by ADR | IoU of free floor cells against the dense scene's grid, reported. | not built |
| FR-I10 | Few-view from the team's own photos. | v2.0 | P1 | The same run on photos the team took, not on views withheld from a benchmark. | — |

### J. Single-image worlds and completion (S8, v2.0)

| ID | Requirement | Rel | Pri | Acceptance criterion | State |
|---|---|---|---|---|---|
| FR-J1 | Provenance on everything. | v2.0 | P0 | Every Gaussian is `observed` or `generated`; every object carries an observed fraction. Both are stored in the splat artifact and the scene program (schema version bump, with tests and docs). A dense-capture world is 100 % observed and still loads. | no such field today |
| FR-J2 | Fill the area an edit exposes (was FR-E7, S3-R12). | v2.0 | P0 | The fill is marked `generated`; pixels outside the hole match the unfilled render at ≥ 40 dB `[estimate]`; `hole_fraction` is reported before and after. | not built; S3 measures the hole |
| FR-J3 | Complete the unobserved regions of a few-view world. | v2.0 | P0 | Unknown-floor blocking is lifted only where generated geometry gives a floor and obstacles; the generated fraction is reported; a plan that crosses a generated region is flagged in the report. | not built |
| FR-J4 | A world from one photo. | v2.0 | P0 | One photo and one declared scale number become splat, scene program, rollouts and report on a T4 with no code change; the structural gates pass. | not built |
| FR-J5 | Generate once, then freeze. | v2.0 | P0 | Generation is seeded; the completed splat is a hashed artifact named in the manifest; nothing is generated at render time; rollouts stay byte-identical per seed and program hash. Re-generation with the same seed is reported for similarity, not required to be bit-identical `[verify]`. | not built |
| FR-J6 | Nothing generated is presented as observed. | v2.0 | P0 | Reports label numbers computed on generated regions; renders and the viewer offer a provenance view; results pages label single-image worlds. | not built |
| FR-J7 | Evaluated by withholding. | v2.0 | P0 | On a benchmark scene: quality inside the input photo's frustum, and geometry in generated regions (depth error, free-space agreement), reported and not gated. Targets are set by ADR after the first measurement. | not built |
| FR-J8 | The generative backend is chosen by a probe and a bake-off. | v2.0 | P0 | Go or no-go on a T4 recorded by ADR; licence recorded; a CPU stand-in exists. | not built |
| FR-J9 | One 360 photo as input. | v2.0 | P1 | A single equirectangular still, through the S6 view cutter. | — |

### K. Guided phone capture at scale (S6b, v1.1)

The [phone pilot spec](specs/S6b-phone-at-scale.md) maps each requirement to a test. All rows
are proposals. Contributors receive a private task and instructions. A maintainer runs the
pipeline and an authorized reviewer controls the approved revision.

| ID | Requirement | Rel | Pri | Acceptance criterion | State |
|---|---|---|---|---|---|
| FR-K1 | Assign a private, scoped task. | v1.1 | P0 | Capture mode, permission, site, zone, expiry, retention and parent identity are checked before processing. Unauthorized, revoked and out-of-scope material is excluded. | proposed |
| FR-K2 | Guide the contributor through capture and retakes. | v1.1 | P0 | A non-engineer can follow the instructions without code or a GPU account. Local checks return a reason and a specific action before costly work. | S4 checks reusable |
| FR-K3 | Set up a small site with a phone alone. | v1.1 | P0 | At a different place, a dense phone walk meets FR-F4/F5 and M1–M4 and yields the same private handoff as S6 without a 360° prerequisite. | proposed |
| FR-K4 | Align independent devices to the reviewed zone. | v1.1 | P0 | Calibrate each session separately, test alignment on held-out landmarks and reject ambiguous matches. Record explicit object correspondences. | proposed |
| FR-K5 | Review targeted changes on either baseline. | v1.1 | P0 | Test unchanged, moved and obscured controls. Separate verified change, verified no change and insufficient evidence. Unknown areas stay unknown. | proposed |
| FR-K6 | Resolve repeated, stale or conflicting submissions. | v1.1 | P0 | Duplicate input adds no credit. Hold conflicting or outdated proposals, request a retake or arrange a trained survey. The previous revision stays intact. | proposed |
| FR-K7 | Promote or reverse a reviewed revision. | v1.1 | P0 | Validate a candidate copy, record the reviewer and parent hash, refuse a stale write and restore the prior verified bundle by hash on rollback. | proposed |
| FR-K8 | Complete the pilot and record the decision. | v1.1 | P0 | Follow the agreed protocol and compare all assigned checks with matched surveys. A complete, safe negative result qualifies. Missing evidence leaves exit open. A pilot with a safety failure can never qualify (ADR-054). A new pilot must meet the Q17 restart conditions and qualify on its own evidence. Expansion requires quality, completion and timing met, fewer visits per assignment and lower cost per verified outcome (S6b §6). | unmeasured |

### Non-functional requirements

They hold in every release unless a release is named.

| ID | Requirement | Acceptance criterion |
|---|---|---|
| NFR-1 | Free-tier compute | Every GPU stage fits one Kaggle T4 session and resumes after a stop. Excluding the refiner, target ≤ 6 GPU-hours `[estimate]` for dense and 360° scenes (provisional for S6 until rehearsal), ≤ 8 for few-view and ≤ 12 for single-image worlds `[estimate]`. This free path is the default and the reference for every gate, budget and published number; a paid GPU is a fallback outside the development plan, never a requirement (NFR-10, ADR-027). |
| NFR-2 | CPU-only development | `make check-fast` runs in under 2 minutes with no GPU and no downloads (ADR-038, accepted with corrections by ADR-040 on 2026-12-07; the full `make check` took a median 745 s wall, 425 s of pytest, on 2026-11-23, machine not idle, and stays what CI and `make check-record` run); every GPU module has a CPU stand-in. |
| NFR-3 | Reproducibility | Every stage writes a manifest (commit, config hash, inputs); every published number traces to an artifact hash. |
| NFR-4 | Data and secrets | Captures, splats, rollouts and weights never enter git; kernels hold no secrets; Kaggle datasets are private; files on the shared capture drive are never moved or changed (ADR-020). For an own-place scene, no image of the place enters git: no frame, render or thumbnail, and its results page carries numbers only. While the free hosted GPU is used, the place is chosen so that nothing sensitive is in view (ADR-025). A place that fails this test is not captured during development (ADR-027). |
| NFR-5 | Contracts | `cameras.json` in OpenCV axes, `wxyz` quaternions, z-up with the floor at z=0, `scene_program.json` v1. A schema change bumps the version and updates tests and docs in the same commit. |
| NFR-6 | Interoperability | `splats.ply` opens in SuperSplat; the Mundo geometry export is kept. |
| NFR-7 | Documentation | Specs change in the same commit as code; decisions are ADRs; each session ends with a log entry. |
| NFR-8 | Provenance (v2.0) | Generated content is labelled in every artifact, report and view that contains it. |
| NFR-9 | Model licences (v2.0) | The licence of every third-party model is recorded in the manifest of the stage that uses it. A release ships only models whose licence fits its intended use (§11 Q9, Q14). |
| NFR-10 | Paid compute option (P2; no release; ADR-027, ADR-028) | Development runs on the free T4. Nothing is built or spent for a paid GPU in the development plan, and the option is outside every definition of done. The design must not block it: stage code must not come to depend on the Kaggle runner, so that the same stage commands could run on a rented GPU (RunPod is the one named). It may be taken up in two cases only. (1) The specs or the performance of the Kaggle T4 cannot satisfy a GPU need of the product. The shortfall is shown on the T4 by a failed run or a measurement; an ADR then names the need, the evidence and a cost cap, and the owner approves the spend. (2) Production, meaning a commercial project that applies the product, once its paid contract exists; the contract carries the cost, and a licence check on every model and dataset the project uses comes first `[verify]`. Whenever it is used: the same stage commands, manifests and artifact layout as the free path; the same gates; the capture and everything derived from it stay on storage the owner's account controls and are removed when the run ends; the API key is in no file under git and in no kernel; cost per scene is recorded against the cap; no gate, budget or published number depends on this path. |

## 8. Definition of done

**A change is done when**

- `make check` and `make e2e-cpu` pass, and new behaviour has a CPU test that failed before it;
- the doc that describes the behaviour changed in the same commit;
- no real data or secret entered git;
- a changed threshold, protocol or contract has an ADR;
- the session log has an entry.

**A roadmap step is done when**

1. every P0 acceptance criterion in its spec passes **on the default configuration**;
2. the result comes from a generated report, and remote outputs were downloaded and checked
   against their recorded identity (a finished kernel is `pending` until then);
3. any criterion that passes only under an opt-in setting or a changed protocol is listed as an
   exception with an accepted ADR;
4. `docs/03`, the results pages and the README were regenerated from that same run;
5. the work is committed and CI is green on Python 3.11 and 3.13.

### v1.0 exit · One measured zone

Close all P0 criteria of S1–S6. The [closure plan](04-roadmap-and-risks.md#what-happens-next)
separates binding verdicts from logged findings. A reporting requirement can be met by
recording a miss. That does not make an unmet quality target pass.

1. Pass M1–M4 from capture to report on the separate S4 flat phone control with no code changes.
2. Resolve every `fail` and `pending` in published scene reports. Binding rows require a pass
   or accepted exception. Document each logged finding and address any separate P0 obligation.
3. Use rollout-disjoint splits for learned-model numbers or label them as legacy where they appear.
4. Edit a scene with one command and export it with one command to a viewer that meets FR-G4.
   Report A* on identical start/goal pairs before and after the edit, including goals reached,
   path changes and refusals (FR-E8). No performance threshold or new gate applies.
5. Ensure `README.md`, the results pages, `docs/03` and the reports agree.
6. Install one measured zone internally for the project owner. Pass S6 on an authorized,
   registered stitched walk with M1–M4, panorama hold-out, inspected masks, scale and opening
   checks (FR-H9), a private replay and reviewed gaps. The living-room walk needs
   authorization, measured camera height and an independent length. Keep S4 evidence separate.

**Interpretation (accepted, ADR-054).** C3 B is opt-in for §8 even when read from the scene
file. The owner accepted it as an exception for v1.0 living-room results. Each report that
relies on it must name it. Every gate keeps its threshold. The FR-E8 report is complete. No qualifying S6 run
exists. A flat walk or benchmark cannot close S6. S3-A10 permits reporting the failed view.
FR-E3 still misses its proposed P0 target. The documented ADR-054 D6 exception covers
only the original room demo. FR-E5 requires the measurement in v1.0 and leaves the threshold at P1.

*Review of the recorded runs on 2026-12-14. Release sign-off remains open.*
Item 1 is not met: the report of the team-captured scene `living_room` reads `fail` (`M4.planning` 0.0
from zero episodes), and its run was not free of code changes (two proxy sessions failed and were fixed
by the thin-floor path, a bounded-memory `main_cluster` and the overlap rule; ADR-041, ADR-044). Item 2 is not met: room
(2 pending gates), garden (5) and simroom (1) read `pending`, and `living_room` reads `fail` (1 fail,
6 pending). Item 3 holds by labels for the M4 gates, which read split `rollout` on room and
`living_room` and `legacy` on garden. The room refiner uses a verified 270/30 rollout split for
`M5.lpips` ([§4.6](03-eval-plan.md#46-refiner-m5-only-if-the-probe-passes)). For item 4 the edit and export
commands exist and [the viewer measurement](results/viewer.md) meets FR-G4. Item 5 uses the generated
scoreboard and the reports it names. The phone column retains the first run. The M0 record then
covered `f977b87`. [CI on the base commit](https://github.com/shengvic/world2/actions/runs/48961624774)
passed on `1f834eb`. The changes in that working tree had no matching CI record at the time.

*Private comparison on 2026-12-15.* The [fresh phone chain](runbooks/living-room-verification.md#10-acceptance-and-next-decisions)
demonstrates unchanged product code from capture to report. Item 1 remains open. The largest restart
gap was 0.33380 dB against 0.10 dB. Mask IoU was 0.49436 against 0.50. C3 B allowed 20 completed planning
trials and 14 reached the goal. The comparison leaves the original report and the rule for
opt-in settings intact.

*Component checks on 2026-12-17.* The [T4 restart and box tests](results/living_room.repair.md)
passed their original limits on the same capture. Item 1 remains open. The tests ended at proxy
and the new PLY has no attestation. Neither published status nor the prior comparison changed.

*Full S4 comparison on 2026-12-18.* The [r1218 run](results/living_room.r1218.md)
completed all 20 drives and reached 17 goals under C3 B (0.005, ADR-054 D2).
The restart and mask checks passed. The new PLY still awaits review. The shared SimRoom
silhouette did too until 2026-12-29. Item 1 remains open. No installation credit is claimed.

*Guided planning on 2026-12-18.* The [t1218 comparison](results/living_room.t1218.md)
recovered all three missed r1218 goals and reached 20/20 on a fresh full
T4 run under C3 B. No binding gate failed. Item 1 stays open with the
new PLY and shared silhouette reviews pending and the depth exception in force.

*Garden verification on 2026-12-19.* The [two T4 jobs](results/mipnerf360_garden.verification.md)
passed FR-A3 and FR-B3. The updated Garden report has one pending binding gate, the
shared SimRoom silhouette review. Item 2 remains open.

*Benchmark verification on 2026-12-20.* Local checks and [CI run 50638252068](https://github.com/shengvic/world2/actions/runs/50638252068)
passed on `fbfe7aaf4e78`. The [refreshed reports](results/README.md) for Room, Garden and
SimRoom have zero binding failures. Item 2 still needs the shared silhouette decision.
The original phone report and later phone comparisons remain separate.
The t1218 run used an earlier working tree. A flat run through report on the
frozen release source remains open for item 1. Item 6 still needs the registered
rehearsal, full installation and handoff (A9–A12 and A14).

*Benchmark refresh on 2026-12-29.* The owner approved the shared SimRoom silhouette comparison.
The Room, Garden and SimRoom reports were made again on `d71781d61a6c` with [CI run 52474304076](https://github.com/shengvic/world2/actions/runs/52474304076).
None has a binding gate at `pending` or `fail`. Item 2 stays open because the archived phone report
still reads `fail`. Items 1 and 6 have not changed.

### v1.1 exit · Guided phone capture

1. v1.0 is done.
2. Invited staff create a small site by phone alone at a second physical place. The full
   pipeline passes on that site and an independent length is within 10 % `[estimate]` for
   each own-place scene (FR-F4/F5).
3. Complete S6b, including a paired installation comparison. Staff check both a 360° baseline
   and a phone baseline. S6b demonstrates cross-device alignment, review, retakes,
   escalation, conflict handling, promotion and rollback. An
   unchanged or inconclusive observation cannot rewrite the baseline.
4. Complete the pilot under the predeclared protocol and record the FR-K8 decision.
   A negative result can satisfy this item. Missing required evidence, false or unsupported
   clearance, unauthorized promotion or failed rollback blocks exit. Expand only if quality,
   completion and timing meet the agreed limits and both operator visits per assignment and
   cost per verified outcome fall versus matched repeat 360° surveys ([S6b §6](specs/S6b-phone-at-scale.md#6-does-this-scale)).
5. Compare A* with latent planning on the edited world using the frozen original predictor (FR-E6).
6. Complete each v1.0 P1 item or move it to a named release by ADR.

### v2.0 exit · Few-view and generated worlds

1. v1.1 is done;
2. few-view: a world from ≤ 8 photos `[estimate]` withheld from each benchmark scene meets the S7
   exit;
3. single image: a world from one photo of a benchmark scene, and from one photo the team took,
   runs end to end on a T4 and passes the structural gates, with its numbers reported against the
   dense reference;
4. provenance: no render, report or viewer presents generated content as observed;
5. the go or no-go of each feed-forward and generative backend is recorded by ADR, with its
   licence;
6. every P1 item of v1.1 is done or moved by ADR.

### Boundaries for all releases

**Outside every definition of done:** real-robot execution (potential spinoff, §6) and the
retrospective list (§6). No release waits for either and no step is judged by either.

**Not done, whatever else is true:** scaffolding with no measured run; a gate that passes only with
an opt-in setting and no ADR; a number from a window-level split presented as held-out; a result
typed by hand; a remote job that finished but was not inspected; thresholds tuned on the episodes
that are then reported; a 360 result whose hold-out shares a panorama with training; a few-view or
single-image number quoted without its view count and generated fraction; generated content
presented as observed. A 360° installation with no independent scale check or a phone update
accepted solely on upload or registration also leaves the release open.

## 9. Success metrics

Leading metrics move with each run. Lagging metrics show whether the product exists.

| Metric | Baseline (audited) | Gate | Target (release) | Measured by |
|---|---|---|---|---|
| **Lagging** | | | | |
| Own-place scenes passing end to end | 0 | — | Both flat and 360° evidence at ≥ 1 physical place (v1.0). At least 2 distinct places including phone-only setup (v1.1). | report per capture and site record |
| Binding failures in stored reports | `living_room` fails `M4.planning`. Other scenes are pending. See the [closure plan](04-roadmap-and-risks.md#what-happens-next). | 0 | Resolve failures and pending verdicts. Keep ≤ 2 ADR exceptions `[estimate]` (ADR-023 and ADR-024 already in use). The owner accepts missing this target if a credited result uses C3 B (ADR-054). | acceptance reports, f1214 separate |
| Public pages that disagree with `docs/03` (internal README and results under ADR-026) | No discrepancy found in the generated scoreboard or gate blocks against the stored reports. S1-A7/A8 cover the earlier README mismatch. | 0 | 0 (v1.0) | `make docs-check` for generated blocks and separate review against `docs/03` for narrative claims |
| GPU-hours, capture → report | Original phone 2.254 h. [f1214](runbooks/living-room-verification.md#9-work-completed-and-time-used) took 3.0707 h across seven GPU stages for 610 input frames. S6 can cut up to 1,440 views `[estimate]` before masking. | — | ≤ 6 GPU-hours `[estimate]` for dense or 360°. S6 is provisional until rehearsal. An increase requires an ADR. Few-view ≤ 8 and single image ≤ 12 `[estimate]`. | Declared stage times, excluding refiner. Track device-hours and retries separately. |
| Elapsed time, capture → report | not measured | — | ≤ 1 working day `[estimate]` (v1.0) | manifest timestamps |
| Registered captures whose format the pipeline reads | ADR-020 catalogued 22 files, including 10 raw `.insv` and at least one 360° MP4 | — | Demonstrate one registered stitched 360° input (v1.0). Retain 22/22 format coverage as a v1.1 target, counting raw files via export separately from direct decoding. | registry format inventory, separate from scene acceptance |
| Same-zone installation comparison | unmeasured | — | In the v1.1 pilot compare opening errors (cm), unobserved area (m²), labour, upload and processing time, correction and return visits on an unchanged layout. | paired phone and 360° records with the same withheld references |
| Phone setup and verified checks | no pilot | — | Report phone-only setup separately. For repeat checks measure on-time verified outcomes per assignment with and without a visit, by site and device (v1.1). | S6b §6, independent reference |
| Operator visits and cost per verified outcome | no pilot | — | Exit requires a complete, safe trial and recorded decision, including a negative one. Expand only with quality, completion and time limits met and both visits per assignment and unit cost below matched repeat 360° surveys. | S6b §6 ledger, including non-responses, retries and fallback |
| Photos needed for a usable world | a dense capture (≈ 120–300 frames) | — | ≤ 8 `[estimate]` (v2.0); 1 with generation (v2.0) | S7 ladder report |
| Generated content shown without a label | — | — | 0 (v2.0) | S8 provenance check |
| **Leading** | | | | |
| Reconstruction PSNR / SSIM | 31.87 / 0.937 room, 25.08 / 0.802 garden | ≥ 24 / ≥ 0.80 | Apply to each flat and spherical build. Label panorama groups and unmasked scoring (v1.0). | `recon/metrics.json` |
| Frames registered by COLMAP (own capture) | [First phone run and comparison](runbooks/living-room-verification.md) 565/610 and 552/610 | — | ≥ 90 % `[estimate]` in one model for a dense flat build | capture manifest |
| SimRoom object recovery | 87.5 % | ≥ 80 % | gate | `eval.acceptance` |
| Proxy-vs-mask IoU | 0.53 room; 0.58 garden | ≥ 0.5 | gate | proxy metrics |
| Name precision (spot check) | ≈ 88 % room; ≈ 55 % garden | — | ≥ 70 % `[estimate]` (v1.1) | fixed-ID review file |
| Predictor gain over copy-last, h=4 | 35.01 % | ≥ 30 % | gate | `jepa_train` metrics |
| Planning success | 20/20 room, 20/20 garden (legacy split) | ≥ 50 % | ≥ 90 % `[estimate]`, and ≥ executed A* (v1.0) | `plan_eval.json` |
| Position drift with re-localisation | 0.107 m room, 0.067 m garden (legacy split) | — | ≤ 0.15 m `[estimate]` (v1.0) | `plan_eval.json` |
| Critic AUROC, unseen rollouts | 0.8578 | ≥ 0.8 | gate | critic holdout |
| Critic AUROC, wrong actions | 0.5844 | — | tracked; ≥ 0.70 `[estimate]` | critic holdout |
| Blocked-motion recall, closed loop | 0/5 | — | per S2, or retired by ADR (v1.0) | S2 probe report |
| Depth alignment, SimRoom views passing | 20/20 committed dense profile (run v1, `exception`, ADR-024); 8/20 default | 20/20 | 20/20 on the committed dense profile, with the default-profile count beside it (v1.0, ADR-024). 20/20 on defaults is retrospective item RT-1 | render alignment report |
| Edit locality (PSNR outside footprint) | 37.81 dB on the room demo | — | ≥ 40 dB `[estimate]` (v1.0) | S3 `metrics.json` |
| Real-photo re-localisation error | 0.2242 m / 3.299° median on `living_room` (2026-12-04; the rendered control misses the position limit too, ADR-041) | — | ≤ 10 cm / 5° median `[estimate]` (v1.0) | S4 report |
| Viewer frame rate / first frame | [59.88 fps / 2.852 s](results/viewer.md) | — | ≥ 30 fps / ≤ 10 s `[estimate]` (v1.0) | S5 reference run |
| CPU checks | At `d71781d61a6c`, the local check passed 2,466 tests. Both Python jobs and the viewer passed in [CI run 52474304076](https://github.com/shengvic/world2/actions/runs/52474304076). The [Sprint 3 check](../memory/SESSION_LOG.md#2026-12-20--sprint-3-revised-private-cpu-rehearsal) ran 1,658 fast tests in 79.08 s. | green | Clean commit, matching CI and `make check-fast` under 2 minutes (ADR-040) | `make check-record`, `make check-fast` and CI |
| Scale error, own-place scenes | unmeasured | — | ≤ 10 % `[estimate]` on installed 360° scene (v1.0), then each own-place scene (v1.1) | S4 §6.6 using a held-out length |
| Opening width for simulated clearance | Field error unmeasured. A* blocked the exact 0.82 m synthetic door in all 40 trials. | — | Proposed absolute error ≤ 2 cm `[estimate]` per opening, pending Q11. Withhold ambiguous clearances. | S6 §6.8, independent width and uncertainty |
| Planning after an edit | [Room](results/mipnerf360_room.edit-comparison.md) 15/20 → 16/20, two plans changed, no refusals. | — | v1.0 FR-E8 reports matched A* reach, path changes and refusals. v1.1 FR-E6 compares A* with latent planning using the original predictor. | S3 paired report, both program hashes and fixed start/goal list |
| Panorama frames registered | 8/8 positions in one synthetic model. Field fraction unmeasured. | — | ≥ 90 % `[estimate]` in one model (v1.0) | S6 capture manifest with original sample count |
| Panorama view round trip (synthetic) | 12/12 synthetic views at 45.12–47.67 dB | passed on synthetic data | ≥ 35 dB `[estimate]` (v1.0) | S6 CPU test |
| Phone workload, accuracy and latency | no pilot | — | Report first-pass yield, retakes, reviewer minutes, turnaround, false changes, missed changes, unresolved and unsafe approvals (v1.1). | S6b §6 including non-responses |
| Few-view pose error against the dense reference | not measured | — | reported; threshold by ADR (v2.0) | S7 ladder report |
| Few-view held-out PSNR, per ladder rung | not measured | — | reported; threshold by ADR (v2.0) | S7 ladder report |
| Free-space IoU against the dense world | not measured | — | reported; threshold by ADR (v2.0) | S7 and S8 reports |
| Observed / generated fraction | not measured | — | reported on every v2.0 world | manifest |
| Probe peak memory, each new backend | not measured | — | under 14 GB on a T4 (v2.0) | `probe.json` |

Review points: after each step's exit, and one month after each release for the lagging rows.

## 10. Risks and dependencies

Technical risks of the pipeline are in `docs/04` §3. These are the product risks.

| Risk | Effect | Response |
|---|---|---|
| The critic cannot reliably judge impossible edits | Room AUROC 0.573 across 23 valid pairs. FR-E5 has a negative result. | Use placement and settle checks. Report the critic separately and leave its threshold at P1 pending ADR. |
| The predictor is stale after an edit | Predictions learned on the original layout may mislead the planner. | Check A* before and after in v1.0 (FR-E8). In v1.1 compare latent planning with A* using the frozen predictor (FR-E6). Retraining stays out of scope. |
| Blocked motion absorbs the schedule | S2 remains `open`. Removing the head lost a goal and the probe missed the keep limits. | Follow S2 §§6.5–6.6. ADR-054 accepts a documented exception for v1.0, keeps the default and counts the ceiling in session wall hours. Reopening needs a new plan (ADR-035 lists the routes). |
| A full walk fails registration | Wasted visit and GPU time | S4 took four recordings to meet the registration target. Check exposure, translation, sharpness and loop coverage early, then request a targeted retake. |
| Phone sessions use different optics | False motion or scale drift | Calibrate per device and session. Keep the S4 single-camera path for compatible clips. Check independent landmarks before comparison. |
| The registered 360° files lack measurement or privacy evidence | A clip can test parsing yet leave G6 open | Rehearse on an authorized stitched export first. Record a missing reference as pending. Request a new walk only after review. |
| A contribution is stale or hides a previously visible area | Wrong or unverified site revision | Pin the parent hash, review conflicting evidence and send unclear tasks back. Keep the prior version and flag the affected area as needing review. |
| Phone volume creates more review and survey work | No cost advantage at scale | Restrict the pilot to assigned zones. Compare all work and completed outcomes against matched operator visits before expanding. |
| Own-place captures show private spaces or people | Privacy | Decided 2026-11-14 (ADR-025): private datasets only; a room with nothing sensitive in view while the free hosted GPU is used; no image of the place in git; public hosting not granted. A place that fails this test is not captured during development; it waits for production under a paid contract (ADR-027, NFR-10) |
| A paid GPU turns into a requirement, or into a cost of development | G5 (free and reproducible) erodes; spend nobody planned | ADR-027, NFR-10: not in the development plan; taken up only when the specs or performance of the T4 cannot satisfy a GPU need of the product, recorded by ADR with a cost cap, or in a commercial project under its paid contract (ADR-028). The free T4 stays the default and the reference; no gate, budget or published number depends on the paid path |
| Stitch seams and parallax close to a 360 camera break feature matching (v1.0) | Poor registration, ghosted splat near the operator | The 360 guide keeps things ≥ 1 m away; reprojection error is reported by view direction; a rehearsal on a registered clip comes before any new recording (S6) |
| No feed-forward geometry model fits a T4, or its licence forbids the intended release (v2.0) | Step 7 has no backend | Probe and ADR before any build; licence check first; fallback is COLMAP on the few views with depth priors (S7) |
| No generative backend passes the T4 probe (v2.0) | Step 8 cannot reach one-photo worlds | Build order starts with fill after an edit, which is useful alone; stop rule and owner decision (§11 Q13) |
| Generated geometry is mistaken for measured geometry (v2.0) | Wrong decisions made on invented walls | Provenance is P0 and a schema field (FR-J1, FR-J6, NFR-8) |
| v2.0 is research-heavy and absorbs the schedule | v1.0 and v1.1 never close | Releases exit in order; steps 7 and 8 are time-boxed; their targets are set after the first measurement |
| The spinoff pulls requirements into the main line | Scope grows without a release owning it | §6 rule: no requirement is justified by the spinoff alone |

**Decisions and dependencies.** The owner recorded the S4 clip on 2026-12-03 and selected
the S5 reference device (ADR-051). S6 needs an authorized export, camera height, a taped
reference and site scope (Q11). S6b needs the site owner's permission and a pilot plan (Q17).
The [December hold](runbooks/living-room-verification.md) still applies to the second room
and viewer variants pending a discriminating independent check of original v3 object 20
(date: owner to set) and an owner decision. This roadmap authorizes no new recording,
transfer, GPU run or spending. Public release needs a new ADR (ADR-026), and the
paid compute and licence decisions remain as recorded (NFR-9/10).

S4 reached `main` in PR #5 on 2026-12-10. Under ADR-048 the CPU check for C3 E sampled 2 of 20 goals,
so E is not built. Option B (a coverage setting for this place, ADR-048's notes of 2026-12-12)
ran in the single authorised private free-T4 campaign. The owner allowed the blur warning once
registration and all remaining preflight checks passed. See [the results](runbooks/living-room-verification.md#8-learning-planning-and-re-localisation-on-the-candidate).

## 11. Open questions

All for the owner. **Blocking** means the named step cannot exit without the answer. Q3, Q4, Q5
and Q9 were answered on 2026-11-14, Q16 and the rest of Q4 on 2026-11-16, and Q10 on 2026-12-16. Their rows stay, so
that references to them still resolve; the last column then holds the answer.

| # | Question | Blocks | Default if unanswered, or the answer |
|---|---|---|---|
| Q1 | Are an operator and a site reviewer the right initial users, followed by invited phone contributors? | — | Propose the project owner as the internal site owner. Test the staff roles in v1.1. |
| Q2 | Are the `[estimate]` targets in §7 and §9 acceptable? | each step's exit | Used as written, then confirmed by ADR at the step exit |
| Q3 | For the two failing gates: fix, or accept the exceptions proposed in S1 §6? | — (answered) | **Answered 2026-11-14.** Both exceptions accepted: resume on the shared-prefix protocol (ADR-023), depth on the committed dense profile (ADR-024). Per-asset smoothing is later work: retrospective item RT-1 (§6). *Since 2026-11-16 both read `exception` in the acceptance reports, with the default result beside each (`docs/03` §2).* |
| Q4 | Which capture for step 4: a fresh phone clip recorded to the guide, or one of the flat 3840 × 2176 clips already registered (for example `VID_20260819_110911_00_004`, 159 s) `[verify]`? This decision covers the S4 control. See Q11 for the S6 installation. | — (answered) | **Answered 2026-11-14 (ADR-025) and 2026-11-16 (ADR-027).** First choice: a fresh phone clip recorded to the guide. Second option: a registered Insta360 flat clip. The owner records the clip and chooses the room, with nothing sensitive in view |
| Q5 | May the capture be uploaded to a private Kaggle dataset? May any own-place world be hosted publicly? | — (answered) | **Answered 2026-11-14 (ADR-025).** Private upload: yes. No image of the place in git. The room is chosen with nothing sensitive in view while the free hosted GPU is used. Public hosting of an own-place world: not granted. The stricter, paid path first planned to follow step 4 is no longer scheduled: a place that fails the test waits for production under a paid contract (ADR-027, NFR-10) |
| Q6 | Is there a date or a demo that any release must meet? | — | No deadline |
| Q7 | Garden: retrain on a clean split (≈ 2–3 GPU-h `[estimate]`) or keep it labelled legacy? | — | Keep labelled. *Open; as of 2026-11-16 the garden acceptance report labels its four binding M4 gates split `legacy`.* |
| Q8 | Which device is the viewer's reference device? | answered | **2026-12-14, ADR-051.** The owner’s Apple M1 Pro MacBookPro18,3 with regular Google Chrome. |
| Q9 | Is v1.0 a public release? If so a licence and a sanitising pass are needed. | — (answered) | **Answered 2026-11-14 (ADR-026).** No. No licence is chosen and the repository stays private. Later releases inherit this until an ADR changes it. **Amended 2026-12-17 ([ADR-055](../memory/DECISIONS.md#adr-055--repository-visibility-is-not-a-release-accepted-2026-12-17)).** The repository may be public on GitHub: the owner switches it for CI minutes. That is not a release. No licence is chosen, and nothing of the owner's place except numbers goes in git |
| Q10 | Adopt the revised allocation and exit rules? | — (answered) | **Answered 2026-12-16 ([ADR-054](../memory/DECISIONS.md#adr-054--adr-053-accepted-installation-and-pilot-exits-accepted-2026-12-16)).** D1–D7 accepted as recommended, with C3 B as a third exception. The date of the object 20 survey is still to be set. S1–S6 with FR-E8 internally in v1.0, S6b with FR-F4/F5 and FR-E6 in v1.1, then S7–S8 in v2.0. |
| Q11 | Which registered export may be rehearsed? Confirm the zone, opening references and tolerances. | S6 real run | The zone is the existing living room, for the project owner (ADR-054). The other items stay open. A second place waits for the object 20 check and release of the hold. A new walk needs authorization, camera height and an independent taped length (10 % `[estimate]`). Review [zone definitions](#proposed-zone-definitions) and the proposed [opening error ≤ 2 cm](specs/S6-360-footage.md#68-the-run-and-its-gates) `[estimate]`. It has no derivation yet. A* blocked the exact 0.82 m synthetic door and first passed all tested alignments at 1.00 m. The limit stays an unproven estimate until rehearsal. The [CPU study](results/door-width.md) preceded FR-E8. A 5 cm grid admitted all 40 alignments at the same margin. Changing the planner is a separate decision. Rehearsal alone cannot close S6. |
| Q12 | Few-view: how few photos must give a usable world, and what counts as usable? | step 7 exit | ≤ 8 photos; thresholds by ADR after the first ladder measurement |
| Q13 | Single image: must every stage stay on a free T4, or may the one-off generation stage use a larger GPU if nothing passes the probe? (ADR-027 and ADR-028 give the rule under which a paid GPU may be used during development: the specs or performance of the T4 cannot satisfy a GPU need of the product, recorded by ADR with a cost cap. Whether a release may depend on a paid GPU for step 8 is still this question.) | step 8 | T4 only; if nothing passes, re-scope by ADR |
| Q14 | Are model licences that forbid commercial use acceptable for v2.0? (Linked to Q9, now answered: no release is public, ADR-026. Since 2026-11-16 production means a commercial project that applies the product, ADR-028: a feature built on such a model could not be used in one.) | steps 7, 8 | Research-only licences accepted while the release is not public; recorded per model |
| Q15 | Real-robot spinoff: is it wanted, on what hardware, and who owns safety? | — (not a release) | Not started; recorded only |
| Q16 | Paid compute option (NFR-10; called "private compute option" until 2026-11-16): which release and priority, what cost cap per scene, which GPU, and where the capture and its outputs are kept and for how long? | — (answered) | **Answered 2026-11-16 (ADR-027, ADR-028).** No release, no build work and no spend in the development plan; P2. Taken up only when the specs or performance of the T4 cannot satisfy a GPU need of the product (its own ADR, with a cost cap), or in production, meaning a commercial project that applies the product, under its paid contract. Cap, GPU and hosting tier are set then; the figures in S4 §6.8 stay as notes `[estimate]`. Data on storage in the owner's account, removed when the run ends |
| Q17 | Which sites, staff, devices, reference checks, retention period, costs, observation window and quality limits define the phone pilot? | S6b field trial and exit | Agree and record the protocol before assignments. Use a private invited cohort, matched 360° visits and independent verification. Record a decision even if savings fail. Missing evidence or a safety failure blocks exit and expansion. The restart rule is confirmed (ADR-054). Keep any pilot with a safety failure on record and ineligible for exit. Record the cause, verify the fix and obtain owner authorization before a new pilot. Judge it separately, without pooling results. |

## 12. Changing this document

- A new or changed gate, target or priority is an ADR, then an edit here and in `docs/03`.
- A requirement moves between releases only by ADR. Steps 6, 6b, 7 and 8 exit under the same rule as steps 1–5
  (§8).
- When a step exits, update §5, §6 and the "State" columns in §7 from the acceptance report.
- Resolved `[estimate]` tags are removed in the same commit as the ADR that settles them.
