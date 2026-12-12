# 05 — Product requirements (PRD)

- **Status:** proposed 2026-11-13 (ADR-021); release plan v1.0 / v1.1 / v2.0 proposed 2026-11-14 (ADR-022). Gates quoted from `docs/03-eval-plan.md` are accepted and unchanged. Every number tagged `[estimate]` is a first proposal the owner has not confirmed (§11). The owner's answers of 2026-11-14 to §11 Q3, Q4, Q5 and Q9 are accepted decisions (ADR-023 … ADR-026), and so are the answers of 2026-11-16 on the paid GPU and on who records the step-4 clip (ADR-027, ADR-028; Q16 and the rest of Q4)
- **Last updated:** 2026-12-12 (the viewer rows of §5 and §6: the owner accepted ADR-033, ADR-049, so S5-A12 reads met; after review: FR-A2's state names the pending `M1.ply_opens`, the §8 annotation says item 3 is not shown for room's `M5.lpips`, and §6's first sentence says milestone runs; after the merges of PR #13 to #17: the §5 heading, the acceptance-reports, own-capture and Repository rows, §6 steps 1 and 5, FR-D4 and the §8 annotation: `M0.check_green` recorded at `f977b87`, and the room and garden reports carry the logged `M2.settle_displacement`; §10: ADR-048 C3 option B built, not run; §10: the CPU check for ADR-048 C3 E sampled 2 of 20 goals, so option B is next; state brought up to the reports and the build: §5 heading and rows for edit, own capture, viewer and the repository, §6 step 5, the §7 State columns, the §8 annotation); 2026-12-11 (§6 step 4 and §10: ADR-044 part C ruled by the owner, ADR-048, accepted; after PR #9: §6 step 1, the acceptance-reports and Repository rows and the CPU-checks row of §9: `M0.check_green` recorded at `9ca062d`; §6 step 4 and §10: ADR-044 part C written up as ADR-047, proposed); 2026-12-10 (after PR #7: §6 step 1, the acceptance-reports and Repository rows and the CPU-checks row of §9: `M0.check_green` recorded at `9b66c11`; after PR #5: §6 steps 1, 3, 4 and 5, the acceptance-reports and Repository rows, the CPU-checks row of §9 and the owner dependencies: PR #5 merged, `M0.check_green` recorded at `91d6b75`, S5-A11 met); 2026-12-09 (§6 step 4: ADR-044 B1 to B4 accepted by ADR-045, part C open); 2026-12-07 (§6 step 4, FR-F3 and the re-localisation row of §9: ADR-041 in place of ADR-039; NFR-2 and the CPU-checks row: ADR-040; §6 step 4: ADR-044 in place of ADR-042); 2026-12-04 (S4 state: §6 step 4, FR-F1 to FR-F3, the re-localisation row of §9)
- **Related:** `docs/00-mundo-analysis.md`, `docs/01-architecture.md`, `docs/03-eval-plan.md` (gates, audited numbers), `docs/04-roadmap-and-risks.md` (milestones, risks), `docs/specs/S1-audited-baseline.md` … `S8-single-image-worlds.md`, `memory/DECISIONS.md` (ADR-016, ADR-021, ADR-022, ADR-023 … ADR-028)

## How to read this

- This document says **what** the product must do and **how we know it is done**. `docs/01` says how
  it is built, `docs/03` holds the measured numbers, `docs/specs/` holds one product spec per
  remaining step, and `docs/superpowers/plans/` holds the task-level plan for each build session.
- A **gate** is a pass/fail threshold from `docs/03` §2. Gates are binding and change only by ADR.
  A **target** is what a release aims for beyond the gate; targets carry `[estimate]` until
  confirmed.
- A **release** is a set of roadmap steps with its own definition of done (§8). There are three:
  **v1.0**, **v1.1** and **v2.0**. Each includes the one before it, and a later release never
  weakens an earlier gate. Driving a real robot is **not** a release: it is recorded as a potential
  spinoff project (§6) and sits outside every definition of done.
- Numbers are copied from the audited parts of `docs/03` and the two runbooks on 2026-11-13. If this
  document and `docs/03` disagree, `docs/03` is right and this document needs fixing.
- No user research exists. The personas in §3 are inferred from the repository and from how the
  owner works; §11 asks the owner to confirm them.

## 1. Problem

Someone who wants a working simulator of **one specific real place** — to test a robot's
navigation there, to try a change of layout, or to show the place to another person — has two poor
options. Generative video world models produce plausible footage but hold no persistent state: the
room differs between runs, nothing can be measured, and an object that is moved does not stay
moved. Hand-built simulators are persistent and editable but cost days of modelling per place.
Mundo (Oct 2026) showed a middle path, an explicit world built from photos, but its code is not
public `[verify]`, it leans on diffusion for rendering, and its correction loop is judged by a
language model instead of a number.

world2 builds that middle path in the open and on free compute. The pipeline exists and meets most
of its gates on two benchmark scenes. It is not yet a product, for four reasons:

1. It has never run on a capture the team took. Both real scenes are Mip-NeRF 360 benchmarks that
   ship with camera poses.
2. Two gates fail as written (reconstruction resume, depth alignment on default settings) and the
   blocked-motion detector fails in closed loop. The public scoreboard in `README.md` predates the
   audit and still says every gate is met.
3. The world cannot be edited. There is no way to move, remove or add an object and see the result.
4. The world cannot be shared. Seeing it needs the repository and a GPU kernel.

v1.0 closes these four. Two further limits are about **what the builder must bring**, and the
later releases lower them: v1.0 needs a dense, flat-lens capture, although about half of the team's
existing captures are 360 footage (v1.1), and although many places can only be photographed a few
times, or once (v2.0).

## 2. Goals and non-goals

### Goals

G1–G5 are the goals of v1.0 and stay in force in every later release.

| # | Release | Goal (outcome) | How we know |
|---|---|---|---|
| G1 | v1.0 | **Own place in, world out.** A phone capture taken by the team becomes a simulated, renderable, plannable world with no code changes. | One team-captured scene passes the M1–M4 gates; the only new file is `configs/scene/<name>.yaml` (S4). |
| G2 | v1.0 | **Numbers that can be trusted.** Every published number is generated from an inspected run on default settings, or carries a named exception. | The acceptance report (S1) shows no `fail` and no `pending`; `README.md`, the results pages and `docs/03` agree; exceptions cite an ADR. |
| G3 | v1.0 | **The world is editable.** Moving, removing or adding an object changes the simulation and the rendered video, and leaves the rest of the scene alone. | One command produces before/after programs, rollouts, renders and metrics (S3). |
| G4 | v1.0 | **The world is shareable.** A person with only a browser can look around the place, replay a rollout and propose an edit. | The viewer loads an exported bundle and holds the frame-rate target on the reference device (S5). |
| G5 | v1.0 | **It stays free and reproducible.** A new scene fits the free Kaggle T4 allowance and anyone can re-run it. | ≤ 6 GPU-hours per scene from capture to report `[estimate]`; CPU checks under 2 minutes; rollouts byte-identical per seed. |
| G6 | v1.1 | **The captures already on the drive work.** 360 footage becomes a world through the same pipeline and the same gates as a flat capture. | One registered 360 capture passes M1–M4 with only a new scene YAML; its hold-out never shares a panorama with training (S6). |
| G7 | v2.0 | **A world from a few photos.** A handful of photos gives a simulated world that says what it did not see. | A world from ≤ 8 photos `[estimate]` withheld from each benchmark scene meets the S7 exit: coverage map, unknown floor blocked, quality reported against the dense reference. |
| G8 | v2.0 | **A world from one photo, honestly labelled.** The parts no photo saw are generated once, marked, and never presented as observed. | One photo becomes splat, scene program, rollouts and report on a T4; every Gaussian and object carries its provenance; the structural gates pass (S8). |

### Non-goals

**Out of v1.0, planned for a later release**

| Not in v1.0 | Release | Why it waits |
|---|---|---|
| Reconstruction from 360 footage (`.insv`, equirectangular `.mp4`) | v1.1 (S6) | It needs a projection step, grouped poses and a hold-out by panorama, and it reuses the capture checks v1.0 builds in step 4. At least 11 of the 22 registered captures are 360 footage (ADR-020). |
| Worlds from a few photos | v2.0 (S7) | Needs a feed-forward geometry model in place of COLMAP and a splat recipe that holds up with few views. Today a dense capture is required (`docs/04` §4). |
| Worlds from a single image, and filling areas no photo saw | v2.0 (S8) | Needs a generative prior and a way to mark what was generated. It builds on S7 and on the hole measurement in S3. |

**Out of every planned release**

| Not doing | Why |
|---|---|
| Driving a real robot | A potential spinoff project (§6), not a release. It needs hardware, a safety case and its own definition of done. Nothing in §8 depends on it. |
| Diffusion video as the main renderer | The splat is the renderer by design. The Wan2.1 refiner stays optional and gated per scene (ADR-011, ADR-012). The generative step in v2.0 runs once at build time and is baked into the splat; nothing is generated at render time. |
| Articulated objects, object meshes everywhere, learned mass and friction | Boxes are enough for navigation and for the edit demo; each of these is a separate project. |
| One predictor across many scenes | The predictor is trained per scene on that scene's own rollouts. |
| A hosted service, accounts or a backend | The viewer is static files. |
| A head-to-head benchmark against Mundo | Mundo's code and data are not public `[verify]`; we compare structure, not scores. |

## 3. Personas and user stories

Inferred, not researched. Proposed priority: the scene builder and the researcher come first; the
other three shape requirements but do not set the order of work. v1.1 and v2.0 serve the same five
personas; they lower what the scene builder must bring.

| Persona | Who | Needs | Would walk away if |
|---|---|---|---|
| **Scene builder** (primary) | A team member with a phone, a free Kaggle account and no local GPU, who wants a world of a place they can visit | A capture guide, one command per stage, a clear reason when a capture is rejected | The first capture fails without saying why, or needs code edits |
| **Researcher** (primary) | Works on embodied AI or world models; wants a persistent, editable test bed with a simulator and a latent planner | Reproducible numbers, honest splits, a documented contract (`scene_program.json`), runs on a free GPU | A headline number turns out to depend on a non-default setting or a leaky split |
| **Simulation engineer** | Uses the world to test navigation or to try layouts | Deterministic rollouts, MJCF export, an edit interface, a physics check after each edit | Edits corrupt the source scene or behave differently on each run |
| **Viewer** | A collaborator or client who is sent a link or a folder; not technical | Opens in a browser, looks right, can replay and nudge an object | It needs an install, or takes minutes to load |
| **Maintainer** | The owner and the coding agents working in this repository | One definition of done, gates as data, CPU-only tests, docs that match code | "Done" keeps meaning something different in each session |

User stories for v1.0, most important first:

- As a **scene builder**, I want to give world2 a short phone video of a room and get a report that
  says which gates passed, so that I know whether the world is usable without reading logs.
- As a **scene builder**, I want a check that runs on my laptop before any GPU time is spent, so that
  a blurry or too-short capture is rejected in a minute, not after an hour of reconstruction.
- As a **researcher**, I want every reported number to name the run, the split and the settings it
  came from, so that I can reproduce it and trust the comparison.
- As a **researcher**, I want a failed gate to stay visibly failed until an ADR accepts it, so that
  the scoreboard never claims more than was measured.
- As a **simulation engineer**, I want to move, remove or add an object with a small edit file and
  get before/after rollouts from one command, so that I can compare layouts.
- As a **simulation engineer**, I want an edit that puts an object somewhere impossible to be
  flagged by the physics check and scored by the critic, so that bad edits do not pass silently.
- As a **viewer**, I want to open a folder or link in my browser, look around, play a rollout and
  drag an object, so that I can give feedback without installing anything.
- As a **maintainer**, I want one command that prints pass, fail, pending or exception for every
  gate, so that each session starts from the same picture of what is left.

User stories for the later releases:

- (v1.1) As a **scene builder**, I want to use the 360 camera footage I already recorded, so that I
  do not have to go back and re-record the place with a phone.
- (v2.0) As a **scene builder**, I want a world from the few photos I have of a place I cannot
  revisit, so that a missing capture does not end the project.
- (v2.0) As a **researcher** or **simulation engineer**, I want every part of a world labelled as
  observed or generated, so that an invented wall is never mistaken for a measured one.
- (v2.0) As a **viewer**, I want to switch on a view that shows which parts were generated, so that
  I know what I am looking at.

## 4. Scope by release

| Release | Theme | In | Out (moves to) |
|---|---|---|---|
| **v1.0** | One measured place | The capture → reconstruction → scene program → simulation → rendering → latent prediction → planning → evaluation pipeline that exists today, on Kaggle T4; closure of the audit (S1); a decision on blocked-motion detection (S2); object edits by file and command (S3); one team-captured scene end to end (S4); a static browser viewer with replay and move-edit export (S5). | 360 footage (v1.1); a second own-place scene, the metric-scale check and planning measured in an edited world (v1.1); few-view and single-image worlds (v2.0). |
| **v1.1** | The captures you already have | 360 footage as input (S6); a second own-place scene; a metric-scale check on each own-place scene; planning measured in an edited world; the P1 items left over from v1.0. | Few-view and single-image worlds (v2.0). |
| **v2.0** | Less capture | Worlds from a few photos (S7); worlds from one photo, completion of areas no photo saw, and provenance on everything generated (S8). | — |

Out of every release: the second non-goals table in §2; real-robot execution (potential spinoff,
§6); the retrospective list (§6); public hosting of an own-place world, which the owner has not
granted (ADR-025). No release is a public release, and no licence is chosen, until an ADR changes
that (ADR-026). Re-training the predictor after an edit is not scheduled.

## 5. Where the product stands (2026-12-12)

The acceptance reports `docs/results/<scene>.acceptance.json` (S1, made from the gate register
`configs/gates.yaml`: room, garden and simroom on 2026-12-12 at `f977b87`, `living_room` on 2026-12-04
at `3f2153a`) are the audited state; the counts below are theirs, and the README scoreboard is
generated from them. Nothing in this table accepts a step.

| Capability | Audited evidence | State |
|---|---|---|
| Acceptance reports (2026-12-12, UTC `generated.when`; commit `f977b87`, `main` after PR #17, clean tree) | room 23 pass · 0 fail · 2 pending · 2 exception (plus 7 logged: `M4.blocked_auroc` reads pass, `M4.blocked_motion` reads pending, `M2.settle_displacement` reads fail at 0.3844 m, and of the four S3 gates `S3.locality_psnr` reads fail); garden 18 pass · 0 fail · 5 pending · 1 exception · 13 not in scope (no refiner, no edit stage, no blocked-motion evaluation, no S4 gate; the logged `M2.settle_displacement` reads pass); simroom 3 pass · 0 fail · 1 pending · 1 exception · 34 not in scope; room has 5 not in scope (the S4 gates); every other verdict as on 2026-11-23 at `8f177d4` | room, garden and simroom **`pending`** (room `M6.report_regenerated` passes since the S1 closure: eval `-clean` v3 mounts `refiner_probe`). Waits on the owner: `M1.ply_opens` (attestation, room and garden), `M3.silhouette_alignment` (decision, every scene). `M0.check_green` passes on room and garden for `f977b87` (CI run 48950746406 on `main` green, `make check-record`) and counts only while that commit is HEAD at report time; the commit that carries these reports is already later, so the next report needs a new record. Waits on a GPU run: garden `M1.resume_steps`, `M1.resume_psnr`, `M3.throughput` |
| Reconstruction quality | room 31.87 dB / 0.937, garden 25.08 dB / 0.802 (gate 24 / 0.80) | met |
| Camera poses from COLMAP | 52/52 views, 0.98 mm / 0.017° median on the textured reference | met |
| Reconstruction resume | 0.1535 dB on independent prefixes (gate 0.1); 0.0108 / 0.0746 dB on a shared prefix | room `exception` (ADR-023, shared-prefix: 0.0746 dB; default 0.1535 dB fails as written, reported beside it); garden `pending` (no garden run) |
| Scene program | SimRoom recovery 7/8 = 87.5 % (gate 80 %); mask IoU 0.53 room, 0.58 garden (gate 0.5) | met |
| Object names | room 23 names (name_objects v7, step-2 run, size prior on); the spot check ≈ 21 right was made on the 24 names of v3; garden 28 names, ≈ 15 right | gate (≥ 6 names) met; precision uneven |
| Rollouts | byte-identical per seed; 1,000 × 64 frames in 1.587 GPU-h (gate 4) | met |
| Depth alignment | default smoothing: 8/20 views pass at 0.03 m spacing, worst 2.36 cm; committed dense profile (`eps2d=0.05`): 20/20, worst 1.745 cm, run v1 of `world2-synthetic-dense-alignment-simroom` at 70f0b10 with no override | `exception` (ADR-024, dense-profile) on the reference scene simroom; the default result fails and stays beside it |
| Latent predictor | 35.01 % better than copy-last at h=4 (gate 30 %); pose 6.52 cm (gate 30 cm) | met (room, rollout split) |
| Planning | room 20/20 vs executed A* 16/20; garden 20/20 vs 19/20 without re-localisation | met; garden M4 gates read split `legacy` in its report |
| Critic | AUROC 0.8578 on 30 unseen rollouts (gate 0.8); wrong-action 0.5844 | met; weak on wrong actions |
| Blocked-motion detection | closed-loop AUROC 0.237, recall 0/5 (`docs/runbooks/scene-reliability.md`); the register's logged gate `M4.blocked_auroc` reads the offline 0.9614 on room (pass) and is `pending` on garden (no blocked head) | **fails closed-loop** (outside the register; logged, not binding, ADR-013); subject of S2 |
| Refiner (optional) | LPIPS 0.364 vs 0.792 on 30 held-out clips | met on room; not run on garden |
| Shared capture registry | 22 captures registered, `verify --full` clean (ADR-020) | done |
| Object edit (S3) | room demo `-s3demo-v2` (move 26, remove 18), four logged gates: `S3.source_unchanged`, `S3.settle_penetration` (0.000106 m) and `S3.determinism` pass, `S3.locality_psnr` fails (37.81 dB against 40 dB `[estimate]`); critic on impossible edits AUROC 0.573 (interval 0.454–0.684, 23 valid pairs; `docs/03` §4.7) | built, on `main` since PR #3 (2026-11-23), not accepted; the locality gate fails and the critic result is negative |
| Own-place capture (S4) | `living_room` (the owner's clip of 2026-12-03): 16 pass · 1 fail · 6 pending · 1 exception · 9 not in scope; the binding `M4.planning` reads 0.0 from zero episodes (20 of 20 requested goals skipped); logged: `S4.registered_frac` 0.926 pass, `S4.real_reloc_position` 0.2242 m fail, `S4.gpu_hours` 2.254 of 6 pass | built, on `main` since PR #5 (2026-12-10), not accepted; report **`fail`**. ADR-048 (accepted 2026-12-11) rules ADR-044 part C; its build is on `main` since PR #13 and #16 (2026-12-12). The stored `living_room` report is unchanged and has no `M2.settle_displacement` row; ADR-048 accepts neither S4 nor a threshold |
| Browser viewer (S5) | S5-A1 … A9 met, A11 met at `91d6b75`, A12 met (2026-12-12, ADR-049); A10 (frame rate on the reference device) has no entry in `docs/results/viewer.json` | built, on `main` since PR #3 (2026-11-23), not accepted; A10 waits on the owner's bench |
| 360 footage input | `.insv` is refused at capture; an equirectangular `.mp4` would be read as a flat video | not built (v1.1) |
| Few-view and single-image input | `capture/vggt.py` is a stub that raises `NotImplementedError` (ADR-006); no completion step, no provenance field | not built (v2.0) |
| Repository | On `main` at `f977b87` (the merge of PR #17): `make check-record` green locally (Ruff, mypy, 1539 CPU tests passed, 1 deselected, `docs-check`); CI run 48950746406 green (`check (3.11)` and `check (3.13)` 1533 passed, 6 skipped, 1 deselected and `make e2e-cpu` green on each; `viewer` green) | met at `f977b87` (S1-A10); the record counts only while its commit is HEAD. CI has no `docs-check` step of its own, though `make test`, which CI runs, covers the same check through `tests/test_docs_sync.py` |

## 6. Roadmap

The M0–M6 milestone runs are done (`docs/04` §1; ≈ 21 of 35 planned GPU-hours used); which of
their gates pass is §5's subject. The owner approved the order of
steps 1–5 on 2026-11-09; this PRD keeps that order and adds an exit to each. Steps 6–8 were added
on 2026-11-14 (ADR-022, proposed). A spec carries the number of its step.

| Step | Release | Outcome | Spec | State | Exit (short form; the spec is binding) | Needs | GPU-h `[estimate]` |
|---|---|---|---|---|---|---|---|
| 1 | v1.0 | Audited baseline | `docs/specs/S1-audited-baseline.md` | built 2026-11-16, not accepted (S1-A11 pending gates open; S1-A10 met at `f977b87`); exceptions decided 2026-11-14 | acceptance report generated; the two failing gates shown as exceptions under ADR-023 and ADR-024, the second after one passing run from the committed dense profile; README and results pages regenerated; work committed, CI green | owner: attestation, silhouette decision | 0–0.5 |
| 2 | v1.0 | Scene reliability | `docs/specs/S2-blocked-motion.md` | naming and re-localisation audited; blocked motion open | detection meets its thresholds on untouched episodes, **or** the head is retired by ADR after a bounded attempt | step 1 | ≤ 4 |
| 3 | v1.0 | Object-edit demo | `docs/specs/S3-object-edit.md` | built 2026-11-18, on `main` since PR #3 (2026-11-23), not accepted (the four S3 gates are logged; room demo `-s3demo-v2`: `S3.locality_psnr` fails at 37.81 dB, the critic on impossible edits is negative at AUROC 0.573 over 23 valid pairs); ADR-029 … ADR-031 proposed, amendments (m)–(p) await the owner | move / remove / add from an edit file; one command; locality, physics and critic measured | step 1 | ≤ 2 |
| 4 | v1.0 | Own-place capture | `docs/specs/S4-phone-capture.md` | built and reviewed 2026-12-04, on `main` since PR #5 (`91d6b75`, merged by the owner 2026-12-10), not accepted: the owner's clip (two landscape clips, recorded 2026-12-03) ran capture to eval as `living_room`; acceptance `fail` (16 pass, 1 fail, 6 pending, 1 exception, 9 not in scope): the binding `M4.planning` reads 0.0 from zero episodes (20 of 20 requested goals skipped), and the logged `S4.real_reloc_position` fails at 0.2242 m. ADR-041 (accepted 2026-12-07) is the measurement record and accepts neither S4 nor a threshold; ADR-044 (in place of ADR-042) holds the contract changes: the owner accepted its B1 to B4 on 2026-12-09 (ADR-045), which accepts neither S4 nor a threshold, and its part C was ruled by the owner on 2026-12-11 (ADR-048, accepted, on ADR-047's write-up), which also accepts neither S4 nor a threshold and keeps every S4 gate logged; since ADR-045 the logged `S4.gpu_hours` is judged only on a complete sum. Since ADR-043 (2026-12-07) a zero-episode evaluation is not a measurement: a report made again from this evidence would read `M4.planning` `pending`; the stored report is kept | one team capture passes M1–M4 with only a new scene YAML; real-photo re-localisation measured | the owner's clip, recorded to the guide (S4 §5) | ≤ 6 |
| 5 | v1.0 | Browser viewer | `docs/specs/S5-browser-viewer.md` | built 2026-11-17, on `main` since PR #3 (2026-11-23), not accepted (S5-A1 … A9 met, A12 met since 2026-12-12, A10 pending: owner bench, A11 met on `main` at `91d6b75`, 2026-12-10); ADR-032 proposed, ADR-033 accepted by the owner on 2026-12-12 (ADR-049); the CI viewer job is on `main` and green (run 48950746406), and no owner review of it is recorded | bundle export; view, replay, move-edit export; frame-rate target met | step 3 (edit file format) | 0 |
| 6 | v1.1 | 360 footage input | `docs/specs/S6-360-footage.md` | not started; `.insv` refused at capture | a registered 360 capture passes M1–M4 with only a new scene YAML; hold-out by panorama frame; operator masked out | step 4 (capture path, pre-flight, registration gate); owner: which capture and export (§11 Q11) | ≤ 6 |
| 7 | v2.0 | Few-view worlds | `docs/specs/S7-few-view-worlds.md` | pose stub only (`capture/vggt.py`) | a world from ≤ 8 photos `[estimate]` withheld from each benchmark scene; coverage map; unknown floor blocked; quality reported against the dense reference; backend chosen by a T4 probe | steps 1 and 4; owner: §11 Q12, Q14 | ≤ 8 |
| 8 | v2.0 | Single-image worlds and completion | `docs/specs/S8-single-image-worlds.md` | not started | a world from one photo runs end to end on a T4; provenance on every Gaussian and object; structural gates pass; generated fraction reported; probe go/no-go by ADR | step 7; step 3 (hole measurement); owner: §11 Q13, Q14 | ≤ 12 |

Notes on sequencing:

- **Step 1 first, and it is small.** It gives every later step the report it is judged with.
- **Step 2 is time-boxed.** The spec fixes a budget and a rule for stopping, so an unresolved
  research question cannot hold the product steps.
- **The step 4 capture can be recorded now.** It needs no code, only the capture guide in S4 §5.
  Recording it early removes the one dependency that is outside the team's keyboard. The source
  is decided (ADR-025): a fresh phone clip of a room with nothing sensitive in view. A registered
  Insta360 flat clip is the second option. The clip was recorded on 2026-12-03 and the chain ran on it (S4 §7).
- **v1.0** is steps 1–5 at their exits plus the product-level definition of done (§8).
- **v1.1** is step 6 at its exit plus the requirements marked v1.1 in §7 (second own-place scene,
  scale check, planning in an edited world, the P1 items carried from v1.0).
- **v2.0** is steps 7 and 8 at their exits.
- **Releases exit in order.** A slice that does not depend on the open release may start early:
  the CPU slices of step 6 need nothing from step 4, while its real run needs step 4's capture
  path; the first slice of step 8 (fill after an edit) depends only on step 3.
- No deadline has been set (§11 Q6). Sizes, in working sessions `[estimate]`: step 1 one, step 2
  two to three, step 3 two to three, step 4 two plus the capture, step 5 three to four, step 6
  three to four, step 7 four to six, step 8 six to ten. Steps 7 and 8 are research-heavy; their
  sizes are the least certain numbers in this document.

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

Every requirement names its release in the **Rel** column. Within that release: **P0** the release
cannot ship without it · **P1** wanted in that release, and may slip to the next one without
holding it · **P2** not scheduled, but the design must not block it. A requirement moves between
releases only by ADR. "State" is as of 2026-12-12 (rows F1 to F3 as of 2026-12-04): what is built and measured, read from the acceptance reports and the specs' build-state tables. A state of "met" says the criterion holds on the named evidence; it accepts nothing.

### A. Build a world from a capture

| ID | Requirement | Rel | Pri | Acceptance criterion | State |
|---|---|---|---|---|---|
| FR-A1 | Accept a folder of photos or one `.mp4` (by path or by registry capture ID) and produce frames and `cameras.json` without benchmark poses. | v1.0 | P0 | Given a capture that follows the guide, when `capture` runs with only a new scene YAML, then ≥ 90 % `[estimate]` of the ingested frames are registered in one model and the manifest records the capture ID, hash and registered fraction. Below the threshold the stage fails and says why. | run on `living_room` (S4, 2026-12-04) with a new scene YAML only: `S4.registered_frac` 0.926 passes (logged); the capture stage measures lens distortion and undistorts the frames (S4 §6.3) |
| FR-A2 | Reconstruct a Gaussian splat of the place. | v1.0 | P0 | PSNR ≥ 24 dB and SSIM ≥ 0.80 on held-out views; `splats.ply` opens in SuperSplat. | PSNR and SSIM met on room and garden, and on `living_room` (27.63 dB / 0.930); the SuperSplat part is not shown: `M1.ply_opens` reads `pending` on all three (no owner attestation) |
| FR-A3 | A killed reconstruction resumes to the same result. | v1.0 | P0 | Same final step count, PSNR within 0.1 dB. | room `exception` (ADR-023, shared-prefix: 0.0746 dB; the default 0.1535 dB fails as written and is shown beside it); garden and `living_room` `pending` (no resume run) |
| FR-A4 | Produce `scene_program.json` v1 (objects, planes, names) and MJCF that loads and settles. | v1.0 | P0 | SimRoom: ≥ 80 % of objects at 3D IoU ≥ 0.5 with the right class. Real scene: ≥ 6 named objects and median proxy-vs-mask IoU ≥ 0.5. | met |
| FR-A5 | Object names are mostly right. | v1.1 | P1 | ≥ 70 % `[estimate]` correct on a fixed-ID spot check of at least 20 named objects per scene. | room ≈ 21/24; garden ≈ 15/28 |
| FR-A6 | Superseded. 360 footage is group H (v1.1); few-view input is group I (v2.0). | — | — | — | — |

### B. Simulate and render

| ID | Requirement | Rel | Pri | Acceptance criterion | State |
|---|---|---|---|---|---|
| FR-B1 | Rollouts are deterministic and physically sane. | v1.0 | P0 | Same seed and program hash → byte-identical `rollout.npz`; penetration ≤ 2 cm after a 2 s settle. | met |
| FR-B2 | One call renders aligned rgb, depth, proxy and segmentation. | v1.0 | P0 | Depth median absolute difference < 2 cm against the simulator on SimRoom. | `exception` (ADR-024, dense profile: 1.745 cm, 20/20 views); the default 2.362 cm fails as written and is shown beside it |
| FR-B3 | Rollout generation is fast enough to train on. | v1.0 | P0 | 1,000 rollouts × 64 frames within 4 GPU-hours. | met (1.587) |
| FR-B4 | Optional refiner for photoreal video. | v1.0 | P1 | Probe < 14 GB and < 8 s/step; LPIPS(refined) < LPIPS(proxy) on held-out clips. | met on room |

### C. Predict, plan and judge

| ID | Requirement | Rel | Pri | Acceptance criterion | State |
|---|---|---|---|---|---|
| FR-C1 | The latent predictor beats a copy-last baseline. | v1.0 | P0 | ≥ 30 % lower error at h=4 on rollouts never used in training. | met on room (35.01 %) |
| FR-C2 | The pose head tracks the robot. | v1.0 | P0 | < 0.3 m at the planning horizon. | met (6.52 cm) |
| FR-C3 | The planner reaches goals without reading the simulator's pose. | v1.0 | P0 | ≥ 50 % of 20 goals within 0.5 m, dead-reckoned, with executed A* reported beside it. Target ≥ 90 % on every scene `[estimate]`. | met on room (20/20); garden 20/20 on legacy weights; `living_room` `fail` in its stored report (0.0 from zero episodes; under ADR-043 a report made again reads `pending`, not measurable) |
| FR-C4 | The critic separates real from corrupted clips. | v1.0 | P0 | AUROC ≥ 0.8 on unseen rollouts. | met (0.8578) |
| FR-C5 | The position estimate does not count motion the world refused. | v1.0 | P0 | Detection meets the S2 thresholds on untouched episodes, or the head is retired by ADR and re-localisation carries the estimate. | S2 built, on `main` since PR #3, not accepted: the room evaluation ended with the exit `open` (probe pooled recall 0.2741, precision 0.0851), so the head is neither kept nor retired; `M4.blocked_motion` reads `pending` on room; ADR-035 proposed |
| FR-C6 | Garden numbers come from a clean rollout split. | v1.1 | P1 | Garden retrained with rollout-disjoint splits, or its numbers stay labelled "legacy split" wherever they appear. | legacy weights |

### D. Evidence and reporting

| ID | Requirement | Rel | Pri | Acceptance criterion | State |
|---|---|---|---|---|---|
| FR-D1 | One acceptance report per scene. | v1.0 | P0 | Each gate has a value, threshold, evidence file and hash, and one of `pass`, `fail`, `pending`, `exception`. Missing evidence is `pending`, never `pass`. Exit code is non-zero unless every gate is `pass` or `exception`. | built (S1): one report per scene under `docs/results/` for room, garden, simroom and `living_room` |
| FR-D2 | Public numbers are generated, not typed. | v1.0 | P0 | The README scoreboard and results pages are produced from the same run as the acceptance report and say the same thing. | built (S1): the README scoreboard and the results-page gate blocks are generated from the reports, and `make docs-check` fails on a stale block |
| FR-D3 | Learned-model numbers use honest splits. | v1.0 | P0 | Train and evaluation rollouts are disjoint and the split identity is in the manifest. | room done; garden legacy |
| FR-D4 | The repository is in a checked, committed state. | v1.0 | P0 | `make check` and `make e2e-cpu` green on a committed revision; CI green on Python 3.11 and 3.13. | met at `f977b87` (S1-A10): `make check-record` 1539 passed, `make e2e-cpu` green in CI, CI run 48950746406 green on 3.11 and 3.13 |

### E. Edit the world (S3)

| ID | Requirement | Rel | Pri | Acceptance criterion | State |
|---|---|---|---|---|---|
| FR-E1 | Move, remove and add objects through an edit file. | v1.0 | P0 | The edit applies to a copy; the source program and splat are byte-identical afterwards; object IDs stay stable. | built (S3); room demo: `S3.source_unchanged` passes (logged) |
| FR-E2 | One command shows the result. | v1.0 | P0 | Before/after programs, rollouts, renders, a side-by-side video and `metrics.json` from a single reproducible command. | built (`world2 edit`); room demo `-s3demo-v2` ran on a T4 |
| FR-E3 | Edits are local and honest. | v1.0 | P0 | Pixels outside the object's before and after footprints match the original at ≥ 40 dB PSNR `[estimate]`; never-seen area exposed by the edit is measured and reported. | room demo: 37.81 dB at the worst view, `S3.locality_psnr` fails (logged); hole fraction 0.00012 reported |
| FR-E4 | The edited world obeys physics. | v1.0 | P0 | Settles with penetration ≤ 2 cm; the edited rollout is deterministic. | room demo: 0.000106 m, `S3.settle_penetration` and `S3.determinism` pass (logged) |
| FR-E5 | The critic notices an impossible edit. | v1.0 | P0 measure, P1 threshold | AUROC ≥ 0.70 `[estimate]` between impossible and possible versions over ≥ 20 pairs. | measured, negative: AUROC 0.573 (interval 0.454–0.684) over 23 valid pairs on the room demo; risk, see §10 |
| FR-E6 | Planning in the edited world is measured. | v1.1 | P0 | A* and the latent planner reported on the edited scene with the unedited predictor. | not built |
| FR-E7 | Articulated edits (drawers, doors). The fill of never-seen areas this row used to carry is now FR-J2. | — | P2 | — | — |

### F. Own-place capture (S4)

| ID | Requirement | Rel | Pri | Acceptance criterion | State |
|---|---|---|---|---|---|
| FR-F1 | A team capture runs end to end. | v1.0 | P0 | Capture → report with only a new scene YAML; the M1–M4 real-scene gates pass. | run 2026-12-04 on `living_room` with a new scene YAML only; acceptance `fail`: `M4.planning` reads 0.0 from zero episodes (20 of 20 requested goals skipped) |
| FR-F2 | Bad captures are rejected early. | v1.0 | P0 | A CPU pre-flight check gives pass, warn or fail with a reason in under 2 minutes `[estimate]`, before any GPU stage. | built (`world2 capture-check`); 40 s to 209 s on the owner's four recordings, at most 52 s a clip |
| FR-F3 | The splat matches the real camera, not only its own renders. | v1.0 | P0 | Held-out real frames re-localise against the splat within 10 cm and 5° median `[estimate]`. | measured on `living_room`: 0.2242 m and 3.299° median; position fails, and the rendered control misses it too, so the miss cannot be put on the photos alone (ADR-041) |
| FR-F4 | Metric scale is checked. | v1.1 | P0 | One measured length in each own-place scene is within 10 % `[estimate]`. | not measured |
| FR-F5 | A second, different place. | v1.1 | P0 | Same gates on a second own capture. It may be the 360 scene of step 6. | — |

### G. Share the world (S5)

| ID | Requirement | Rel | Pri | Acceptance criterion | State |
|---|---|---|---|---|---|
| FR-G1 | Export a viewer bundle from existing artifacts. | v1.0 | P0 | Static files only; the bundle names the program hash it was built from. | built (S5); S5-A1 … A3 met |
| FR-G2 | View and replay in a browser. | v1.0 | P0 | The viewer shows the splat with object boxes and names and replays a recorded rollout in step with the recorded poses. | built (S5); S5-A4, A5, A7 and A9 met |
| FR-G3 | Propose an edit from the browser. | v1.0 | P0 | Moving an object exports an edit file in the S3 format; the bundle is never modified. | built (S5); S5-A6 and A8 met |
| FR-G4 | It is fast enough to use. | v1.0 | P0 | ≥ 30 frames/s at 1280 × 720 on the reference device and first frame within 10 s on a local network `[estimate]`. | built, not measured: S5-A10 waits on the owner's bench on the reference device; `docs/results/viewer.json` has no entry |
| FR-G5 | Public hosting; remove and add in the browser; robot rendered as a splat. Public hosting is of a benchmark scene only and needs an ADR that supersedes ADR-026 first; an own-place world is not hosted publicly (ADR-025). | v1.1 | P1 | — | — |

### H. 360 footage (S6, v1.1)

| ID | Requirement | Rel | Pri | Acceptance criterion | State |
|---|---|---|---|---|---|
| FR-H1 | Accept a stitched equirectangular `.mp4`, by path or by registry capture ID. | v1.1 | P0 | The capture stage detects the projection, or is told it, and produces pinhole frames and `cameras.json` in the existing format. No later stage needs to know the source was a panorama. | `.insv` refused; an equirectangular `.mp4` would be read as flat |
| FR-H2 | Cut pinhole views from each panorama with exactly known intrinsics. | v1.1 | P0 | On a synthetic panorama of SimRoom, each cut view matches the directly rendered view at ≥ 35 dB PSNR `[estimate]`. Views carry pinhole intrinsics with zero distortion. | not built |
| FR-H3 | Views cut from one panorama are posed together. | v1.1 | P0 | Under the rig constraint the views of a panorama share one centre exactly. Under the fallback the spread of their centres is reported and ≤ 2 cm median `[estimate]`. | not built |
| FR-H4 | Hold-out is by panorama. | v1.1 | P0 | No view of a held-out panorama is used in training; the split identity is in the manifest; a test fails on leakage. | not built; today's hold-out is by image index |
| FR-H5 | The operator and the stick stay out of the world. | v1.1 | P0 | A configurable mask and skip rule removes them; reconstruction ignores masked pixels; the masked fraction is reported. | not built; reconstruction has no mask support |
| FR-H6 | A 360 scene passes the same gates as a flat one. | v1.1 | P0 | Capture → report with only a new scene YAML; the M1–M4 real-scene gates pass; ≥ 90 % `[estimate]` of panorama frames are registered; ≤ 6 GPU-hours `[estimate]`. | not run |
| FR-H7 | The pre-flight check understands 360 footage. | v1.1 | P0 | It names the projection, does not refuse it, reports the pixel resolution of a cut view, and fails below a minimum `[estimate]`. | S4 pre-flight refuses 2:1 footage |
| FR-H8 | Read raw `.insv` directly. | v1.1 | P1 | The two fisheye images become pinhole views without a stitched export `[verify]`. | not built |

### I. Few-view worlds (S7, v2.0)

| ID | Requirement | Rel | Pri | Acceptance criterion | State |
|---|---|---|---|---|---|
| FR-I1 | Accept 2–12 photos `[estimate]` with no dense capture. | v2.0 | P0 | With `pose_source: feedforward` the capture stage gives frames, `cameras.json` and an initial point cloud. Pose error is reported after similarity alignment to the dense COLMAP reference. | stub (`capture/vggt.py`) |
| FR-I2 | A splat that holds up from few views. | v2.0 | P0 | PSNR, SSIM and LPIPS on held-out real views, overall and inside the observed region. It beats the dense-recipe trainer run on the same few views. | not built |
| FR-I3 | The world says what it did not see. | v2.0 | P0 | View counts per Gaussian and per floor cell; one "observed fraction" in the manifest and the report. | `coverage_grid` exists; nothing reads it for planning |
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

### Non-functional requirements

They hold in every release unless a release is named.

| ID | Requirement | Acceptance criterion |
|---|---|---|
| NFR-1 | Free-tier compute | Every GPU stage fits one Kaggle T4 session and resumes after a stop. A new scene from capture to report, refiner excluded, costs ≤ 6 GPU-hours for a dense or 360 capture, ≤ 8 for a few-view world and ≤ 12 for a single-image world `[estimate]`. This free path is the default and the reference for every gate, budget and published number; a paid GPU is a fallback outside the development plan, never a requirement (NFR-10, ADR-027). |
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

**v1.0 is done when**

1. a team-captured scene runs from capture to report with no code changes and passes M1–M4;
2. the acceptance report for every published scene has no `fail` and no `pending`;
3. every learned-model number comes from rollout-disjoint splits, or is labelled as legacy where
   it appears;
4. one command edits a scene and one command exports it to a browser viewer that meets FR-G4;
5. `README.md`, the results pages and `docs/03` agree with each other and with the reports.

*State against the acceptance reports (2026-12-12; annotation only, nothing here is ticked):*
item 1 is not met: the report of the team-captured scene `living_room` reads `fail` (`M4.planning` 0.0
from zero episodes), and its run was not free of code changes (two proxy sessions failed and were fixed
by the thin-floor path, a bounded-memory `main_cluster` and the overlap rule; ADR-041, ADR-044). Item 2 is not met: room
(2 pending gates), garden (5) and simroom (1) read `pending`, and `living_room` reads `fail` (1 fail,
6 pending). Item 3 holds by labels for the M4 gates, which read split `rollout` on room and
`living_room` and `legacy` on garden; it is not shown for room's `M5.lpips`, whose split reads
`unknown` (neither rollout-disjoint nor labelled legacy). Item 4 cannot be judged yet: the edit
and the export commands are built (S3, S5), but FR-G4 is not measured (S5-A10 waits on the owner's
bench). Item 5 holds for the generated parts (the README scoreboard and the results-page gate blocks
come from the reports, and `make docs-check` passes); the hand-written state in this document,
`CLAUDE.md` and the specs was brought up to the reports on 2026-12-12. For step 1, condition 5 is met
at `f977b87` (CI run 48950746406 green on 3.11 and 3.13).

**v1.1 is done when**

1. v1.0 is done;
2. a 360 capture from the registry runs from capture to report with only a new scene YAML and
   passes the same M1–M4 real-scene gates as a flat capture, with a hold-out that shares no
   panorama with training;
3. two own-place scenes exist, and each has a scale check within 10 % `[estimate]`;
4. planning in an edited world is reported (FR-E6);
5. every P1 item of v1.0 is done or moved to a named release by ADR.

**v2.0 is done when**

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

**Outside every definition of done:** real-robot execution (potential spinoff, §6) and the
retrospective list (§6). No release waits for either and no step is judged by either.

**Not done, whatever else is true:** scaffolding with no measured run; a gate that passes only with
an opt-in setting and no ADR; a number from a window-level split presented as held-out; a result
typed by hand; a remote job that finished but was not inspected; thresholds tuned on the episodes
that are then reported; a 360 result whose hold-out shares a panorama with training; a few-view or
single-image number quoted without its view count and generated fraction; generated content
presented as observed.

## 9. Success metrics

Leading metrics move with each run. Lagging metrics show whether the product exists.

| Metric | Baseline (audited) | Gate | Target (release) | Measured by |
|---|---|---|---|---|
| **Lagging** | | | | |
| Own-place scenes passing end to end | 0 | — | 1 (v1.0); 2 (v1.1) | acceptance report per scene |
| Gates failing as written | 3 (resume, depth, blocked motion) | 0 | 0, with ≤ 2 ADR exceptions `[estimate]` (v1.0). The two are accepted: resume (ADR-023) and depth (ADR-024) | acceptance report |
| Public pages that disagree with `docs/03` | 1 (README) | 0 | 0 (v1.0) | S1 consistency check |
| GPU-hours, capture → report, one scene | ≈ 2.5 first chain; clean chain not totalled | — | ≤ 6 dense or 360; ≤ 8 few-view; ≤ 12 single image `[estimate]` | sum of stage manifests |
| Elapsed time, capture → report | not measured | — | ≤ 1 working day `[estimate]` (v1.0) | manifest timestamps |
| Registered captures whose format the pipeline reads | at most 11 of 22 (flat `.mp4`); none run yet | — | 22 of 22 (v1.1; `.insv` after an export, or directly if FR-H8 lands) | registry report |
| Photos needed for a usable world | a dense capture (≈ 120–300 frames) | — | ≤ 8 `[estimate]` (v2.0); 1 with generation (v2.0) | S7 ladder report |
| Generated content shown without a label | — | — | 0 (v2.0) | S8 provenance check |
| **Leading** | | | | |
| Reconstruction PSNR / SSIM | 31.87 / 0.937 room; 25.08 / 0.802 garden | ≥ 24 / ≥ 0.80 | gate, on the own-place scene (v1.0) and the 360 scene (v1.1) | `recon/metrics.json` |
| Frames registered by COLMAP (own capture) | not measured | — | ≥ 90 % `[estimate]` (v1.0) | capture manifest |
| SimRoom object recovery | 87.5 % | ≥ 80 % | gate | `eval.acceptance` |
| Proxy-vs-mask IoU | 0.53 room; 0.58 garden | ≥ 0.5 | gate | proxy metrics |
| Name precision (spot check) | ≈ 88 % room; ≈ 55 % garden | — | ≥ 70 % `[estimate]` (v1.1) | fixed-ID review file |
| Predictor gain over copy-last, h=4 | 35.01 % | ≥ 30 % | gate | `jepa_train` metrics |
| Planning success | 20/20 room; 20/20 garden | ≥ 50 % | ≥ 90 % `[estimate]`, and ≥ executed A* (v1.0) | `plan_eval.json` |
| Position drift with re-localisation | 0.107 m room; 0.067 m garden | — | ≤ 0.15 m `[estimate]` (v1.0) | `plan_eval.json` |
| Critic AUROC, unseen rollouts | 0.8578 | ≥ 0.8 | gate | critic holdout |
| Critic AUROC, wrong actions | 0.5844 | — | tracked; ≥ 0.70 `[estimate]` | critic holdout |
| Blocked-motion recall, closed loop | 0/5 | — | per S2, or retired (v1.0) | S2 probe report |
| Depth alignment, SimRoom views passing | 20/20 committed dense profile (run v1, `exception`, ADR-024); 8/20 default | 20/20 | 20/20 on the committed dense profile, with the default-profile count beside it (v1.0, ADR-024). 20/20 on defaults is retrospective item RT-1 | render alignment report |
| Edit locality (PSNR outside footprint) | not measured | — | ≥ 40 dB `[estimate]` (v1.0) | S3 `metrics.json` |
| Real-photo re-localisation error | 0.2242 m / 3.299° median on `living_room` (2026-12-04; the rendered control misses the position limit too, ADR-041) | — | ≤ 10 cm / 5° median `[estimate]` (v1.0) | S4 report |
| Viewer frame rate / first frame | not measured | — | ≥ 30 fps / ≤ 10 s `[estimate]` (v1.0) | S5 smoke test |
| CPU checks | 489 tests pass, lint and `docs-check` clean (2026-11-16, locally; ≈ 2 minutes for the tests alone); CI not yet run | green | green; `make check-fast` under 2 minutes (ADR-040; on `main` at `9ca062d`, 2026-12-11: 46 s and 45 s for 1189 of 1418 tests; at `9b66c11`, 2026-12-10: 41 s and 40 s for 1171 of 1400 tests; at `91d6b75`, 2026-12-10: 39 s, 38 s and 37 s for 1151 of 1380 tests, and 38 s without Node; earlier 72 s, 40 s and 40 s for 1111 tests on 2026-12-07, machine loaded, on the integration branch that PR #5 merged) | `make check`, `make check-fast`, CI |
| Scale error, own-place scenes | not measured | — | ≤ 10 % `[estimate]` (v1.1) | S4 scale check |
| Planning success in an edited world | not measured | — | reported (v1.1) | S3 `metrics.json` |
| Panorama frames registered | not measured | — | ≥ 90 % `[estimate]` (v1.1) | S6 capture manifest |
| Panorama view round trip (synthetic) | not measured | — | ≥ 35 dB `[estimate]` (v1.1) | S6 CPU test |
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
| The first own capture fails COLMAP or reconstructs badly | G1 slips | Capture guide and CPU pre-flight (FR-F2); record two takes; `sequential` matcher for video |
| Phone and action-camera lenses are distorted and the pipeline assumes a pinhole | Blurry splat, biased poses | S4 makes undistortion an explicit requirement and measures it `[verify]` |
| At least 11 of the 22 registered captures are 360 footage, unsupported until v1.1 | The registry holds little that step 4 can use | Record a fresh phone clip for step 4 (first choice, ADR-025). A registered Insta360 flat clip is the second option; it is wide-angle and depends on the lens work in S4 §6.3. S6 brings the 360 captures in for v1.1 |
| The critic cannot judge edits (wrong-action AUROC is 0.58) | FR-E5 fails | Measure first, set the threshold by ADR; the physics check carries plausibility meanwhile |
| The predictor is stale after an edit | Latent planning degrades in the edited world | Measured as FR-E6; A* on the edited grid is the reference; retraining is out of scope |
| The blocked-motion question absorbs the schedule | Steps 3–5 wait | S2 fixes a budget and a stop rule |
| A browser splat library cannot move objects fast enough | FR-G2, FR-G4 fail | S5 starts with a one-day bake-off against the frame-rate target |
| Two weeks of work exist only as uncommitted files on one disk | Loss or tangled history | S1 commits it; the owner's go-ahead is the only blocker |
| Kaggle is unreachable from the dev environment (DNS failures on 2026-11-12/13) | Remote runs stall | Launch scripts are kept ready to run from the owner's machine (`docs/02`) |
| Own-place captures show private spaces or people | Privacy | Decided 2026-11-14 (ADR-025): private datasets only; a room with nothing sensitive in view while the free hosted GPU is used; no image of the place in git; public hosting not granted. A place that fails this test is not captured during development; it waits for production under a paid contract (ADR-027, NFR-10) |
| A paid GPU turns into a requirement, or into a cost of development | G5 (free and reproducible) erodes; spend nobody planned | ADR-027, NFR-10: not in the development plan; taken up only when the specs or performance of the T4 cannot satisfy a GPU need of the product, recorded by ADR with a cost cap, or in a commercial project under its paid contract (ADR-028). The free T4 stays the default and the reference; no gate, budget or published number depends on the paid path |
| Stitch seams and parallax close to a 360 camera break feature matching (v1.1) | Poor registration, ghosted splat near the operator | The 360 guide keeps things ≥ 1 m away; reprojection error is reported by view direction; a rehearsal on a registered clip comes before any new recording (S6) |
| No feed-forward geometry model fits a T4, or its licence forbids the intended release (v2.0) | Step 7 has no backend | Probe and ADR before any build; licence check first; fallback is COLMAP on the few views with depth priors (S7) |
| No generative backend passes the T4 probe (v2.0) | Step 8 cannot reach one-photo worlds | Build order starts with fill after an edit, which is useful alone; stop rule and owner decision (§11 Q13) |
| Generated geometry is mistaken for measured geometry (v2.0) | Wrong decisions made on invented walls | Provenance is P0 and a schema field (FR-J1, FR-J6, NFR-8) |
| v2.0 is research-heavy and absorbs the schedule | v1.0 and v1.1 never close | Releases exit in order; steps 7 and 8 are time-boxed; their targets are set after the first measurement |
| The spinoff pulls requirements into the main line | Scope grows without a release owning it | §6 rule: no requirement is justified by the spinoff alone |

Dependencies on the owner: the step-4 clip, which the owner records in a room with nothing sensitive in view
(the source and the private upload were decided on 2026-11-14, who records on 2026-11-16); a
reference device (step 5); the choice of 360 capture and an `.insv` export (step 6); the compute
rule and the stance on model licences (steps 7–8). A public demo of any scene would first need an
ADR that supersedes ADR-026. A paid GPU needs its own ADR and the owner's approval of the spend
each time (ADR-027); no release waits for one. The step-4 clip was recorded on 2026-12-03, and S4 is on `main` since
PR #5 (merged by the owner on 2026-12-10); its acceptance waits on the owner. The owner ruled on ADR-044 part C on
2026-12-11 (ADR-048); for its drivable-floor ruling (C3 E) the CPU check sampled 2 of 20 goals,
so E is not built and option B (a coverage setting for this place) is built and not run (ADR-048's notes of
2026-12-12); its GPU run waits on the owner's word.

## 11. Open questions

All for the owner. **Blocking** means the named step cannot exit without the answer. Q3, Q4, Q5
and Q9 were answered on 2026-11-14, and Q16 and the rest of Q4 on 2026-11-16. Their rows stay, so
that references to them still resolve; the last column then holds the answer.

| # | Question | Blocks | Default if unanswered, or the answer |
|---|---|---|---|
| Q1 | Are the scene builder and the researcher the right primary personas? | — | Yes |
| Q2 | Are the `[estimate]` targets in §7 and §9 acceptable? | each step's exit | Used as written, then confirmed by ADR at the step exit |
| Q3 | For the two failing gates: fix, or accept the exceptions proposed in S1 §6? | — (answered) | **Answered 2026-11-14.** Both exceptions accepted: resume on the shared-prefix protocol (ADR-023), depth on the committed dense profile (ADR-024). Per-asset smoothing is later work: retrospective item RT-1 (§6). *Since 2026-11-16 both read `exception` in the acceptance reports, with the default result beside each (`docs/03` §2).* |
| Q4 | Which capture for step 4: a fresh phone clip recorded to the guide, or one of the flat 3840 × 2176 clips already registered (for example `VID_20260819_110911_00_004`, 159 s) `[verify]`? 360 support is now planned as v1.1 (S6); see Q11. | — (answered) | **Answered 2026-11-14 (ADR-025) and 2026-11-16 (ADR-027).** First choice: a fresh phone clip recorded to the guide. Second option: a registered Insta360 flat clip. The owner records the clip and chooses the room, with nothing sensitive in view |
| Q5 | May the capture be uploaded to a private Kaggle dataset? May any own-place world be hosted publicly? | — (answered) | **Answered 2026-11-14 (ADR-025).** Private upload: yes. No image of the place in git. The room is chosen with nothing sensitive in view while the free hosted GPU is used. Public hosting of an own-place world: not granted. The stricter, paid path first planned to follow step 4 is no longer scheduled: a place that fails the test waits for production under a paid contract (ADR-027, NFR-10) |
| Q6 | Is there a date or a demo that any release must meet? | — | No deadline |
| Q7 | Garden: retrain on a clean split (≈ 2–3 GPU-h `[estimate]`) or keep it labelled legacy? | — | Keep labelled. *Open; as of 2026-11-16 the garden acceptance report labels its four binding M4 gates split `legacy`.* |
| Q8 | Which device is the viewer's reference device? | step 5 | The owner's laptop |
| Q9 | Is v1.0 a public release? If so a licence and a sanitising pass are needed. | — (answered) | **Answered 2026-11-14 (ADR-026).** No. No licence is chosen and the repository stays private. Later releases inherit this until an ADR changes it |
| Q10 | Is the release plan right (v1.0 steps 1–5, v1.1 step 6, v2.0 steps 7–8), and is the v1.1 P0 set right (360 input, second own-place scene, scale check, planning in an edited world)? | — | As written |
| Q11 | Which registered 360 capture is the v1.1 scene? Will the owner export `.insv` files to stitched `.mp4`, or must direct reading (FR-H8) be P0? | step 6 | A registered equirectangular `.mp4`; `.insv` by export |
| Q12 | Few-view: how few photos must give a usable world, and what counts as usable? | step 7 exit | ≤ 8 photos; thresholds by ADR after the first ladder measurement |
| Q13 | Single image: must every stage stay on a free T4, or may the one-off generation stage use a larger GPU if nothing passes the probe? (ADR-027 and ADR-028 give the rule under which a paid GPU may be used during development: the specs or performance of the T4 cannot satisfy a GPU need of the product, recorded by ADR with a cost cap. Whether a release may depend on a paid GPU for step 8 is still this question.) | step 8 | T4 only; if nothing passes, re-scope by ADR |
| Q14 | Are model licences that forbid commercial use acceptable for v2.0? (Linked to Q9, now answered: no release is public, ADR-026. Since 2026-11-16 production means a commercial project that applies the product, ADR-028: a feature built on such a model could not be used in one.) | steps 7, 8 | Research-only licences accepted while the release is not public; recorded per model |
| Q15 | Real-robot spinoff: is it wanted, on what hardware, and who owns safety? | — (not a release) | Not started; recorded only |
| Q16 | Paid compute option (NFR-10; called "private compute option" until 2026-11-16): which release and priority, what cost cap per scene, which GPU, and where the capture and its outputs are kept and for how long? | — (answered) | **Answered 2026-11-16 (ADR-027, ADR-028).** No release, no build work and no spend in the development plan; P2. Taken up only when the specs or performance of the T4 cannot satisfy a GPU need of the product (its own ADR, with a cost cap), or in production, meaning a commercial project that applies the product, under its paid contract. Cap, GPU and hosting tier are set then; the figures in S4 §6.8 stay as notes `[estimate]`. Data on storage in the owner's account, removed when the run ends |

## 12. Changing this document

- A new or changed gate, target or priority is an ADR, then an edit here and in `docs/03`.
- A requirement moves between releases only by ADR. Steps 6–8 exit under the same rule as steps 1–5
  (§8).
- When a step exits, update §5, §6 and the "State" columns in §7 from the acceptance report.
- Resolved `[estimate]` tags are removed in the same commit as the ADR that settles them.
