# CLAUDE.md — world2 project memory (read this first)

**world2** is a *customized world model*: from photos/video of one real place it builds an explicit,
persistent, editable 3D world (Gaussian splat + scene program), simulates it with MuJoCo, renders
photoreal video from the splat itself, and learns a JEPA latent predictor on the world's own rollouts
for planning and plausibility scoring. It is our open-source answer to **Mundo** (NTU MMLab + ACE
Robotics, Oct 2026): same split (proxy world · scene program · simulator · renderer), but the
renderer is the splat (diffusion is an optional, gated refiner), the analysis-by-synthesis loop is
quantitative (mask IoU), and a JEPA layer gives fast latent planning. Compute target: Kaggle T4.

## Current phase

**Last updated** — 2026-12-28 (review fixes merged, ADR-075 accepted by ADR-076)

- **Integration.** Local `make check-record` (1,915 passed, 6 deselected) and [CI run 50638252068](https://github.com/shengvic/world2/actions/runs/50638252068)
  cover `fbfe7aaf4e78`, including Python 3.11, 3.13 and the viewer. Room has 24 binding
  passes, Garden 22 and SimRoom three. All three await the shared owner silhouette decision.
  The later report commit records the tested revision. Always refresh M0 for a new HEAD.
  The export-only rehearsal merged as `e10492e07677` ([PR #29](https://github.com/shengvic/world2/pull/29), 2026-12-27).
  Local `make check` (2,111 passed, 6 deselected), [CI run 52136736592](https://github.com/shengvic/world2/actions/runs/52136736592)
  and the check record cover that commit. The stored reports still refer to `fbfe7aaf4e78`.
  The review fixes of PR #31 to #37 merged as `17b59bffa0f9` (2026-12-28). The local check (2,466 passed,
  6 deselected), [CI run 52298484720](https://github.com/shengvic/world2/actions/runs/52298484720) and the check record
  cover that commit. A later commit needs its own record before a new report.
- **S6 Sprint 1.** [Synthetic extraction](docs/specs/S6-360-footage.md#63-cutting-views)
  passed. `world2 cut-views` writes private crops, masks and source identities. `--verify`
  replays them.
- **S6 Sprint 2.** The [private T4 check](docs/results/s6-sprint2.md) passed all 55 cases
  on `5e9e7b29cd56`. The 105 training and 15 validation panoramas shared no source.
  Changing excluded pixels left fitted values and scores unchanged. A different split
  blocked reuse of checkpoints and fitted weights. Poses were supplied.
- **S6 Sprint 3.** [Private CPU rehearsal](docs/results/s6-sprint3.md) on `23def16f3b14`
  passed 34 tests and solved 96 synthetic views from eight translated positions.
  Each set of 12 views shared a centre. The withheld metre measured 1.000064 m.
  Two of 28 observation pairs had too little parallax to judge scale (ADR-071).
  [S6 §7](docs/specs/S6-360-footage.md#7-acceptance-criteria) has **9/14 checked**
  (A1–A8 and A13). No field clip was submitted. A9 needs a registered export,
  permission, measured height, a withheld length and opening references with
  tolerances (Q11). A10–A12 and A14 need the full run, measurements, report
  and reviewed private handoff.
- **S6 Sprint 4.** The [synthetic handoff](docs/results/s6-sprint4.md)
  links nine manifests, the independently checked scale, requested coverage and
  two S5 replays. Use `world2 check-installation` on the private folder before
  review. Only aggregate diagnostics can be considered for publication.
  Field acceptance and both owner reviews stay open.
  The [runbook](docs/runbooks/kaggle-run.md#s6-capture-rehearsal) covers isolation.
  `world2 rehearse-export-only` tests a tagged MP4 with a known export digest
  and unavailable original. Keep the resulting experiment local and outside A9.
  Its working copies stay inside the private workspace. Delete that workspace
  after a killed run.

- **Garden.** The [private T4 checks](docs/results/mipnerf360_garden.verification.md) passed
  on the normal Garden settings. The independent interruption gap was 0.05946 dB and
  the largest ADR-023 gap was 0.03992 dB. The 1,000 × 64 workload on the original proxy v2
  used 1.40491 GPU-hours. The updated Garden report has 22 binding passes, zero failures,
  one pending shared silhouette review and one depth exception. Keep the GPU job source
  snapshot separate from the commit of the acceptance report. The original
  recon v1 approval stands. The restart job retained metrics and logs only.
  The later phone reconstructions still await their own PLY decisions.

- **SimRoom.** The [new direct evidence](docs/results/simroom.md) has median IoU 0.992 on
  64 saved frames, zero missing or extra masks, 8/8 objects recovered and all 1,000 object
  samples correctly assigned. The [diagnostics](docs/results/simroom.surfaces-comparison.json)
  also retain one extra pixel on the original poses. Only SimRoom uses signed face normals.
  Cached rollouts and downstream features track the actual input tensors. Preserve the prior
  acceptance archive. The owner approved the new direct file on 2026-12-29 (ADR-051,
  `configs/attestations.yaml`). The approval covers those exact bytes and no real capture.
  The new PLY review stays pending.

- **Capture priority (ADR-052).** Start with managed 360°, then guided phone capture.
  The owner accepted ADR-053 on 2026-12-16 ([ADR-054](memory/DECISIONS.md#adr-054--adr-053-accepted-installation-and-pilot-exits-accepted-2026-12-16)).
  Keep the second room and viewer variants on hold pending an independent comparison
  of original v3 object 20 (date: owner to set) and an owner decision. Preserve the closed
  campaign. The owner separately requested r1217, r1218 and t1218 on the same clips.
- **Compute preference (owner, 2026-12-15).** Use private Kaggle jobs for heavy work, with
  free T4 for GPU stages and CPU workers for large CPU runs. Keep the M1 Pro for orchestration,
  focused checks and [lightweight review](docs/runbooks/kaggle-run.md#review-a-completed-run-on-a-busy-mac).
  S5-A10 still measures regular Chrome on this Mac. The completed campaign stays closed.
- **2026-12-18 guided planning (ADR-060 to ADR-062).** The [paired test and full t1218 run](docs/results/living_room.t1218.md)
  reached 20/20 on the original r1218 panel and on the fresh T4 reconstruction.
  Only `living_room` enables `jepa_plan_eval.route_guidance`. It uses the known start
  and issued commands to constrain the first action before CEM scoring. Direct steering
  also reached 20/20 in fewer commands. Keep C3 B (0.005, ADR-054 D2) explicit.
  COLMAP registered 551/610 frames. Median IoU was 0.58958 at fit and export.
  CLIP named 9/72 objects. All 33 outputs verified. Binding counts were 21 passes, no
  failures, two pending reviews and one exception. Keep the new PLY review pending.
  The shared silhouette review closed on 2026-12-29. Preserve the archived reports. The separate
  photo retry check reached both limits on 40/40 paired and 27/29 remaining t1218 views.
  Metric functions restore predictor mode on exit. Verify both sides of a paired
  comparison use the same mode and attention settings. The standard unguided stage
  preserves S2's unfused attention for its critic and planning calls. The separate
  [three-stage repeat](docs/results/living_room.t1218.md#repeating-the-corrected-stages)
  matched all 512 evaluation-mode commands. All four variants again reached 20/20.
- **2026-12-18 real photos (ADR-059).** The [r1218 replay](docs/results/living_room.localization.md)
  found repeated direction changes on goals 3, 4 and 18, even with true poses.
  That planner reached 17/20. Turning first reached 20/20 in the A* diagnostic.
  Only `living_room` selects `reloc_real.search: sift_depth`. The private T4 check
  passed both logged limits on the same 40 photos and on the other 31 separately.
  These are local corrections relative to COLMAP in one capture. Keep PLY review pending.
- **2026-12-18 full S4 run (ADR-058).** The [r1218 comparison](docs/results/living_room.r1218.md)
  uses one panel for all four planner variants. Enabling `jepa_plan_eval.fill_missing_goals`
  on `living_room` brought both corrected r1217 draws from 18/20 to 20/20. The fresh T4
  proxy had 20 distinct starts and destinations on the first draw. The planner completed
  all 20 and reached 17 with C3 B (0.005, ADR-054 D2). The default cut admitted no pair.
  Restart gaps were zero, both IoUs were 0.57560 and CLIP named 14/80. All 33 outputs
  verified. The comparison has 21 binding passes, zero failures, two pending reviews
  and one exception. Keep the r1218 PLY review pending. The shared silhouette review
  closed on 2026-12-29. Preserve all previous reports, evidence maps and attestations.
- **2026-12-18 floor check (ADR-057).** The [r1217 component replay](docs/results/living_room.floor.md)
  enabled `proxy.verify_floor_candidate` for `living_room` only. The private Kaggle CPU proxy
  scored 0.55996 at fit and export. CLIP named 13/82. Two IDs shared all crops. Both corrected
  proxies sampled 18/20 under C3 B (0.005, ADR-054 D2). The 50-attempt cap exhausted two
  requests. Those measurements keep the original sampler. No learning or
  driving results transfer to the corrected geometry.
- **2026-12-17 full S4 run.** The owner requested [r1217](docs/results/living_room.r1217.md)
  on private Kaggle T4 with both phone fixes. All ten stages and the isolated workload
  finished. Five receipts and 33 declared outputs verified. The new solve registered
  549/610. Restart gaps were zero. Both median IoUs were 0.49959545 and 0/19 objects
  were named. Both gates failed. C3 B (0.005, ADR-054 D2) reached 20/20 in a single
  0.88 m² region. That result belongs to the original high floor.
  Keep the new PLY review pending and all earlier evidence separate.
- **2026-12-17 checks (ADR-056).** The [phone repairs](docs/results/living_room.repair.md)
  cleared restart quality and mask IoU on the second capture solve through proxy. T4 gaps were
  zero. Median fit and export were both 0.53420 on the new reconstruction. Keep the new PLY
  pending and both prior reports intact. The private diagnostic runs are complete.
- **2026-12-15 update.** [Current verification record](docs/runbooks/living-room-verification.md).
  The single private campaign `f1214` finished. All five receipts and 33 declared outputs verified.
  The frozen phone chain reached 14/20 goals on C3 B. Throughput passed at 1.623 allocated GPU-hours.
  The candidate fails restart quality (0.33380 dB) and mask IoU (0.49436). The owner explicitly
  left the rebuilt PLY pending. Keep the [comparison](docs/results/living_room.campaign.json) separate
  from the first phone report. The owner has no separate measurements yet. Use the R sheet for
  object 20 first. Keep the original edit on 64 as a simulation test.
  ADR-050 fixes directional appearance at the world-frame change. Rebuild downstream from recon.
  ADR-051 records Q8, the three original PLY approvals and the binding direct silhouette review.
  The room split for `M5.lpips` is `rollout`. The earlier session summaries below describe their own runs.
- **Audited baseline (S1 built, 2026-11-16; not accepted):** the gate register `configs/gates.yaml` and
  `world2 acceptance` give one report per scene, `docs/results/<scene>.acceptance.json`; the README scoreboard and the
  results-page gate blocks are generated from them (`make docs-check`). A previous review
  on 2026-12-14 at `1f834eb` included working-tree changes. Those archived results read
  `pending`: room 23 pass · 0 fail · 2 pending · 2 exception · 5 not in scope (the S4 gates; its page is built from
  the clean eval kernel `shengruan/world2-eval-mipnerf360-room-clean` v3, which mounts `refiner_probe`;
  `M6.report_regenerated` passes; 7 logged gates: `M4.blocked_auroc` passes, `M4.blocked_motion` is pending,
  `M2.settle_displacement` fails at 0.3844 m, and of the four S3 gates `S3.locality_psnr` fails); garden 18 pass · 5
  pending · 1 exception · 13 not in scope (no refiner, no edit stage, no blocked-motion evaluation, no S4 gate; the
  logged `M2.settle_displacement` passes); simroom 3 pass · 1 pending · 1 exception · 34 not in scope. Exceptions:
  `M1.resume_psnr` (ADR-023, shared-prefix, 0.0746 dB vs default 0.1535 dB) and `M3.depth_alignment` (ADR-024,
  dense-profile run v1, 20/20 views, 1.745 cm vs default 2.362 cm). The original PLY checks closed on 2026-12-14.
  The direct SimRoom review remains open. The clean reports above supersede
  all three earlier counts. The earlier review used the `make check-record` result for `f977b87` from CI run
  48950746406 (the push to `main`; the records for `9ca062d`, `9b66c11`, `91d6b75` and `8f177d4` are kept as
  `out/validation/check-record.<commit>.json`); it counts only while that commit is HEAD at report time, so a later
  commit needs a new record, and the commit that carries these reports is already later. Room blocked motion fails
  closed-loop (AUROC 0.237, recall 0/5; outside the register; logged, not binding, ADR-013; measured again by S2,
  below), while the register's logged gate `M4.blocked_auroc` reads offline 0.9614 pass; garden M4 gates are split
  `legacy`. Earlier checks on `f977b87` (2026-12-12): `make check-record` passes 1539 CPU tests (1 deselected; 511.17 s
  of pytest); CI run 48950746406 on `main` is green (`viewer`, `check (3.11)` and `check (3.13)` succeed, 1533 passed,
  6 skipped, 1 deselected and CPU e2e green on each Python). INT-1 measured `make check` at a median 745 s wall; its
  pytest time (median 425 s, 376 s at best) is 3 to 4 times the 2-minute limit of NFR-2. `make check-fast` is the
  edit loop and carries NFR-2's limit (ADR-038, accepted with corrections by ADR-040 on 2026-12-07): on `main` at
  `9ca062d` (2026-12-11) 45 to 46 s wall for 1189 of 1418 tests; at `91d6b75` (2026-12-10) 38 s with no Node on
  `PATH`, so S5-A11 is met (earlier timings: `memory/SESSION_LOG.md`). `make check`, `make test`, `make check-record`
  and CI stay the full suite. Build state per criterion: `docs/specs/S1-audited-baseline.md` §7.1. S2, S3, S4 and S5
  are on `main` (below). Merges by the owner, none of which accepts a spec: PR #3 (`int/v1.0`, 2026-11-23; accepts
  ADR-036, ADR-037) and PR #4 (two test defects, `main` = `8f177d4`); PR #5 (`int/s4-adr-038-039`: S4, the check-fast
  tier, the M0 check record and the evaluation fixes of ADR-040, 041, 043 and 045; 2026-12-10, `main` = `91d6b75`);
  PR #6 to PR #10 (2026-12-10 and 11: the check records for `91d6b75`, `9b66c11` and `9ca062d` with the reports made
  with them, and two rounds of deferred review findings, the second proposing ADR-046); PR #11 (session log) and
  PR #12 (ADR-047, proposed), both 2026-12-11. On the owner's word of 2026-12-12 the orchestrator merged PR #15
  (longer limits for two `eval_run` tests), #13 (ADR-048 and its build), #14, #16 (ADR-048 C3 B) and #17, in that
  order (`main` = `f977b87`, tree identical to `3c0b25b`'s; no spec accepted); no PR is open.
  GitHub deletes a branch when its PR is merged (`delete_branch_on_merge`, since 2026-12-10); the spec branches and
  `codex/new-approach` are gone, and their tips are in `main`'s history.
- **S2 blocked motion (built and reviewed 2026-11-18, branch `s2/blocked-motion`; on `main`, not accepted):**
  plan `docs/superpowers/plans/2026-11-16-s2-blocked-motion.md`, Tasks 1–10, F1–F4, C1, final review, one fix
  wave, re-review clean. The room evaluation (80 goals, frozen profile) ended with the exit `open`,
  `closed: null`: `head` 79/80, `nohead` 78/80, executed A* 73/80; the head's probe is far below the keep
  limits (pooled recall 0.2741, precision 0.0851; reverse recall 0.0) and `nohead` reaches one goal fewer, so
  the head is neither kept nor retired and no default changed (`docs/03` §4.5.1). The logged gate
  `M4.blocked_motion` reads `pending` on the room (not binding) and is not in scope elsewhere. ADR-035 is
  proposed. GPU: 2.2444 session wall hours of the 4.0 h ceiling (4.4889 allocated hours on two T4s; the ceiling
  counts session wall hours, ADR-054).
- **S3 object edit (built and reviewed 2026-11-18, branch `s3/object-edit`; on `main`, not accepted):** plan
  `docs/superpowers/plans/2026-11-16-s3-object-edit.md`, Tasks 1–9, final review, one fix wave, re-review
  approved. The four S3 gates are in the register, logged (not binding until an ADR), and read the demo edit
  by name (`edits.demo.gates.*`). Room demo `-s3demo-v2` (move 26, remove 18): locality 37.81 dB fails 40 dB
  `[estimate]`; the critic on impossible edits is negative (AUROC 0.573, interval 0.454–0.684, 23 valid
  pairs; `docs/03` §4.7). ADR-029, ADR-030 and ADR-031 are proposed; spec amendments (m)–(p) await the owner.
  GPU: 0.989 allocated T4 hours of the 2.0 h ceiling.
- **S5 browser viewer (built and reviewed 2026-11-17, branch `s5/browser-viewer`; on `main`, not accepted):**
  `world2 viewer export` writes a viewer bundle `world2.viewer-bundle/1`, the web app under `viewer/` shows the
  splat, object boxes and names, replays rollout tracks, previews and exports an edit file `world2.edits/1`, and
  `world2 viewer serve` binds `127.0.0.1` only (`docs/runbooks/viewer.md`). ADR-032 is proposed. The owner
  accepted ADR-033 (the splat library: Spark) on 2026-12-12 (ADR-049), so S5-A12 reads met; it accepts neither S5
  nor ADR-032. ADR-033's two unmeasured claims about the runner-up PlayCanvas were measured on SimRoom that day and
  neither holds as written (it renders every frame by default; its camera takes an adapter from public properties);
  the acceptance was made with that note in hand.
  S5-A10 met on 2026-12-14 at 59.88 fps, 2.852 s and 47.1 MB. The CI viewer job (`.github/workflows/ci.yml`) is on
  `main` and green (run 48950746406); no owner review of it is recorded.
- **S4 own-place capture (built and reviewed 2026-12-04, final review and one fix wave 2026-12-05, branch `s4/phone-capture` in
  `.worktrees/s4-phone-capture`, removed 2026-12-10; on `main` since PR #5 (2026-12-10), not accepted):** plan
  `docs/superpowers/plans/2026-11-16-s4-phone-capture.md`, Tasks 1–12. Scene `living_room`: the fourth recording of
  the owner's living room (two landscape clips at chest
  height, 2026-12-03; owner's privacy statement of that day), run on the free T4; acceptance `fail` (16 pass,
  1 fail, 6 pending, 1 exception, 9 not in scope; page `docs/results/living_room.md`, numbers only). The binding
  `M4.planning` reads 0.0 from zero episodes: no episode ran (20 of 20 requested goals skipped), because under
  1 m² of free floor is left at the stage's clearance. The logged `S4.real_reloc_position` fails (0.2242 m
  against 0.1 m `[estimate]`; the rendered control misses too, 0.2316 m); since ADR-048 (C2 B) a report made again
  from the same evidence reads it `pending` ("control misses the limit"), and the stored report keeps `fail`. The
  passing M4 gates were measured on
  rollouts confined to small pieces of floor; `M2.mjcf_settles` passes while object 51 moves 1.489 m and object 25
  0.114 m during the settle. GPU: `S4.gpu_hours` 2.254 of 6; beside it, two failed proxy sessions took 0.2872 h,
  fixed by the thin-floor path, a bounded-memory `main_cluster` and the overlap rule. ADR-039 (proposed) was split
  on 2026-12-07 and its text kept: ADR-041 (accepted) is the measurement record of this run and accepts neither S4
  nor a threshold; ADR-044 (in place of ADR-042, whose text is kept) holds the capture, report and
  proxy contract changes, the floor-fit behaviour, GPU accounting and the overlap rule, each with its reach,
  failure mode, rollback and a recommendation (`docs/runbooks/phone-capture.md` §10, `docs/03` §4.8). The owner
  accepted its B1 to B4 on 2026-12-09 (ADR-045): the capture and report rulings, the GPU accounting definition,
  the thin-floor path with its stop, and the overlap rule for every scene. ADR-047 (proposed 2026-12-11) wrote its
  part C up, and on 2026-12-11 the owner ruled as recommended and accepted ADR-046 (ADR-048, accepted): the four
  measured thresholds stay logged `[estimate]` (C1 A); `S4.real_reloc_position` is judged only when the rendered
  control meets the limit (C2 B); for drivable floor the CPU check of C's order sampled 2 of 20 goals on the stage's
  seed, so E is not built. The new comparison uses option B for this place (C3, ADR-048's notes
  of 2026-12-12): `coverage_min_frac` 0.005 for `living_room` in `rollouts` and `jepa_plan_eval`, and the drive
  breakdown `python -m world2.eval.drive_breakdown` that reads a pulled planning run by where the robot drove; the
  owner authorised the completed private free-T4 campaign subject to preflight. The logged gate `M2.settle_displacement` reads the
  largest settle displacement (C4 B). On `main` since PR #13 and #16 (2026-12-12): the stored room report reads it
  `fail` (0.3844 m) and garden `pass`; the stored `living_room` report has no row, and a report made again reads it
  `fail` (1.4886 m, object 51). None of it accepts S4 or a threshold, and every S4 gate stays logged. Since ADR-045
  `S4.gpu_hours` is judged only on a complete sum (`missing_key: gpu_hours.missing`): `pending` when a declared
  GPU stage has no manifest or the report names no declared chain; since ADR-048 also when the report's
  `gpu_hours.chain` differs from the evidence map's `stages` (`chain_key`, ADR-046); the stored `living_room`
  evidence (no chain) still reads pass at 2.254 under both, and the stored `living_room` report is unchanged.
- **Evaluation validity (2026-12-07, built on the branch `int/s4-adr-038-039`: `chore/check-fast-tier` with
  `s4/phone-capture` merged in; on `main` since PR #5, 2026-12-10):** ADR-043 (accepted): `M4.planning` is
  judged only on 20 completed goals (`count_key: planning.n_goals`, `min_count: 20`), otherwise `pending` with a
  reason; a run with no completed episode writes null rates and `not_measurable`, not 0.0; the threshold is
  unchanged. The `reloc_real` progress file is bound to its inputs (`world2.real-reloc-progress/2`) and older files
  are rejected. Emitted report JSON is strict (non-finite values become null, listed in `nonfinite_nulls`). The
  stored `living_room` reports are history and still read `fail` with 0.0 and 20 bare `NaN`; a report made again
  from the same evidence would read `M4.planning` `pending` (not measurable), and only the owner's explicit
  `make acceptance SCENE=living_room` writes that. No new measurement, no GPU run, S4 not accepted.
- **Integration (2026-11-18, branch `int/v1.0` in `.worktrees/int-v1`, removed 2026-12-10; PR #3 against `main`,
  merged by the owner 2026-11-23; no spec accepted):** S2, S3 and S5 are merged on top of S1. The merge re-recorded
  S2's three value goldens after S3's stable tie order in the CPU renderer (428 floats moved, no discrete value) and
  regenerated the viewer's edit schema from S3's final `EditFile` model. S4 (phone capture) is not in the merge: at
  the time its Tasks 5–6 waited on the owner's drive and clip (S4 bullet above). A whole-branch review (0 Critical, 3
  Important, 7 Minor) and one fix wave followed; the re-review reads every finding addressed. On 2026-11-23 `main` was
  merged in with the v1.0 tree kept: Part H of `main` is not carried (ADR-036, accepted by the merge, ADR-037).
  Record: the entries of 2026-11-18 (`int/v1.0`) to 2026-11-23 (PR #4) in `memory/SESSION_LOG.md`.
- **Earlier milestones (historical, 2026-11-09 … 11-13):** M0–M6 runs on room and M1–M4 on garden
  (≈ 21 T4 GPU-h; `docs/04`), then the clean rollout-split room retraining (predictor 35.01 %, pose
  6.52 cm, planning 20/20 vs executed A* 16/20, critic 0.8578 on 30 unseen rollouts), the throughput
  run (1,000 × 64 frames, 1.587 allocated GPU-h) and step 2 scene reliability (masked naming kept
  off by default; garden re-localisation 20/20 vs 19/20, drift 0.0666 vs 0.1616 m). Scope and
  commands: `docs/runbooks/validation-first.md`, `docs/runbooks/scene-reliability.md`.
- **Original approved engineering order (S1–S5):** finish validation, then scene reliability (masked naming, blocked-head diagnosis,
  garden re-localisation), object-edit demo/critic, fresh phone capture, browser viewer. Clean room
  retraining/evaluation is complete. Both GPU audit and shared-prefix diagnostic are inspected. The downloaded depth-filter
  comparison is verified; real-scene renderer defaults remain unchanged. The phone capture is made (S4, above).
- **Requirements and specs (proposed 2026-11-13, ADR-021):** `docs/05-prd.md` holds the PRD and the
  definition of done (§8); `docs/specs/` covers S1–S8, including S6b. Gates in `docs/03` are
  unchanged; numbers tagged `[estimate]` and the open questions in PRD §11 await the owner.
- **Releases (ADR-052/053, accepted by ADR-054).** v1.0 covers S1–S6 and one measured zone internally
  for the project owner. The [living-room installation](docs/specs/S6-360-footage.md#69-rehearsal)
  needs permission, camera height and an independent length. The flat control stays
  separate. C3 B is an accepted third exception for v1.0 living-room results. Name it in each
  report. S4 stays in v1.0. A complete new flat chain still needs authorization. FR-C5 has
  a documented exception. The [door-width study](docs/results/door-width.md) preceded the
  [paired A* report](docs/results/mipnerf360_room.edit-comparison.md) (FR-E8, no new gate).
  View 8 still fails at 37.81 dB. ADR-054 D6 covers only this demo. S6’s ≤ 6 GPU-hours
  `[estimate]` is provisional until rehearsal. Raising it requires an ADR.
  v1.1 adds [S6b](docs/specs/S6b-phone-at-scale.md), a different phone-only site,
  cross-site scale and latent comparison after edits (FR-E6). A complete, safe pilot
  with a recorded negative decision can close FR-K8. Missing evidence or safety failure
  blocks exit. Expand only at agreed quality, completion and timing with fewer visits
  and lower cost per verified outcome. v2.0 retains S7 and S8. See [PRD §8](docs/05-prd.md#8-definition-of-done).
  Real-robot execution stays outside the releases.
- **Owner decisions (accepted 2026-11-14, ADR-023…026):** the M1 resume gate is measured on the
  shared-prefix protocol and the M3 depth gate on the committed dense profile
  `configs/validation/synthetic-dense.yaml`; thresholds are unchanged. The run from the
  committed profile is done (kernel v1, 2026-11-16) and both gates read `exception` (S1-A12). Per-asset smoothing is retrospective item RT-1
  (PRD §6), outside every definition of done. Step-4 capture is a fresh phone clip, with a
  registered Insta360 clip in flat form as the second option. Private Kaggle upload is allowed;
  no image of the place goes in git; the room has nothing sensitive in view. No release is public
  and no licence is chosen. The repository itself may be public on GitHub: the owner switches it
  for CI minutes (ADR-055, 2026-12-17, in place of ADR-026's "stays private"), so write every commit
  as if anyone can read it. ADR-021 and ADR-022 stay proposed (Q1, Q2,
  Q6–Q7, Q11–Q15 open; Q10 answered by ADR-054).
- **Owner decisions (accepted 2026-11-16, ADR-027, ADR-028):** the owner records the step-4 clip to the
  guide (S4 §5); today a phone clip goes under `data/captures/` and is named by
  `capture.source.path`, because the capture registry does not take phone clips yet. Development
  runs on the free T4. A paid GPU on RunPod is not in the development plan: no release, no build
  slice, no spend (NFR-10 and S4-R14 are P2; S4 §6.8). It may be taken up only when the specs or
  performance of the T4 cannot satisfy a GPU need of the product (its own ADR, with a cost cap),
  or in production, meaning a commercial project that applies the product, under its paid
  contract and after a licence check on its models and datasets. A place with something
  sensitive in view is not captured during development. The free T4 stays the default and the
  reference.
- Before starting work, read `memory/SESSION_LOG.md` (latest entry) and `memory/DECISIONS.md` (ADR-001 … ADR-033,
  ADR-035, ADR-036 and ADR-037; ADR-038 (accepted with corrections by ADR-040) and ADR-039 (split: its text is
  history); then ADR-040, ADR-041 and ADR-043 (accepted 2026-12-07), ADR-042 (superseded by ADR-044; its text is history),
  ADR-044 (B1 to B4 accepted by ADR-045, part C ruled by ADR-048), ADR-045 (accepted 2026-12-09), ADR-046 (proposed
  2026-12-11, accepted by ADR-048: check the report's `gpu_hours.chain` against the evidence map), ADR-047 (proposed
  2026-12-11: ADR-044 part C written up for the owner's ruling), ADR-048 (accepted 2026-12-11: the owner's rulings
  on ADR-046 and ADR-047) and ADR-049 (accepted 2026-12-12: the owner accepts ADR-033), ADR-050, ADR-051, ADR-052, ADR-053, ADR-054 (accepted 2026-12-16: the owner's rulings on ADR-053) and ADR-055 (accepted 2026-12-17:
  the repository may be public on GitHub, which is not a release). ADR-056 records the repairs and the demo-specific D6 finding.
  ADR-075 sets what kernels, rollouts, latents and run records vouch for (built in PR #31 to #37). ADR-076 (accepted
  2026-12-28) records the owner's rulings on it. ADR-034 is unused.

## Doc map
| Doc | What it decides |
|---|---|
| `docs/00-mundo-analysis.md` | What Mundo is, relatives, critique, what we borrow and change |
| `docs/01-architecture.md` | Components, backend protocols, data contracts between stages |
| `docs/02-kaggle-orchestration.md` | Stage kernels, datasets, chaining, resume, budgets |
| `docs/03-eval-plan.md` | Metrics, gates per milestone, results tables |
| `docs/04-roadmap-and-risks.md` | Current capture roadmap, historical milestones M0–M6, cut order and risks |
| `docs/05-prd.md` | Product roles, planned releases, requirements, exit criteria, metrics and open questions |
| `docs/specs/S1…S8-*.md` | Proposed specs for S1–S6 (v1.0), S6b (v1.1), S7–S8 (v2.0), their contracts and acceptance criteria |
| `docs/runbooks/kaggle-run.md` | Step-by-step: token, smoke, stages, pulling outputs |
| `docs/runbooks/phone-capture.md` | Owner's phone-capture guide, scene file, pre-flight (`capture-check`), hand-over checklist |
| `docs/runbooks/viewer.md` | Browser viewer: build, export, serve, bench, what a bundle may not be used for |

## Conventions
- Specs are the source of truth; when code diverges, update the doc in the same commit.
- Every doc starts with a header block: Status / Last updated / Related.
- Decisions go in `memory/DECISIONS.md` as ADRs (append-only; supersede, don't edit).
- End each session by appending to `memory/SESSION_LOG.md` (date, what changed, next, open threads).
- Vocabulary: `memory/GLOSSARY.md`. Unverified claims are marked `[verify]`; estimates `[estimate]`.
- Real data (photos, splats, rollouts, weights) never goes in git (`data/`, `artifacts/`, `out/`).

## Repo layout
```
src/world2/common    paths, config, camera (OpenCV conventions), se3 (wxyz quats), io, TimeBudget, log
src/world2/capture   ingest (video/photos → frames), colmap (pycolmap), sparse_model, synthetic SimRoom
src/world2/recon     GaussianSet (.pt/.ply), dataset, init, losses, gsplat trainer (resumable), NVS eval
src/world2/proxy     segment (SAM2/synthetic), lift (masks → Gaussian ids), planes, objects (OBB), priors,
                     program (scene_program.json v1 + Mundo geometry export), compile_mjcf, refine, naming (CLIP)
src/world2/sim       World (MuJoCo), robots (menagerie / builtin diff-drive), occupancy + A*, actions DSL,
                     camera paths, rollout recorder
src/world2/render    SplatRenderer protocol (gsplat GPU / CPU torch), mesh2splat, palette, compositor
src/world2/jepa      encoder (V-JEPA 2 HF / TinyEncoder), features, data, predictor, train, CEM planner, critic
src/world2/eval      recon/proxy/sim/jepa/planning/video metrics, relocalize, report (= the results page)
src/world2/refiner   Wan2.1 LoRA refiner: backend, conditioning, flow, data/latent cache, train, eval, probe
src/world2/kaggle    stage runner (budget, resume, manifests), artifacts, bootstrap, push CLI
src/world2/viewer    viewer bundle export (proxy and edited worlds, tracks, output guard), edit-file schema
                     generation, loopback serve, bench record, corner checks, SimRoom test workspace
configs/             scene/*.yaml recon/ proxy/ sim/ render/ jepa/ refiner/ kaggle/<stage>.yaml
kaggle/              templates/run.py.j2, kernels/<stage>/ (generated kernel-metadata.json + run.py)
tests/               CPU-only; SimRoom fixture; tests/gpu/ marked `gpu` run only inside Kaggle
viewer/              browser viewer (TypeScript, Vite): src/, tests/ (Vitest), e2e/ (Playwright); Node only via
                     the `viewer-*` Make targets
```

## Dev commands
```
make install      # uv sync
make check        # ruff + mypy + pytest + docs-check (CPU, synthetic scenes)
make check-fast   # the edit loop: make check without the tests marked slow; under 2 minutes (NFR-2, ADR-040)
make synth        # out/simroom
make e2e-cpu      # out/e2e full pipeline with CPU stand-ins
make acceptance SCENE=…   # acceptance report: out/acceptance/<scene>.{json,md} + docs/results/<scene>.acceptance.json
make docs-sync / make docs-check   # rewrite / check the generated blocks (results pages, README scoreboard)
make check-record # make check, then this commit's CI run -> out/validation/check-record.json (M0.check_green)
make kaggle-src kaggle-smoke kaggle-push STAGE=… SCENE=… kaggle-status kaggle-output kaggle-promote
uv run world2 kaggle push --stage … --scene … --suffix -vN --upstream-suffix stage=-vN,… --pin world2-src=N -o key=value
uv run world2 edit --scene … --edits configs/edits/<scene>/<name>.json   # object edit (or --scan; S3)
uv run world2 report --json <pulled report.json> --scene … --out docs/results/<scene>.md   # results page
SLI_DATA_ROOT=<data root> python -m world2.capture.sli_sources scan|verify|record|report   # shared capture registry (ADR-020)
uv run world2 capture-check --scene <name> [--out out/preflight]   # pre-flight a video/photo capture (S4 §6.2): exit 0 pass/warn, 1 fail, 2 config/source error
make viewer-install viewer-check viewer-build viewer-e2e   # browser viewer (Node >= 22.12; not in make check)
uv run world2 viewer export|serve|corners|bench-record|results|schema   # bundle, server, checks, bench page, edit schema
```

## Invariants the code relies on
- `cameras.json` (`R` world→cam, `t`, `fx fy cx cy`, `w h`; OpenCV axes) is the only pose format
  downstream code reads. Quaternions are `wxyz` everywhere. World frame is z-up with the floor at z=0.
- Every stage writes `artifacts/<stage>/<scene>/manifest.json` and only reads upstream artifacts
  through `world2.kaggle.artifacts.find_input`; stages checkpoint atomically and resume.
- `scene_program.json` v1 is the contract between proxy, sim, render and eval; change the schema and
  its tests and docs together. Object ids are stable integers; `-1` is background.
- GPU stacks (gsplat, SAM 2, V-JEPA 2, diffusers) are imported lazily behind backend protocols; every
  module has a CPU stand-in so `pytest` needs no GPU and no downloads.
- Kaggle kernels never contain secrets; code arrives via the private `world2-src` dataset.
- Rollouts are deterministic for a given seed and program hash; eval relies on it.
- The gate register `configs/gates.yaml` lists every gate of `docs/03` §2 by ID (a test keeps the two
  equal). A verdict comes only from evidence named in `configs/evidence/<scene>.yaml` and hashed into
  the report; exceptions (`configs/gate_exceptions.yaml`) need an accepted ADR, attestations live in
  `configs/attestations.yaml`. Generated blocks (README scoreboard, results-page gates) are never
  hand-edited: `make docs-sync`.
