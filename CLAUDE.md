# CLAUDE.md — world2 project memory (read this first)

**world2** is a *customized world model*: from photos/video of one real place it builds an explicit,
persistent, editable 3D world (Gaussian splat + scene program), simulates it with MuJoCo, renders
photoreal video from the splat itself, and learns a JEPA latent predictor on the world's own rollouts
for planning and plausibility scoring. It is our open-source answer to **Mundo** (NTU MMLab + ACE
Robotics, Oct 2026): same split (proxy world · scene program · simulator · renderer), but the
renderer is the splat (diffusion is an optional, gated refiner), the analysis-by-synthesis loop is
quantitative (mask IoU), and a JEPA layer gives fast latent planning. Compute target: Kaggle T4.

## Current phase
- **Audited baseline (S1 built, 2026-11-16; not accepted):** the gate register `configs/gates.yaml` and
  `world2 acceptance` give one report per scene, `docs/results/<scene>.acceptance.json`; the README scoreboard and the
  results-page gate blocks are generated from them (`make docs-check`). Since the S1 closure (2026-11-17; reports
  regenerated 2026-12-11 UTC at `9ca062d` (`main`, the merge of PR #9, CI green), with the S2, S3 and S4 gates, from a
  clean tree; every verdict as on 2026-11-23 at `8f177d4`) all three scenes read `pending`: room 23 pass · 0 fail · 2
  pending · 2 exception · 5 not in scope (the S4 gates; its page is built from the clean eval kernel
  `shengruan/world2-eval-mipnerf360-room-clean` v3, which mounts `refiner_probe`; `M6.report_regenerated` passes; 6
  logged gates: `M4.blocked_auroc` passes, `M4.blocked_motion` is pending, and of the four S3 gates `S3.locality_psnr`
  fails); garden 18 pass · 5 pending · 1 exception · 13 not in scope (no refiner, no edit stage, no blocked-motion
  evaluation, no S4 gate); simroom 3 pass · 1 pending · 1 exception · 33 not in scope. Exceptions: `M1.resume_psnr`
  (ADR-023, shared-prefix, 0.0746 dB vs default 0.1535 dB) and `M3.depth_alignment` (ADR-024, dense-profile run v1,
  20/20 views, 1.745 cm vs default 2.362 cm). Open: `M1.ply_opens` (owner attestation), `M3.silhouette_alignment`
  (owner decision), garden `M1.resume_*` and `M3.throughput` (no garden run). `M0.check_green` passes on room and
  garden: `make check-record` wrote the record for `9ca062d` from CI run 48714510282 (the push to `main`; the records
  for `9b66c11`, `91d6b75` and `8f177d4` are kept as `out/validation/check-record.9b66c11.json`,
  `check-record.91d6b75.json` and `check-record.8f177d4.json`); it counts only while that commit is HEAD at report
  time, so a later commit needs a new record, and the commit that carries these reports is already later. Room
  blocked motion fails closed-loop (AUROC 0.237, recall 0/5;
  outside the register; logged, not binding, ADR-013; measured again by S2, below), while the register's logged gate
  `M4.blocked_auroc` reads offline 0.9614 pass; garden M4 gates are split `legacy`. Latest checks on `9ca062d`
  (2026-12-11): `make check-record` passes 1417 CPU tests (1 deselected; 502.55 s of pytest) and full CPU e2e passes;
  CI run 48714510282 on `main` is green (`viewer`, `check (3.11)` and `check (3.13)` succeed, 1411 passed, 6 skipped,
  1 deselected on each Python). INT-1 measured `make check` at a median 745 s wall; its pytest time (median 425 s,
  376 s at best) is 3 to 4 times the 2-minute limit of NFR-2. `make check-fast` is the edit loop and carries NFR-2's
  limit (ADR-038, accepted with corrections by ADR-040 on 2026-12-07): on `main` at `9ca062d` (2026-12-11) 45 to 46 s
  wall for 1189 of 1418 tests; at `9b66c11` (2026-12-10) 40 to 41 s for 1171 of 1400; at `91d6b75` (2026-12-10) 37
  to 39 s for 1151 of 1380 and 38 s with no Node on `PATH`, so S5-A11 is met; earlier 42 to 46 s on `d85f87e`
  (2026-11-23) and 40 to 72 s on the integration branch (2026-12-07). `make check`, `make test`, `make check-record`
  and CI stay the full suite.
  Build state per criterion: `docs/specs/S1-audited-baseline.md` §7.1. S2, S3, S4 and S5 are on `main` (below). The
  owner merged PR #3 (`int/v1.0`) on 2026-11-23 (`main` = `173bfb5`); that accepts ADR-036 (ADR-037) and no spec. The
  first CI run of `173bfb5` failed in two test defects; the fix (`c5a27c5`, tests only) was merged by the owner as
  PR #4 on 2026-11-23 (`main` = `8f177d4`, tree identical to the branch's). The owner merged PR #5
  (`int/s4-adr-038-039`: S4, the check-fast tier, the M0 check record and the evaluation fixes of ADR-040, 041, 043
  and 045) on 2026-12-10 (`main` = `91d6b75`, tree identical to `192d73f`'s); it accepts no spec. On 2026-12-10 the
  owner merged PR #6 (`eval/record-after-pr5`: the record for `91d6b75` and the reports made with it; `main` =
  `0f03d71`) and PR #7 (`fix/deferred-findings`: five findings deferred from the reviews of PR #5 and PR #6; `main` =
  `9b66c11`, tree identical to `4a9093a`'s); PR #7 accepts no spec and no ADR. On 2026-12-11 the owner merged PR #8
  (`eval/record-after-pr7`: the record for `9b66c11` and the reports made with it; `main` = `4c0b7da`, tree identical
  to `daec90d`'s) and PR #9 (`fix/deferred-findings-2`: the report page's own `.json`, the exception count condition,
  the policy defaults, ADR-046 proposed; `main` = `9ca062d`, tree identical to `b906ff2`'s); PR #9 accepts no spec and
  no ADR. The owner merged PR #10 (`eval/record-after-pr9`: the record for `9ca062d` and the reports made with it) on
  2026-12-11 (`main` = `10ed541`, tree identical to `3161bdb`'s); the record does not count at `10ed541`. GitHub
  deletes a branch when its PR is merged (`delete_branch_on_merge`, since 2026-12-10), so `eval/record-after-pr7`,
  `fix/deferred-findings-2` and `eval/record-after-pr9` are gone from `origin`, and their local branches and worktrees
  are removed. The spec branches and `codex/new-approach` are not on `origin` and no longer exist locally; their tips
  are in `main`'s history.
- **S2 blocked motion (built and reviewed 2026-11-18, branch `s2/blocked-motion`; on `main`, not accepted):**
  plan `docs/superpowers/plans/2026-11-16-s2-blocked-motion.md`, Tasks 1–10, F1–F4, C1, final review, one fix
  wave, re-review clean. The room evaluation (80 goals, frozen profile) ended with the exit `open`,
  `closed: null`: `head` 79/80, `nohead` 78/80, executed A* 73/80; the head's probe is far below the keep
  limits (pooled recall 0.2741, precision 0.0851; reverse recall 0.0) and `nohead` reaches one goal fewer, so
  the head is neither kept nor retired and no default changed (`docs/03` §4.5.1). The logged gate
  `M4.blocked_motion` reads `pending` on the room (not binding) and is not in scope elsewhere. ADR-035 is
  proposed. GPU: 2.2444 session wall hours of the 4.0 h ceiling (4.4889 allocated hours on two T4s; the unit
  awaits the owner).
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
  `world2 viewer serve` binds `127.0.0.1` only (`docs/runbooks/viewer.md`). ADR-032 and ADR-033 are proposed.
  S5-A10 awaits the owner's bench on the reference device; the CI viewer job in `.github/` awaits owner review.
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
  control meets the limit (C2 B); for drivable floor the CPU check of C's order sampled 2 of 20 goals on the stage's seed, so E is not built and
  option B (a coverage setting for this place) is next, not built yet (C3; ADR-048's note of 2026-12-12); a new
  logged gate `M2.settle_displacement` reads the largest settle displacement (C4 B). Built: a report made again
  reads it `fail` on `living_room` (1.4886 m, object 51) and on the room page (0.3844 m), `pass` on garden; no stored
  report has its row. None of it accepts S4 or a threshold, and every S4 gate stays logged. Since ADR-045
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
- **Approved order:** finish validation, then scene reliability (masked naming, blocked-head diagnosis,
  garden re-localisation), object-edit demo/critic, fresh phone capture, browser viewer. Clean room
  retraining/evaluation is complete. Both GPU audit and shared-prefix diagnostic are inspected. The downloaded depth-filter
  comparison is verified; real-scene renderer defaults remain unchanged. Real phone input is still needed later.
- **Requirements and specs (proposed 2026-11-13, ADR-021):** `docs/05-prd.md` holds the PRD and the
  definition of done (§8); `docs/specs/S1…S8` specify roadmap steps 1–8. Gates in `docs/03` are
  unchanged; numbers tagged `[estimate]` and the open questions in PRD §11 await the owner.
- **Release plan (proposed 2026-11-14, ADR-022):** **v1.0** = steps 1–5 (S1–S5, one measured place);
  **v1.1** = step 6 (S6, 360 footage) plus the second own-place scene, the scale check and planning
  in an edited world; **v2.0** = steps 7–8 (S7 few-view worlds, S8 single-image worlds and
  completion). Each release has its own definition of done in PRD §8. Real-robot execution is a
  potential spinoff project (PRD §6): no release, no step, no gate, outside every definition of done.
- **Owner decisions (accepted 2026-11-14, ADR-023…026):** the M1 resume gate is measured on the
  shared-prefix protocol and the M3 depth gate on the committed dense profile
  `configs/validation/synthetic-dense.yaml`; thresholds are unchanged. The run from the
  committed profile is done (kernel v1, 2026-11-16) and both gates read `exception` (S1-A12). Per-asset smoothing is retrospective item RT-1
  (PRD §6), outside every definition of done. Step-4 capture is a fresh phone clip, with a
  registered Insta360 clip in flat form as the second option. Private Kaggle upload is allowed;
  no image of the place goes in git; the room has nothing sensitive in view. No release is public
  and no licence is chosen; the repo stays private. ADR-021 and ADR-022 stay proposed (Q1, Q2,
  Q6–Q8, Q10–Q15 open).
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
  2026-12-11: ADR-044 part C written up for the owner's ruling) and ADR-048 (accepted 2026-12-11: the owner's rulings
  on ADR-046 and ADR-047); ADR-034 is unused).

## Doc map
| Doc | What it decides |
|---|---|
| `docs/00-mundo-analysis.md` | What Mundo is, relatives, critique, what we borrow and change |
| `docs/01-architecture.md` | Components, backend protocols, data contracts between stages |
| `docs/02-kaggle-orchestration.md` | Stage kernels, datasets, chaining, resume, budgets |
| `docs/03-eval-plan.md` | Metrics, gates per milestone, results tables |
| `docs/04-roadmap-and-risks.md` | Milestones M0–M6, cut order, risks |
| `docs/05-prd.md` | Product requirements: goals, personas, scope by release (v1.0 / v1.1 / v2.0), roadmap steps 1–8, requirements, definition of done per release, success metrics, open questions (proposed) |
| `docs/specs/S1…S8-*.md` | One buildable spec per roadmap step (S1–S5 = v1.0, S6 = v1.1, S7–S8 = v2.0): requirements, contracts, acceptance criteria, build order (proposed) |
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
