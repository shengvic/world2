# 04 — Roadmap, milestones and risks

- **Status:** M0–M6 is the accepted historical plan. The owner set the capture priority on 2026-12-16. The release mapping below comes from [ADR-052](../memory/DECISIONS.md#adr-052--360-first-for-installation-phones-for-scale-2026-12-16). [ADR-053](../memory/DECISIONS.md#adr-053--installation-and-pilot-exits-2026-12-16) sets the exit rules below, and the owner accepted both on 2026-12-16 ([ADR-054](../memory/DECISIONS.md#adr-054--adr-053-accepted-installation-and-pilot-exits-accepted-2026-12-16)). No release has passed.
- **Last updated:** 2026-12-29 (SimRoom silhouette approved by the owner), 2026-12-20 (main CI and field prerequisites, S6 synthetic registration and scale), 2026-12-19 (Garden verification and new SimRoom review evidence), 2026-12-18 (S4 rerun), 2026-12-17 (CI installs from `uv.lock`, phone repairs and paired edit report), 2026-12-16 (closure plan, ADR-054 rulings)

- **Related:** `docs/02-kaggle-orchestration.md`, `docs/03-eval-plan.md`, `docs/05-prd.md`, `docs/specs/`, `memory/DECISIONS.md`, `memory/SESSION_LOG.md`

## Product roadmap

**Install one measured zone, then test guided phone capture.** The v1.0 trial
is internal. The project owner receives a private simulation of the existing living room.
The [complex-zone claim](05-prd.md#proposed-zone-definitions) remains untested. Commercial
installation would first require a paid contract and licence checks on every model and
dataset used (ADR-027/028).

| Release | Who does what | Evidence needed to advance |
|---|---|---|
| **v1.0 · One measured zone** | A trained operator delivers a stitched 360° installation with a scale check, private replay and coverage gaps. | Close S1–S5, including the separate [S4 phone control](specs/S4-phone-capture.md) and the [paired A* edit report](results/mipnerf360_room.edit-comparison.md) (FR-E8). Pass [S6](specs/S6-360-footage.md) independently. |
| **v1.1 · Phone pilot** | Invited staff set up a [small site](05-prd.md#proposed-zone-definitions) by phone alone and check both baseline types. | Complete [S6b](specs/S6b-phone-at-scale.md), cross-site scale, edited-world latent planning (FR-E6) and carried work. Record the pilot decision, including a negative result. Expansion has a separate test below. |
| **v2.0 · Explore sparse inputs** | Researchers test [few-view reconstruction](specs/S7-few-view-worlds.md) and [single-image completion](specs/S8-single-image-worlds.md). | Keep observed, unknown and generated regions distinguishable. Inferred content cannot confirm a site change. |

### What happens next

#### 1. v1.0 · Close the evidence gaps

[PRD §8](05-prd.md#8-definition-of-done) requires a passing flat control, resolved binding
verdicts for published scenes and completion of each P0 requirement. The
[stored reports](results/) govern published status. The [f1214 comparison](runbooks/living-room-verification.md#10-acceptance-and-next-decisions)
cannot replace the archived phone report. Its failures prevent using it to close S4.
Logged rows need a disposition but do not decide a scene verdict. A separate P0 obligation
can still block release. ADR-054 rules on S4, FR-E3 and FR-C5. The other actions and stop rules below are proposed.
All remain subject to existing permissions.

Room and Garden now have matching CI evidence on `d71781d61a6c` in [CI run 52474304076](https://github.com/shengvic/world2/actions/runs/52474304076).
The owner approved the direct SimRoom review on 2026-12-29. None of the three benchmark
reports has a binding gate at `pending` or `fail`.
The archived phone comparison retains its original evidence.

The [Garden T4 verification](results/mipnerf360_garden.verification.md) closed the two
restart checks and throughput. The independent and shared PSNR gaps were 0.05946 and
0.03992 dB. The full workload used 1.40491 GPU-hours. The
[Garden report](results/mipnerf360_garden.acceptance.json) has no pending binding row since 2026-12-29.

The [t1218 run](results/living_room.t1218.md) reached all 20 goals with
route guidance on both the r1218 panel and a fresh map. Direct commands
did as well with fewer steps. One fresh finish had less than a micrometre
to spare. The evidence covers C3 B (0.005, ADR-054 D2) in simulation.
The default cut supplied no routes. The new PLY review remains pending
by owner choice. The shared silhouette review closed on 2026-12-29. Preserve
the open review and the existing depth exception when comparing runs.
Its source was a working snapshot before the S6 merges. For [exit item 1](05-prd.md#v10-exit--one-measured-zone),
freeze the release source before the flat control and carry it unchanged from
capture through report. Keep the historical comparisons as diagnostics.

The [r1218 comparison](results/living_room.r1218.md) passed restart quality,
mask agreement, naming and planning. All 20 drives completed and 17 reached
the goal under C3 B (0.005, ADR-054 D2). The new PLY review remains pending
by owner choice. The shared silhouette review closed on 2026-12-29. Keep the
earlier results below tied to their own reconstructions.

| Scene | Open item | Binding or logged | Next action | Responsible role | Proposed stop rule |
|---|---|---|---|---|---|
| [`living_room`, stored](results/living_room.acceptance.json) | `M4.planning` failed with no episodes. `M1.ply_opens`, `M1.resume_steps`, `M1.resume_psnr` and `M3.throughput` pending, plus shared rows below. | Binding | Preserve the report. Match the original PLY to ADR-051. S4 stays in v1.0 (ADR-054), probably relying on the C3 B exception. The [17 December component checks](results/living_room.repair.md) cleared both f1214 misses. A full flat run on unchanged code would need separate authorization. | Evaluation lead | Keep S4 open until one run passes M1–M4, including 20 completed goals. Re-scoring makes planning pending and credits only the original PLY. |
| [f1214](results/living_room.campaign.json) | `M1.resume_psnr` failed at 0.33380 dB, limit 0.10 | Binding | The [T4 trace](results/living_room.repair.md#the-first-divergent-operation) first differed in the SSIM product convolution backward pass at step 2,001. Repaired gaps were zero. | Reconstruction engineer | Require every ADR-023 gap within limit on the same chain. |
| f1214 | `M2.mask_iou` failed at 0.49436, minimum 0.50 | Binding | [Fit vs export](results/living_room.repair.md#fitted-versus-exported-boxes) fell from 0.49436 to 0.47215. Both reached 0.55904 on the old splat and 0.53420 on the new one. | Proxy engineer | Keep f1214 unchanged. Verify the median and object support on any new chain. |
| f1214 | `M1.ply_opens` pending by owner choice | Binding | Request a decision on the exact rebuilt file if reconsidered. | Project owner | Pending without its own matching attestation. The original approval covers different bytes. |
| Stored phone and f1214 | `M3.silhouette_alignment` pending as stored | Binding | None. The owner approved the [direct comparison](results/simroom.md#direct-silhouette-review) on 2026-12-29, after both reports. | Evaluation lead | A new report reads the attestation. It returns to pending if the attested file changes. |
| Stored phone and f1214 | `M0.check_green` pending in the historical evidence | Binding | Match local `make check-record` and CI to a clean release commit. | Maintainer | Stop on a stale SHA or missing check. [SimRoom](results/simroom.acceptance.json) excludes M0. |
| Room | `S3.locality_psnr` failed at 37.81 dB against 40 dB `[estimate]` | Logged | Retain the [view 8 finding](results/mipnerf360_room.edit-comparison.md#worst-view-fr-e3). | Edit engineer | ADR-054 D6 covers this demo only. Better separation and visibility remain open. |
| Room | `M4.blocked_motion` pending, S2 exit `open` | Logged | Keep the default. Report the shortfall with the ADR-054 exception. | Planning lead and owner | No further S2 run for v1.0. FR-C5 has an accepted exception. The ceiling counts session wall hours (2.2444 of 4.0). |
| Stored phone, f1214 | `S4.real_reloc_position` failed as stored, pending on re-score and candidate | Logged | Review the rendered control before attributing error to photos. | Evaluation engineer | S4-A9 allows a reported miss. Keep the position target unresolved while the control misses (ADR-048). |
| Room and stored `living_room` | `M2.settle_displacement` failed on room. The stored phone report has no row. Re-scoring would give `fail` (1.4886 m, object 51). | Logged, non-binding | Inspect object support on both scenes. | Simulation engineer | Preserve the stored verdicts. Displacement alone does not block release. |
| Garden | `M4.blocked_auroc` pending. | Logged | Document the absent garden head. | Simulation engineer | Retain the diagnostic. It does not block release. |

The independent [survey](runbooks/living-room-verification.md#which-edit-can-be-identified-in-the-room)
concerns original v3 object 20 (date: owner to set). Keep the second room and viewer variants on hold until the comparison distinguishes methods and
the owner releases the hold. The simulation edit on object 64 is separate.

#### 2. v1.0 · Rehearse, then install

[S6 Sprint 1](specs/S6-360-footage.md#63-cutting-views) covers projection and repeatable
extraction on synthetic fixtures. [Sprint 2](results/s6-sprint2.md) verified separate
source panoramas and masked training and scoring on T4. [Sprint 3](results/s6-sprint3.md)
recovered all 96 views at eight positions and measured a separate 1 m length as
1.000064 m on synthetic video. [S6 §7](specs/S6-360-footage.md#7-acceptance-criteria)
has **9 of 14 checked** (A1–A8 and A13). For A9, resolve Q11 and inspect capture
alone on a registered export. The full chain (A10), tape and opening checks (A11),
report (A12) and private handoff (A14) remain open. After rehearsal and
before the full S6 run, an **optional** small comparison needs separate authorization.
Compare 360° and phone coverage of the same openings, width errors and effort. Reconsider the 360°-first assumption if the
advantage is unclear. This cannot replace the full v1.1 comparison. A new living-room walk needs
permission, measured camera height, a withheld length and opening references with tolerances ([Q11](05-prd.md#11-open-questions)).
Review S6 independently of S4. A result relying on C3 B is credited under
the ADR-054 exception and must name it. The [CPU doorway study](results/door-width.md) preceded
the [FR-E8 report](results/mipnerf360_room.edit-comparison.md). The planner is unchanged.

#### 3. v1.1 · Compare installations

In one authorized unchanged zone, alternate the order of full 360° and phone walks. Build
independently against common withheld measurements. Compare opening errors, missing area,
labour, retakes and cost. Phone-only setup at a different place remains a separate requirement.

#### 4. v1.1 · Decide whether to expand

Under the agreed [pilot protocol](specs/S6b-phone-at-scale.md#6-does-this-scale), count every
assignment and failed attempt. A complete, safe trial with a recorded decision can close
FR-K8 even if the answer is no. Missing evidence leaves exit open. Under ADR-054,
a pilot with a safety failure stays on record and cannot qualify. Record the cause,
verify the fix and obtain owner authorization before a new pilot. Judge it separately
without pooling results. Expand only if quality, completion and timing meet the agreed
limits and both visits per assignment and cost per verified outcome fall versus matched
repeat 360° surveys.

The proposed [five-sprint plan](superpowers/plans/2026-12-16-capture-sprints.md) assigns
owners, tests and completion criteria to each step. Use private Kaggle T4s for GPU stages
and private Kaggle CPU workers for large test batches. Keep focused checks, privacy review,
the local acceptance record and the reference browser measurement on the MacBook.

The PRD links [site requests](05-prd.md#which-capture-does-a-site-need) to [release criteria](05-prd.md#8-definition-of-done). The free T4 remains the reference.
This plan grants no additional data access, GPU time, spending or public distribution.
The [world-state research plan](09-world-state-roadmap.md) addresses what a measurement can
support. Its experiments do not add product releases.

### Historical execution plan (November 2026)

The following notes preserve the original milestones and engineering sequence. The
[record of decisions](../memory/DECISIONS.md) retains the original release proposal
(ADR-022) and the revised allocation (ADR-052).

Owner decisions of 2026-11-14 (accepted): the resume and depth gates are measured under named
protocols, with thresholds unchanged (ADR-023, ADR-024; `docs/03` §2). The step-4 capture is a
fresh phone clip, with a registered Insta360 clip in flat form as the second option; private
upload is allowed and no image of the place goes in git (ADR-025). No release is public and no
licence is chosen (ADR-026). Per-asset smoothing is retrospective item RT-1 (`docs/05-prd.md`
§6), outside every definition of done.

Owner decisions of 2026-11-16 (accepted, ADR-027 and ADR-028): the owner records the step-4 clip.
A paid GPU on RunPod is not part of the development plan: no release, no build work, no spend.
It may be taken up when the specs or performance of the T4 cannot satisfy a GPU need of the
product (by its own ADR, with a cost cap), or in production, meaning a commercial project that
applies the product, once its paid contract exists. The free T4 stays the default and the
reference.

The user approved: **1. validation → 2. scene reliability → 3. object-edit demo →
4. fresh phone capture → 5. browser viewer**. Step 1 evidence is collected with the scope limits below (as of 2026-11-12: 153 CPU tests;
at S1 closure on 2026-11-16, 425),
lint/type checks and the end-to-end smoke pipeline pass; synthetic object recovery
is 87.5%. Independent textured-reference COLMAP pose accuracy passes on 52/52
views (0.98 mm / 0.017° median). Clean training finished 16k steps with 270/30 disjoint
rollouts. Evaluation v1 verifies feature provenance and independent prediction/pose
gates, with navigation 20/20 versus executed A* 16/20. The independent critic
now passes at AUROC 0.8578 on 30 unseen rollouts. Dense depth fails 12/20 views; GPU
independent-prefix resume PSNR differs by 0.1535 dB (>0.1). The controlled same-prefix
restarts are within tolerance (0.0108/0.0746 dB), with exact state restoration. The GPU smoothing comparison now passes dense depth in all 20 views at 0.03 m
spacing and eps2d=0.05 (worst median 1.75 cm). This setting is opt-in; real-scene
defaults remain unchanged. Throughput passes: 1,000 × 64 rendered frames in 47.61 minutes
including setup on two T4s (1.587 allocated GPU-hours). Step 2 is in progress (all experiments audited; room blocked-head failure unresolved) and
must address closed-loop blocked detection (zero recall), masked naming and garden
re-localisation. The garden pair now verifies20/20 vs19/20, drift0.0666 vs0.1616 m
and blocked moves4 vs40; its legacy weights do not establish an independent holdout.
No broad reliability claim follows from one room's 20 goals.
The table below preserves historical milestone claims; it does not override the
acceptance gaps documented in `docs/03-eval-plan.md` and
`docs/runbooks/validation-first.md`. Do not mark steps 2–5 complete from scaffolding.

## 1. Milestones

| M | Scope | Kaggle kernel(s) · GPU-h planned → **used** | Exit criteria | Status (2026-11-09) |
|---|---|---|---|---|
| M0 | scaffold, docs 00–04 + ADR-001..007, synthetic SimRoom, CPU splat renderer, Kaggle CLI wrapper, smoke kernel, `fetch_data` CPU kernel (Mip-NeRF 360 `room` + `garden` at `images_4`; `playroom` backup) | `smoke` 10 min ×2–3 · 0.5 → **1.6** (18 smoke versions: mount layout, gsplat/torch combos, wheel builds) | `make check` green locally and on CI (3.11/3.13); smoke report green; datasets `world2-src`, `world2-wheels`, `world2-models`, `world2-data` exist | **done** 2026-11-03/04 (smoke v10 all green, v14 wheel path); CI green on 3.11 + 3.13 |
| M1 | ingest + COLMAP + resumable gsplat trainer (MCMC cap 600k–1M, ≤ 1k px, 7k–15k it) + NVS metrics + PLY export | `recon` ×2 scenes · 4 → **0.6** | PSNR ≥ 24 / SSIM ≥ 0.80 on held-out views `[estimate]`; PLY opens in SuperSplat; SimRoom COLMAP pose error < 2 cm / 1° | **done** on room (31.87 / 0.937) and garden (25.08 / 0.802); SimRoom pose-error gate not run on Kaggle (CPU tests only) |
| M2 | SAM 2 masks → Gaussian ids → planes → OBBs → `scene_program.json` (+ Mundo geometry export) → MJCF; GeometricRefiner | `proxy` · 3 → **0.9** (two kernels per scene) | SimRoom ≥ 80 % objects at 3D IoU ≥ 0.5; room ≥ 6 named objects, median proxy-vs-mask IoU ≥ 0.5; MJCF loads and settles — **named objects: 24 / 67 on room (≈ 21 right on the spot check) and 28 / 39 on garden (≈ 15 right) by the CLIP pass of 2026-11-08 (ADR-015, docs/03 §4.3)** | **done** (room IoU 0.53, 24 named; garden 0.58, 28 named with ≈ 55 % precision) |
| M3 | MuJoCo World, robots, occupancy + A*, action DSL, rollouts, one-call compositor, rollout dataset | `rollouts` (300–1000 × 64 frames @ 256 px; sharded over both T4s) · 4 → **2.6** (room v1–v6, garden v1) | determinism; no penetration > 5 mm after settle; depth/seg aligned with RGB | **done** (room 300 × 60 with press segments, bit-exact replay; garden 200 × 60) |
| M4 | V-JEPA features, action-conditioned predictor, CEM planner, critic, eval | `jepa-features`, `jepa-train`, `jepa-plan-eval` · 8 → **11.0** (eight rounds: v1, v5, v6, v7, v8, v9/v9-reloc on room; v1, v7, v8 on garden) | latent error at h=4 beats copy-last by ≥ 30 %; planning success ≥ 50 % on 20 goals; critic AUROC ≥ 0.8 | **done** (room −38 % / 0.88 / 20/20 dead-reckoned with re-localisation; garden −44 % / 0.90 / 19/20); ADR-008, -010, -013, -014 |
| M5 | optional refiner: probe (Wan2.1-1.3B LoRA at 16×256×256 fp16, fixed prompt embedding precomputed so the ≈ 11 GB T5 is dropped) → go/no-go → LoRA train (resumable) | `refiner-probe` 1 h, `refiner-train` ≤ 9 h · 12 (cut first) → **4.2** (probe 0.2, v1 1.8, v2 2.2) | probe < 14 GB and < 8 s/step else abandon — **probe passed 2026-11-07 (3.30 GB, 1.07 s/step; ADR-011)**; LPIPS(refined, target) < LPIPS(proxy, target) — **passed 2026-11-08: 0.313 vs 0.787 on 12 held-out clips after 3 000 LoRA steps (1.7 GPU-h; ADR-012, docs/03 §4.6); confirmed by the v2 recipe the same day: 0.364 vs 0.792 on 30 held-out rollouts of the v6 chain, UniPC + CFG, 2.2 GPU-h (ADR-011 outcome)** | **done on room** (LPIPS 0.364 vs 0.792 on 30 / 30 clips); not run on garden |
| M6 | eval kernel → `eval/report.md`, docs results, runbook, session log | `eval` · 2 → **0** (CPU kernels) | all metrics reproducible from one `make kaggle-push STAGE=eval` | **done** 2026-11-09: `eval -final` on both scenes, every stage found; README scoreboard and per-scene pages generated from them |

Planned ≈ 35 GPU-hours over 3–4 weeks; **used ≈ 21 GPU-hours in one week** (2026-11-03 → 11-09; T4 session time, dual-T4 kernels counted once). Recon and proxy came in far under plan (7k MCMC steps and 120 SAM 2 views were enough), the JEPA chains over plan (planning took five protocol rounds, ADR-008 → ADR-014), the refiner at a third of its allowance.

## 2. Cut order if behind

Defer direct raw `.insv` import and learned masking first. Keep the stitched export, basic
privacy masking and the independent measurement in v1.0. Limit the v1.1 pilot to invited staff
and a narrow set of devices before expanding it. A release remains open if its evidence,
review or rollback checks are missing. Record any further change of priority by ADR.

**Original M0–M6 cut order (archived)**

1. M5 refiner entirely (the splat compositor stays the renderer) — *moot since 2026-11-08: M5 exit criteria met on room (ADR-012); the refiner remains optional and per scene.*
2. Object meshes / CoACD (boxes only, as Mundo).
3. G1 humanoid (keep Go2 or the built-in diff-drive base).
4. Prediction-energy critic (keep the planner).
5. Phone capture (keep Mip-NeRF 360 + SimRoom).
6. CEM planner (keep predictor error evaluation only).

## 3. Risks and mitigations

| Risk | Mitigation |
|---|---|
| A 360° turn in place looks complete but has no depth baseline | Require a translated walk, grouped views, a held-out reference length and explicit gaps at handoff. |
| Phone device changes or missing views look like scene changes | Calibrate sessions separately, compare fixed landmarks and use unchanged and occluded controls. Refer ambiguous areas for recapture. |
| Many submissions lead to few verified updates | Measure retakes, unfilled assignments, review time and actual visits per task. Batch approved changes into revisions and retain the last approved version. |
| Python 3.13 on Kaggle and in the dev environment vs 3.11 in CI | CI matrix 3.11 + 3.13, installed at the versions of `uv.lock` with the CPU build of torch (since 2026-12-17); pin nothing without cp313 wheels (`pycolmap`, `open3d`, `coacd` `[verify]` at smoke time); `uv pip install --system` on Kaggle, never `uv sync` |
| gsplat / torch combination unknown on Kaggle | wheel cache dataset; JIT build fallback (≈ 5–10 min `[estimate]`); gsplat kernels are fp32 (T4 ≈ 8 TFLOPS fp32); expect 6–10 GB with `cap_max` ≤ 1M and ≤ 1k px |
| No bf16 / flash-attention 2 on sm_75 | V-JEPA and SAM 2 under `torch.autocast(float16)` with SDPA; NaN checks in the smoke kernel; predictor trained fp32 |
| COLMAP fails on few or sparse views | exhaustive matching ≤ 150 images, sequential + loop detection for video, `single_camera=True`; accept the largest map and report the registered fraction; Mip-NeRF 360 ships COLMAP sparse models; VGGT stays a stub |
| Mask → Gaussian lifting is noisy (floaters, under-segmentation) | vote across ≥ 3 views with visibility tests, strip outliers before the OBB, merge labels by 3D IoU, carry `confidence`; GeometricRefiner corrects pose/size |
| Mesh collisions unstable | boxes by default (as Mundo); CoACD convex pieces only for dynamic objects that need them; `settle()` asserts penetration and velocities |
| Kaggle quota is wall time; sessions end | `-t` on every push, in-stage `--max-minutes`, `TimeBudget` checkpoints, ping-pong kernels, fp16 / mp4 outputs under 20 GB |
| Refiner memory on 16 GB | fixed prompt embedding precomputed and the text encoder dropped; fp32 master weights + GradScaler; gradient checkpointing; strict go/no-go from the probe — measured 3.3 GB at 17×256×256 (headroom for batch > 1, 33 frames or 384 px); the open risk is now quality: 40 probe steps leave the conditioning path untrained, and a LoRA run of several GPU-hours is needed before LPIPS can be judged |
| Model downloads blocked in the dev environment | all downloads happen inside Kaggle into `world2-models`; tests use random-weight stand-ins |
| A comparison with Mundo uses a different capture or benchmark | Check the [published inference code](https://github.com/Luo-Yihang/Mundo) against `docs/00-mundo-analysis.md` §7. Keep performance claims tied to our own runs. |

## 4. Longer roadmap (after M6)

The viewer is part of the v1.0 installation handoff. S7 and S8 belong to v2.0. The
following research ideas have no release date. Physical robot execution would require a
separate project under [PRD §6](05-prd.md).

- **VLM refinement**: plug a vision-language model into the `Refiner` protocol for semantic fixes
  (missing objects, categories, articulation guesses) on top of the geometric loop.
- **Articulated objects**: drawers, doors and lids as `mobility: articulated` with joint
  estimation from masks over time.
- **Meshes everywhere**: SuGaR/TSDF object meshes with CoACD colliders; differentiable
  physics refinement (MuJoCo MJX) of mass and friction from observed motion.
- **Real robot policies**: use the world as a simulator for navigation and manipulation policies
  (SplatSim-style sim2real), evaluate on a real Go2 if available.
- **Refiner acceleration**: distillation or causal video models for interactive rendering of
  unobserved regions, if the M5 gate ever passes.
