# world2 — a customized world model from photos of one place

`world2` turns a dense set of photos (or a video) of a real place into an **explicit, persistent,
editable world** you can look around in, modify, and simulate: a Gaussian-splat reconstruction for
appearance, a **scene program** (objects, poses, sizes, mass, friction, mobility) for state, MuJoCo
for physics, a splat compositor for photoreal video, and a **JEPA latent predictor** trained on the
world's own rollouts for fast planning and plausibility scoring.

It is an open-source re-think of [Mundo: Customized World Model](https://mundo-world-model.github.io/)
(NTU MMLab + ACE Robotics, Oct 2026) built from COLMAP, 3D Gaussian Splatting (gsplat), SAM 2,
MuJoCo and V-JEPA 2, sized to train on Kaggle's free T4 GPUs. See `docs/00-mundo-analysis.md` for the
analysis and `docs/01-architecture.md` for the design.
The [research study in Vietnamese](docs/07-spatial-intelligence-research.md) examines how to verify
whether a robot can still pass through a doorway after someone moves a chair in the reconstructed room.
The [follow-up study](docs/08-decision-sufficient-world-state.md) asks how much state a decision needs
and tests that question on recorded simulated drives. Its [implementation roadmap](docs/09-world-state-roadmap.md)
separates CPU experiments, independent room measurements and later model comparisons. Both are proposals in Vietnamese.

```
photos ─► COLMAP ─► gsplat ─► SAM2 masks ─► object Gaussians + boxes ─► scene_program.json ─► MuJoCo
      ─► rollouts ─► one-call splat compositor (rgb / depth / proxy / seg) ─► V-JEPA 2 latents
      ─► action-conditioned predictor ─► CEM planner + prediction-energy critic
```

## Capture roadmap

**Last updated** — 2026-12-20 · [Accepted allocation](memory/DECISIONS.md#adr-054--adr-053-accepted-installation-and-pilot-exits-accepted-2026-12-16)

The [product roadmap](docs/04-roadmap-and-risks.md#product-roadmap) and [PRD](docs/05-prd.md)
define three releases. The [current phone guide](docs/runbooks/phone-capture.md) covers the
flat engineering trial. The first two product workflows below still need implementation and
field evidence.

| Release | Workflow |
|---|---|
| v1.0 | [One measured zone](docs/specs/S6-360-footage.md) internally for the project owner. The living-room installation needs a stitched 360° walk, scale check, private replay and coverage gaps. Require the separate flat phone control and an A* report before and after an edit. |
| v1.1 | Invited staff [set up a small site by phone and check revisions](docs/specs/S6b-phone-at-scale.md). Compare latent planning with A* on edits. A complete, safe pilot can record a negative decision. Expand only at the agreed quality with fewer visits and lower cost per verified outcome. |
| v2.0 | Explore few-view and single-image worlds. Label generated content separately from observed evidence. |

## Status

[360° capture](docs/specs/S6-360-footage.md#63-cutting-views) now checks projection and cuts
a documented panorama into calibrated perspective views. The 12 synthetic views scored
45.12–47.67 dB against direct renders. `world2 cut-views --verify` checks the original
decoder indices and replays the export. The [Sprint 2 T4 checks](docs/results/s6-sprint2.md)
held out 15 of 120 synthetic panoramas with zero overlap. Changing excluded pixels
left training and scores unchanged.

[Sprint 3](docs/results/s6-sprint3.md) solved all 96 synthetic views at eight camera
positions from the video alone. A stationary turn failed the translation check.
Using only camera height to set scale, the solver measured a separate 1 m length
as 1.000064 m in the revised run. The two synthetic runs differed by 2.61 mm.

[Sprint 4](docs/results/s6-sprint4.md) checks a synthetic installation report
and two S5 replays. The reviewer can narrow the approved area while keeping the
original boundary and every gap visible.
[Nine of fourteen criteria](docs/specs/S6-360-footage.md#7-acceptance-criteria) are checked.
A registered field rehearsal and the installation remain open. The
[local export-only experiment](docs/runbooks/kaggle-run.md#local-export-only-experiment)
can test camera registration from a tagged MP4 without the original recording.
Its outputs are ineligible for field acceptance.

The [scoreboard](#scoreboard-acceptance-gates) comes from the [stored reports](docs/results/).
The [Room](docs/results/mipnerf360_room.acceptance.json),
[Garden](docs/results/mipnerf360_garden.acceptance.json) and
[SimRoom](docs/results/simroom.acceptance.json) reports share one open decision on whether the
simulated object outlines match the saved labels. They have zero binding failures. The local
checks and [CI run 50638252068](https://github.com/shengvic/world2/actions/runs/50638252068) cover commit `fbfe7aaf4e78`.
Room retains its shared-checkpoint exception (ADR-023). All three retain the dense depth
exception (ADR-024).

The [archived phone report](docs/results/living_room.acceptance.json) keeps the first run.
All 20 goals were skipped and the original planning row failed. ADR-043 now requires
20 completed drives before scoring. The [later guided run](docs/results/living_room.t1218.md)
reached 20/20 under the living-room exception for C3 B (0.005, ADR-054 D2). The new PLY
review remains pending.

On 2026-12-14 the owner approved all three original PLY checks. The phone column still shows the first
run. The [current review](docs/runbooks/living-room-verification.md) separates that record from its
re-score and explains the colour fix, the C3 B decision and the single-room study. The
[19 December SimRoom check](docs/results/simroom.md) recovered 8/8 objects and measured median
silhouette IoU 0.992 with no missing or extra masks in 64 fresh frames. It still awaits owner
review. The [Garden T4 checks](docs/results/mipnerf360_garden.verification.md) passed.
All runs finished at step 7,000, the largest shared-checkpoint PSNR gap was 0.03992 dB,
and 64,000 frames used 1.40491 GPU-hours. The [Chrome viewer measurement](docs/results/viewer.md) meets S5-A10 on the owner's M1 Pro Mac.

**15 December phone comparison.** The [private candidate](docs/results/living_room.campaign.json)
ran from capture to report on unchanged product code. It reached **14/20 goals** and rendered
1,000 × 64 frames in **1.623 allocated GPU-hours**. All 896 sampled drive positions were on floor
excluded at the standard coverage cut. Restart PSNR and mask agreement missed their limits.
The [comparison and next tests](docs/runbooks/living-room-verification.md#10-acceptance-and-next-decisions)
are separate from the archived phone column below.

**17 December checks.** The [phone repairs](docs/results/living_room.repair.md) brought all T4
restart gaps to **0.00000 dB** and both fitted and exported mask IoU to **0.53420**. These
checks ended at proxy. S4 and the new PLY review remain open. After the [door-width study](docs/results/door-width.md),
the [paired room edit](docs/results/mipnerf360_room.edit-comparison.md) reached **15/20 goals before
and 16/20 after**, with two plans changed and no refusals. The worst view still fails at
**37.81 dB**. The ADR-054 D6 exception covers that demo only.

**17 December full S4 run.** The [fresh camera solve and full T4 run](docs/results/living_room.r1217.md)
with both fixes reproduced the restart result. Mask IoU missed at **0.49959545** for both fit
and export, and naming missed at **0/19**. The planner reached 20/20 on one 0.88 m² region
using C3 B (`coverage_min_frac = 0.005`, ADR-054 D2). S4 remains open. The new PLY review
is pending. The scoreboard below retains the original phone run.

**18 December floor check.** [Replaying the same capture and masks](docs/results/living_room.floor.md)
with the corrected floor gave **0.55996** fitted and exported mask IoU on Kaggle CPU.
CLIP named **13 of 82** boxes. The sampler filled **18/20** requests with C3 B
(0.005, ADR-054 D2). No drives ran on this proxy. The PLY review remains pending.

**18 December full S4 run.** The [goal sampling fix and T4 rerun](docs/results/living_room.r1218.md)
filled both earlier 18/20 draws to **20/20**. The fresh solve already supplied 20 distinct
pairs at seed 0. The planner completed all 20 drives and reached **17/20** under C3 B
(0.005, ADR-054 D2). Fitted and exported IoU were both **0.57560**, CLIP named **14/80**
objects and restart gaps were zero. The new PLY review stays pending. The scoreboard
keeps the original run.

**18 December localization check.** The [drive replay and photo comparison](docs/results/living_room.localization.md)
found the same three misses with perfect pose feedback. The planner still reached **17/20**.
Using map depth to match real photos reduced median position error from **25.85 cm to 1.64 mm**
on the same 40 views. A separate 31 views from the same capture measured **1.50 mm**.
All 71 met both the 10 cm and 5° limits relative to COLMAP. PLY review stays pending.

**18 December planner fix and full S4 rerun.** [Route guidance on Kaggle T4](docs/results/living_room.t1218.md)
recovered goals 3, 4 and 18 on the original r1218 routes, taking **17/20 to 20/20**.
On a fresh reconstruction, all four planner variants reached **20/20** under C3 B
(0.005, ADR-054 D2) with zero blocked frames. A direct steering control also reached
20/20 in fewer commands. One headline finish was just inside 0.50 m. Restart gaps
were zero, fitted and exported mask IoU were **0.58958**, and CLIP named **9/72**.
The new PLY and shared silhouette reviews remain pending. S4 stays open.

The milestone run of 2026-11-09 is kept below as history. See `memory/SESSION_LOG.md` for the day-by-day log and
`docs/04-roadmap-and-risks.md` for what comes next.

## Quick start (CPU, no downloads)
```bash
make install          # uv sync
make check            # ruff + mypy + pytest on the synthetic SimRoom + docs-check (generated blocks current)
make check-fast       # the edit loop: the same without the tests marked slow (40 to 72 s on 2026-12-07, machine loaded; ADR-040)
make synth            # out/simroom: GT scene program, cameras.json, renders
make e2e-cpu          # out/e2e: capture → recon → proxy → sim → render → jepa with CPU stand-ins
```

## Kaggle T4 (GPU)
```bash
make kaggle-src                       # upload the repo snapshot dataset (private)
make kaggle-smoke                     # 10-minute probe: versions, gsplat/SAM2/V-JEPA/MuJoCo-EGL/pycolmap
make kaggle-push STAGE=recon SCENE=mipnerf360_room
make kaggle-status STAGE=recon SCENE=mipnerf360_room && make kaggle-output STAGE=recon SCENE=mipnerf360_room
```
Runbook: `docs/runbooks/kaggle-run.md`.

## Results

The thesis in one paragraph: the world is **explicit** (a Gaussian splat for appearance, a `scene_program.json` of
boxes with mass, friction and mobility for state), **MuJoCo** is the only source of dynamics, the **splat itself is the
renderer** (one rasterization per frame gives rgb, depth, flat proxy colours and object ids), and a **JEPA latent
predictor** trained on the world's own rollouts gives fast planning and a plausibility critic. Diffusion appears only as
an optional, gated **refiner** that repaints proxy video when edited or unobserved content must look photoreal; it is
never a training target and never the renderer the pipeline depends on (ADR-002 / ADR-012).

### Scoreboard (acceptance gates)

Every cell below is generated by `uv run world2 docs-sync` from the acceptance reports; `make docs-check` (part of
`make check`) fails when the block is stale. Each scene's page ([`simroom`](docs/results/simroom.md),
[`mipnerf360_room`](docs/results/mipnerf360_room.md), [`mipnerf360_garden`](docs/results/mipnerf360_garden.md),
[`living_room`](docs/results/living_room.md), numbers only) holds the full gate table with its evidence hashes;
gates and history are in [`docs/03-eval-plan.md`](docs/03-eval-plan.md), images and commentary in
[`docs/results/README.md`](docs/results/README.md).

<!-- scoreboard:start -->
Generated by `uv run world2 docs-sync` from `docs/results/*.acceptance.json`; do not edit by hand. A cell is value · status; `legacy` marks evidence from the 2026-11-09 window split, `logged` a gate that does not count, `via` a gate measured on another scene.

| Gate | [`living_room`](docs/results/living_room.md) | [`mipnerf360_garden`](docs/results/mipnerf360_garden.md) | [`mipnerf360_room`](docs/results/mipnerf360_room.md) | [`simroom`](docs/results/simroom.md) |
|---|---|---|---|---|
| `M0.smoke_ok` | true · pass | true · pass | true · pass | not in scope |
| `M0.smoke_minutes` | 81.78 · pass | 81.78 · pass | 81.78 · pass | not in scope |
| `M0.check_green` | — · pending | true · pass | true · pass | not in scope |
| `M1.psnr` | 27.63 · pass | 25.08 · pass | 31.87 · pass | not in scope |
| `M1.ssim` | 0.9298 · pass | 0.802 · pass | 0.9375 · pass | not in scope |
| `M1.ply_opens` | — · pending | true · pass | true · pass | not in scope |
| `M1.colmap_position` | 0.0009841 · pass · via simroom | 0.0009841 · pass · via simroom | 0.0009841 · pass · via simroom | 0.0009841 · pass |
| `M1.colmap_rotation` | 0.01668 · pass · via simroom | 0.01668 · pass · via simroom | 0.01668 · pass · via simroom | 0.01668 · pass |
| `M1.resume_steps` | — · pending | true · pass | true · pass | not in scope |
| `M1.resume_psnr` | — (ADR-023 shared-prefix; default —) · pending | 0.03992 (ADR-023 shared-prefix; default 0.05946) · pass | 0.07464 (ADR-023 shared-prefix; default 0.1535) · exception | not in scope |
| `M2.simroom_recovery` | 0.875 · pass · via simroom | 1 · pass · via simroom | 1 · pass · via simroom | 1 · pass |
| `M2.named_objects` | 11 · pass | 28 · pass | 23 · pass | not in scope |
| `M2.mask_iou` | 0.511 · pass | 0.5816 · pass | 0.5284 · pass | not in scope |
| `M2.mjcf_settles` | true · pass | true · pass | true · pass | not in scope |
| `M2.settle_displacement` | — | 1.331e-05 · pass · logged | 0.3844 · fail · logged | not in scope |
| `M3.determinism` | true · pass | true · pass | true · pass | not in scope |
| `M3.penetration` | 3.733e-05 · pass | 1.331e-05 · pass | 0.0001063 · pass | not in scope |
| `M3.silhouette_alignment` | — · pending · via simroom | — · pending · via simroom | — · pending · via simroom | — · pending |
| `M3.depth_alignment` | 0.01745 (ADR-024 dense-profile; default 0.02362) · exception · via simroom | 0.01745 (ADR-024 dense-profile; default 0.02362) · exception · via simroom | 0.01745 (ADR-024 dense-profile; default 0.02362) · exception · via simroom | 0.01745 (ADR-024 dense-profile; default 0.02362) · exception |
| `M3.throughput` | — · pending | 1.405 · pass | 1.587 · pass | not in scope |
| `M4.latent_gain` | 0.3798 · pass | 0.4438 · pass · legacy | 0.3501 · pass | not in scope |
| `M4.pose_error` | 0.06706 · pass | 0.02784 · pass · legacy | 0.06521 · pass | not in scope |
| `M4.planning` | 0 · fail | 1 · pass · 20 of 20 `planning.n_goals` · legacy | 1 · pass · 20 of 20 `planning.n_goals` | not in scope |
| `M4.critic_auroc` | 0.8404 · pass | 0.9028 · pass · legacy | 0.8578 · pass | not in scope |
| `M4.blocked_auroc` | 0.9599 · pass · logged | — · pending · legacy · logged | 0.9614 · pass · logged | not in scope |
| `M4.blocked_motion` | not in scope | not in scope | — · pending · logged | not in scope |
| `M5.probe_memory` | not in scope | not in scope | 3.296 · pass | not in scope |
| `M5.probe_step_time` | not in scope | not in scope | 1.072 · pass | not in scope |
| `M5.lpips` | not in scope | not in scope | 0.3644 · pass | not in scope |
| `M6.report_regenerated` | [done] · pass | [done] · pass | [done, partial] · pass | not in scope |
| `S3.source_unchanged` | not in scope | not in scope | true · pass · logged | not in scope |
| `S3.locality_psnr` | not in scope | not in scope | 37.81 · fail · logged | not in scope |
| `S3.settle_penetration` | not in scope | not in scope | 0.0001063 · pass · logged | not in scope |
| `S3.determinism` | not in scope | not in scope | true · pass · logged | not in scope |
| `S4.registered_frac` | 0.9262 · pass · logged | not in scope | not in scope | not in scope |
| `S4.real_reloc_position` | 0.2242 · fail · logged | not in scope | not in scope | not in scope |
| `S4.real_reloc_rotation` | 3.299 · pass · logged | not in scope | not in scope | not in scope |
| `S4.scale_error` | not in scope | not in scope | not in scope | not in scope |
| `S4.gpu_hours` | 2.254 · pass · logged | not in scope | not in scope | not in scope |
| **Status** | **fail** · 16 pass · 1 fail · 6 pending · 1 exception · 9 not in scope | **pending** · 22 pass · 0 fail · 1 pending · 1 exception · 13 not in scope | **pending** · 24 pass · 0 fail · 1 pending · 2 exception · 5 not in scope | **pending** · 3 pass · 0 fail · 1 pending · 1 exception · 34 not in scope |
<!-- scoreboard:end -->

### 2026-11-09 milestone run (window split)

History, not acceptance evidence: the hand-kept table of the first M0–M6 run (2026-11-03 → 2026-11-09), measured on
the window split before the clean rollout-split evaluation. The numbers come from each stage's `metrics.json`, collected
by one CPU `eval` kernel per scene (`world2-eval-mipnerf360-room-final`, `world2-eval-mipnerf360-garden-final`). The
garden page still shows them below its acceptance block; the room page was rebuilt on 2026-11-17 from the clean chain
(`world2-eval-mipnerf360-room-clean`, v3 since the S1 closure) and no longer holds the room column. The scoreboard
above is what counts.

| M | Metric (gate) | `room` (311 views, indoor) | `garden` (185 views, outdoor, open layout) |
|---|---|---|---|
| M1 | recon PSNR / SSIM on held-out views (≥ 24 / ≥ 0.80) | **31.87 / 0.937** (600k Gaussians, 7k MCMC steps; recon v1) | **25.08 / 0.802** (800k Gaussians; recon v1) |
| M2 | proxy boxes (dynamic) · median proxy-vs-mask IoU (≥ 0.5) · settles | **67 (9) · 0.53** · yes, 0.1 mm penetration (proxy v2) | **39 (5) · 0.58** · yes (proxy v2) |
| M2 | named objects by the CLIP pass (≥ 6 on room; ADR-015) | **24 of 67** named, ≈ 21 right on the spot check (name_objects v3) | 28 of 39 named, ≈ 15 right — precision ≈ 55 % outdoors (v3) |
| M3 | rollouts · determinism (byte-identical replay) | **300 × 60 frames**, 11.5 % deliberately blocked frames; bit-exact CPU re-sim of 30 pulled rollouts (rollouts -v6 v2) | **200 × 60 frames**; identical actions and robot poses on replay (rollouts v1) |
| M4 | predictor vs copy-last at h = 4 on held-out windows (≥ 30 % better) | **−38 %** by window, −40 % by rollout (jepa_train -v8, 12k steps on press rollouts) | **−44 %** (jepa_train v1, 16k steps) |
| M4 | critic AUROC real vs corrupted clips (≥ 0.8) | **0.88** (shuffle 1.00 · reverse 1.00 · wrong actions 0.63) | **0.90** (1.00 · 1.00 · 0.71) |
| M4 | pose head at the planning horizon (< 0.3 m) · blocked-step head | **0.025 m / 2.4°** · AUROC 1.00 held-out, 0.48 closed-loop | **0.028 m / 1.4°** · no blocked head |
| M4 | planning, 20 goals, **dead-reckoned** (headline, ADR-014) · true pose · A* | **20 / 20** with commanded heading + re-localisation every 5 steps (jepa_plan_eval -v9-reloc); 18 / 20 without re-localisation · 19 / 20 · 20 / 20 | **19 / 20** with the commanded heading (jepa_plan_eval -v8) · 20 / 20 · 20 / 20 |
| M5 | refiner probe (< 14 GB, < 8 s/step at 17 × 256 × 256) | **3.30 GB, 1.07 s/step** (refiner_probe v3) | not run (per-scene LoRA; room first) |
| M5 | refiner LPIPS refined vs proxy on held-out clips (refined < proxy) | **0.364 vs 0.792** on 30 / 30 clips, PSNR 15.1 vs 7.8 dB, 12.9 s per 17-frame clip, peak 4.4 GB (refiner_eval -v2) | — |
| M6 | one eval kernel regenerates the page (every stage found) | `eval -final` v1: 9 / 9 stages | `eval -final` v1: 7 / 7 stages |

**GPU hours** (T4 session time; dual-T4 kernels counted once): smoke ≈ 1.6 h, recon 0.6 h, proxy 0.9 h, rollouts 2.6 h,
JEPA chains 11.0 h (eight rounds of features / train / plan-eval across both scenes), refiner 4.2 h, eval 0 (CPU) —
**≈ 21 GPU-h** against the 35 h plan (`docs/04-roadmap-and-risks.md` §1 has the per-milestone comparison).

#### What it looked like

Rollout frames (first and last of a 5 s rollout) as **rgb · proxy · seg** from one compositor call; the robot and the
pushed objects move in all three together:

| `room`, follow camera (rollouts) | `garden`, follow camera (rollouts) |
|---|---|
| ![room r00000](docs/results/mipnerf360_room/r00000_follow_rgb_proxy_seg.png) | ![garden r00000](docs/results/mipnerf360_garden/r00000_follow_rgb_proxy_seg.png) |

Object names (CLIP over SAM 2 mask crops, the first ten named boxes of `room`; nine are right):

![names room](docs/results/mipnerf360_room/name_objects_v3_sheet_first10.png)

Refiner (recipe v2, held-out orbit clip r00059, LPIPS 0.30): rows = **proxy · refined · splat target**, columns = frames
0, 5, 11, 16. The refiner keeps the proxy's layout and paints the room's appearance learned from its own rollouts:

![refiner v2 r00059](docs/results/mipnerf360_room/refiner_eval_v2_r00059_proxy_refined_target.png)

### How to reproduce

`docs/runbooks/kaggle-run.md` is the step-by-step: Kaggle token, `make kaggle-src && make kaggle-smoke`, the stage
chain per scene, suffixed re-runs (`--suffix`, `--upstream-suffix`), pinned dataset versions (`--pin`) and the final
`eval` push that regenerates a results page (§4 of the runbook). `docs/02-kaggle-orchestration.md` lists every kernel
that produced a number above, with its commit.

## Layout
```
src/world2/{common,capture,recon,proxy,sim,render,jepa,eval,kaggle}   configs/   kaggle/{templates,kernels}
docs/   memory/{DECISIONS,SESSION_LOG,GLOSSARY}.md   tests/
```
