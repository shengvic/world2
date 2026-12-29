# Results

- **Status:** living (images and commentary per round, oldest first within a scene). The generated acceptance
  blocks in `simroom.md`, `mipnerf360_room.md` and `mipnerf360_garden.md` and the README scoreboard are all
  written by `world2 docs-sync` from `<scene>.acceptance.json` (`make docs-check` fails when one is stale); the rest of
  room page comes from the clean eval kernel `shengruan/world2-eval-mipnerf360-room-clean` v3 (run 2026-11-17 local
  time, 2026-11-16 UTC) plus the `edit` stage added from `shengruan/world2-edit-mipnerf360-room-s3demo-v2` v1, the
  rest of the garden page from the eval `-final` kernel of 2026-11-09 (window split, history)
- **Last updated:** 2026-12-29
- **Related:** `docs/03-eval-plan.md` (gates and tables), `docs/runbooks/kaggle-run.md`, `memory/SESSION_LOG.md`

Filled from pulled Kaggle outputs (`out/kaggle/`, not in git). The per-scene pages are regenerated from the `eval`
kernel's `report.json` (`world2 report --json … --acceptance <scene>.acceptance.json`, runbook §4), which keeps the
marked gate block; this page keeps the images and the reading of each round. A page's `## Edits` section (S3-R11)
comes from the `edit` stage, which the eval kernel does not mount: `world2 report --json … --add-artifacts <root>`
adds it (`docs/01-architecture.md` §6.6). An added stage is marked in the JSON (`sources.<stage>.added_by`) and on
the page (named as added in the status line and in Sources).

## S6 synthetic checks on 2026-12-20

[Panorama hold-out and masks](s6-sprint2.md) passed on a private T4 job.
The [measurements](s6-sprint2.json) include support counts, CUDA controls and source hashes.
The [Sprint 3 CPU rehearsal](s6-sprint3.md) recovered eight shared centres for
96 synthetic views and verified an independent length. [Nine criteria](../specs/S6-360-footage.md#7-acceptance-criteria)
are checked. A9–A12 and A14 require field evidence.

## Benchmark verification on 2026-12-29

The [Room](mipnerf360_room.md), [Garden](mipnerf360_garden.md) and [SimRoom](simroom.md)
reports use the same clean commit `d71781d61a6c`. Local checks and [CI run 52474304076](https://github.com/shengvic/world2/actions/runs/52474304076)
passed. The owner approved the comparison on the 64 SimRoom frames, and none of the three
reports has a binding gate pending or failing. The first phone report and subsequent runs retain their recorded
evidence. The later phone reconstructions still await PLY approval.

## Garden on 19 December 2026

The [restart and throughput checks](mipnerf360_garden.verification.md) passed on private
Kaggle T4 workers. All five runs finished at step 7,000. The largest difference between
eight-view mean scores from the same checkpoint was 0.03992 dB. The largest individual
view difference was 0.30342 dB. Each GPU rendered 500 of the 1,000 new rollouts for
1.40491 GPU-hours in total. The [Garden report](mipnerf360_garden.md) has no
binding gate pending or failing.

## SimRoom on 19 December 2026

The [cabinet and desk comparison](simroom.md) shows how fitting physical faces and restoring
ownership changed the masks. The [new direct check](simroom.silhouette-surfaces.json) found
median IoU 0.992 over 209 unions in 64 frames with zero misses or extras. The owner approved
it on 2026-12-29. The new phone PLY review remains pending.

## Phone results on 18 December 2026

The [planner fix and full T4 rerun](living_room.t1218.md) reached **20/20**
on both the original r1218 routes and a new reconstruction using C3 B
(0.005, ADR-054 D2). No guided drive had a blocked frame. The
[measurements](living_room.t1218.json) separate the paired comparison, fresh
run, replay controls and later T4 checks. The new PLY review remains
pending.

The [navigation diagnosis and real-photo check](living_room.localization.md)
replayed all 80 archived drives. With map depth, all 40 original photos and
all 31 other validation views met the position and yaw limits separately.
The [numeric comparison](living_room.localization.json) records both controls
and the private T4 checks. That study left the planner and the PLY review unchanged.

The [full T4 rerun](living_room.r1218.md) sampled and completed **20/20** drives.
The headline planner reached **17/20** under C3 B (0.005, ADR-054 D2).
The [measurements](living_room.r1218.json) include both earlier 18/20 cases replayed
with the new sampler. No binding gate failed. The new PLY and shared silhouette
reviews stay pending.

The [floor and naming replay](living_room.floor.md) passed both proxy thresholds on
Kaggle CPU. The [sampling audit](living_room.floor.json) explains the two exhausted
requests in each corrected proxy. That component check stopped before driving.

## Checks on 17 December 2026

- [Full phone run with both fixes](living_room.r1217.md) covers all ten S4 stages and the
  [measured gates](living_room.r1217.json). Restarts matched. Fitted and exported IoU were
  both 0.49959545, and no object met the naming rules. The new PLY review is pending.
- [Phone restart and box repairs](living_room.repair.md) include the first divergent operation,
  T4 restarts and both fitted and exported box scores. The checks end at proxy.
- [Door-width study](door-width.md) compares nine grid and margin settings over 18,360 cases.
- [Room before and after the edit](mipnerf360_room.edit-comparison.md) gives the 20 paired A*
  drives (FR-E8) and the worst-view replay (FR-E3). The logged 37.81 dB failure stands.

## mipnerf360_room (Mip-NeRF 360 `room`, 311 images at `images_4`)

**Clean chain** (what `mipnerf360_room.md` reports since 2026-11-17, `shengruan/world2-eval-mipnerf360-room-clean` v3,
CPU): recon v1 · proxy v2 · name_objects v7 (step-2 run, 23 named, size prior on, min views 2) · rollouts -v6 v2 ·
jepa_features -v6 v1 · jepa_train -clean-20261109 v1 · jepa_plan_eval -clean-1111 v1 · refiner_probe v3 ·
refiner_train -v2 v1 (`partial`) · refiner_eval -v2 v1. v2 of that kernel did not mount `refiner_probe`, so room
`M6.report_regenerated` failed on it; v3 mounts it with an explicit `--upstream`.
**Edit stage** (S3, added to the page on 2026-11-17 with `world2 report --add-artifacts`; the eval kernel does not
mount it): `shengruan/world2-edit-mipnerf360-room-s3demo-v2` v1 (T4, code at `4d0edb8b`), edit `demo` (move object 26,
remove object 18). The page's `## Edits` row reads: locality minimum 37.8 dB against the 40 dB `[estimate]`
(**fail**; the median is 66.9 dB and view 8 is the worst), hole fraction 0.00012, residue ratio 0.894 (warning),
deterministic, settle penetration 0.000106 m, source unchanged, critic AUROC 0.573 [0.454, 0.684] over 23 valid
pairs (the interval includes 0.5). The four `S3.*` gates are logged, not binding.
The page's critic row is that evaluation's own figure on its clips; the gate `M4.critic_auroc` reads the 30-rollout
audit (`out/validation/remaining-gpu-audit.json`), listed in the page's "Gate evidence outside this page".
**Final chain** (history; the page until 2026-11-17, `world2-eval-mipnerf360-room-final` v1): recon v1 · proxy v2 ·
name_objects v3 · rollouts -v6 v2 · jepa_features -v6 v1 · jepa_train -v8 v1 · jepa_plan_eval -v9-reloc v1 ·
refiner_train -v2 v1 · refiner_eval -v2 v1. The table below is the kernel history of the first rounds.

| Stage | Kernel | Wall | Result |
|---|---|---|---|
| recon | `world2-recon-mipnerf360-room` v1 (T4) | 984 s | gsplat MCMC, 7 000 steps, 600 000 Gaussians, PSNR 31.87 / SSIM 0.937 on 8 held-out views |
| proxy | `world2-proxy-mipnerf360-room` v2 (T4) | 883 s | 67 boxes (9 dynamic), median mask IoU 0.53, room 8.4 × 4.4 × 2.6 m, settles |
| rollouts | `world2-rollouts-mipnerf360-room` v4 (2 × T4) | ≈ 1190 s (stage 1074 s) | 300 rollouts × 60 frames (5 s at 12 fps, 256 × 192), rgb / depth / proxy / seg; deterministic (bit-exact CPU re-sim), 0.1 mm penetration after a 2 s settle |
| jepa_features | `world2-jepa-features-mipnerf360-room` v1 (2 × T4) | 353 s (stage 276 s) | V-JEPA 2 ViT-L fp16, 300/300 rollouts → latents (30, 16, 1024) fp16 each (16-frame clips, 2-frame tubelets, 4 × 4 token pool), 1.07 s per rollout per GPU, all finite |
| jepa_train | `world2-jepa-train-mipnerf360-room` v1 (T4) | 3482 s (stage 3420 s) | predictor d_model 256 × 4 layers, 20 000 steps × batch 32 on 6 900 windows (context 4 + horizon 4), loss 1.03 → 0.56; held-out latent L1 0.37 / 0.44 at h = 1 / 4 vs copy-last 0.70 / 0.85 (**−47 % / −48 %**, gate −30 %) |
| jepa_plan_eval | `world2-jepa-plan-eval-mipnerf360-room` v1 (T4) | 1015 s (stage 946 s, gsplat JIT 393 s) | predictor on all windows −48 % … −50 % at h = 1 … 4; critic AUROC **0.93** (shuffle 1.00, reverse 1.00, wrong actions 0.80); closed-loop CEM navigation **0 / 20** goals (first-person 128 × 96 renders, 40 planner steps = 6.7 s; the robot drove 1.0–3.2 m per goal but its closest approach ≈ the start distance) |
| jepa_plan_eval (tuned) | `world2-jepa-plan-eval-mipnerf360-room-tuned` v1 (T4) | 1447 s (stage 1385 s, gsplat JIT 301 s) | start facing the goal (`yaw_noise 0`), forward-only speed, CEM horizon 6 × 128 samples × 5 iterations: **2 / 20** (goals 4 and 12 reached in 27 and 9 steps; mean closest approach 1.09 m from a 1.59 m mean start distance, 0.2–2.0 m driven per goal, 47 s per goal); critic unchanged (0.93) |
| rollouts **v5** (diverse actions) | `world2-rollouts-mipnerf360-room-v5` v1 (2 × T4, fbf9407) | stage 1127 s | 300 rollouts (94 A* from random headings + 206 random walks): angular action non-zero in **55 %** of frames (v4: 4 %), stopped 10 %, reversing 3.5 %, full speed 15 % (v4: 61 %), mean |ω| 0.37; deterministic, settles (0.1 mm, 2.7 mm/s) |
| jepa_features v5 | `world2-jepa-features-mipnerf360-room-v5` v1 (2 × T4) | 444 s (stage 338 s) | 300/300 rollouts → (30, 16, 1024) fp16 latents, 1.07 s per rollout per GPU, finite |
| jepa_train v5 | `world2-jepa-train-mipnerf360-room-v5` v1 (T4) | 3296 s (stage 3238 s) | same config (20 000 × 32, context 4 + horizon 4, 6 900 windows), loss 1.06 → 0.61 (tf 0.40, rollout 0.43); held-out L1 0.40 / 0.49 at h = 1 / 4 vs copy-last 0.71 / 0.91 → **−44 % / −46 %** (gate −30 %) |
| jepa_plan_eval v5 | `world2-jepa-plan-eval-mipnerf360-room-v5` v1 (T4) | 990 s (stage 933 s) | predictor on all windows −45 % … −49 %; critic AUROC **0.87** (shuffle 1.00, reverse 1.00, wrong actions 0.60); planning with the moving goal clip and a 4-step context + known past actions: **1 / 20** (goal 7 in 28 steps), mean closest 1.26 m from 1.59 m, 1.8–3.9 m driven per goal, 24 s per goal; latent distance to the goal fell along every trajectory (≈ 2.5 → 1.0–1.4) while the robot stayed 0.7–2.0 m away |
| jepa_plan_eval v5 tuned | `world2-jepa-plan-eval-mipnerf360-room-v5-tuned` v1 (T4) | 1568 s (stage 1516 s) | goal and context encoded from 16-frame clips (now the default), CEM horizon 6 × 96 samples × 4 iterations: **2 / 20** (goals 0 and 5 in 40 and 33 steps), mean closest 1.27 m from 1.59 m, 1.7–4.3 m driven per goal, 51 s per goal; latent distances now on the training scale (3.4–4.7 at the start → minima 0.8–1.6) |
| eval v5 | `world2-eval-mipnerf360-room-v5` v1 (CPU) | 75 s | `report.json` over recon, proxy and the v5 rollouts / JEPA kernels; `docs/results/mipnerf360_room.md` regenerated from it (the v1-chain report is in git history) |
| eval | `world2-eval-mipnerf360-room` v1 (CPU) | 61 s | `report.json` / `report.md` over every stage above; `docs/results/mipnerf360_room.md` is the same report regenerated locally (`make report SCENE=mipnerf360_room`) |
| jepa_plan_eval v9-reloc | `world2-jepa-plan-eval-mipnerf360-room-v9-reloc` v1 (T4, cu130, no JIT: the kernel built the cu130 gsplat wheel in 346 s and ran on it) | 1831 s (stage 1407 s) | ADR-014 protocol (commanded heading, back-off, 256 × 192) + **re-localisation against the splat every 5 steps**: **dead-reckoned 20 / 20** (v9 without it 18 / 20, v8 with the head's heading 13 / 20), drift at the end 0.07 m (0.18 m without), 47 corrections pulling the estimate from 0.115 m to 0.051 m of error on average; ablation head heading + re-localisation 20 / 20 (drift 0.14 m / 4.3°); blocked head closed-loop AUROC 0.475 at 256 × 192; held-out by window −38 % / by rollout −40 % at h = 4 (both seen in training for the v8 checkpoint) |
| eval v9-reloc | `world2-eval-mipnerf360-room-v9-reloc` v1 (CPU) | 50 s | `report.json` over the six stages of the chain → `mipnerf360_room.md` (the page until 2026-11-17) |

### JEPA (M4)

The predictor beats copy-last by ≈ 48 % at every horizon and the energy critic separates real
rollouts from time-shuffled or reversed ones perfectly (wrong-action negatives are harder: 0.80),
so the two latent gates pass. Closed-loop planning does not: 0 / 20 goals with the default protocol.
The training rollouts explain most of it — the robot follows simplified A* paths that are almost
always one straight segment at full speed (angular action non-zero in 4 % of latent steps, forward
speed 1.0 in 61 %), so the predictor never saw turning and the CEM's heading dimension is
untrained; with the start heading up to 0.8 rad off the goal the robot wandered (1–3 m driven, many
blocked moves into walls) without closing the distance. The latent objective itself is sound: along
real first-person rollouts the distance to the final view falls monotonically (mean correlation
with time −0.80 over 10 rollouts). The tuned run (facing the goal, forward-only speed, CEM horizon
6 × 128 samples) reached 2 / 20 and closed the mean distance from 1.59 m to 1.09 m, but in most goals
the planner either crept (0.2–0.5 m in 6.7 s) or drove into the inflated obstacle band next to the
start (30–69 blocked moves out of 80). Next: rollouts with random start headings and turning
segments, then retrain (≈ 2 GPU-h); the goal latent (a static 2-frame clip) may also deserve a
short moving clip so it lives in the same part of latent space as the context.

**2026-11-06, rollouts v5 and the JEPA chain again.** The rollout policy now mixes A* navigation
from a uniform random heading with random walks (forward runs at 0.2–1.0 of full speed, arcs, turns
in place up to the maximum rate, stops, occasional reversals), pre-simulated on the robot's grid so
nothing collides: angular action non-zero in 55 % of frames (was 4 %), full speed 15 % (was 61 %).
Two frame strips (first / last of six frames across 5 s):

| follow camera, r00000 (215° of heading sweep) | first person, r00001 (186°) |
|---|---|
| ![v5 r00000](mipnerf360_room/v5_r00000_follow_turn_strip.png) | ![v5 r00001](mipnerf360_room/v5_r00001_first_turn_strip.png) |

Retraining on these latents keeps the prediction gate (−46 % at h = 4) and the critic gate (0.87;
wrong-action negatives got harder, 0.60) but planning reached only **1 / 20** with the default
protocol although the eval now observes every frame, feeds the predictor its 4-step training context
with the executed actions, and encodes the goal from a clip approaching the goal. The per-goal
traces show the objective being minimised (latent distance to the goal ≈ 2.5 → 1.0) without the
distance to the goal shrinking. Over 5 220 pairs of first-person latents from the same rollout the
normalised token MSE is 1.1 at the same pose and heading, 1.6 for 1 rad of heading or 1.2 m of
travel, 1.9 two metres away: the latent carries position, but weakly, under a high floor, and 1 rad
of heading is worth 1.2 m. The eval's distances (2.3–3.3 at the start, minima ≈ 0.9) sit on a
different scale, consistent with V-JEPA's clip-level attention: training latents are encoded from
16-frame clips, the eval encoded an 8-frame context and a 2-frame goal clip. The tuned run encodes
both from 16-frame clips (now the default) with CEM horizon 6 × 96 samples: the distances moved onto
the training scale (start 3.4–4.7, minima 0.8–1.6 against the 1.1 same-pose floor) but planning
reached **2 / 20** (goals 0 and 5), mean closest approach 1.27 m — the gate (10 / 20) is missed
again and the chain stops here for this round. What the planner does now: it turns onto a heading
whose view resembles the goal view and drives 2–4 m in 6.7 s (blocked moves fell from up to 69 to
0–36), but with 1 rad of heading worth 1.2 m of travel in latent space and a floor of ≈ 1.1 the
objective cannot tell "1 m short of the goal" from "at the goal, slightly turned", so most runs
circle at 0.7–2 m. Open: a goal representation with more positional signal (e.g. latents pooled
less aggressively than 4 × 4, a learned goal-distance head on the predictor's own latents, or a
depth/pose-aware goal), and a planning horizon longer than 0.5 m of travel.

### Refiner probe (M5, cost gate only)

Kernel `refiner_probe` v3 (523a0eb): Wan2.1-T2V-1.3B fp16 + LoRA, 40 steps on 8 real clips at 17 × 256 × 256 —
peak 3.30 GB, 1.07 s/step, 20-step inference 6.2 s (**go**; ADR-011, docs/03 §4.6). Rows = frames 0, 5, 11, 16 of
rollout r00000; columns = proxy | refined | target. After 40 steps the refined clip is still an unconditioned Wan
sample (wood-floor hues, no layout from the proxy): the grid shows the plumbing works, not refiner quality.

![refiner probe grid](mipnerf360_room/refiner_probe_v3_proxy_refined_target.png)

### Refiner train + eval (M5 quality gate, 2026-11-08)

`refiner_train` v1: 3 000 LoRA steps (batch 2, 1.41 s/step, peak 3.5 GB) on 320 clips of 160 rollouts at native
256 × 192; held-out velocity loss 0.354 → 0.123. `refiner_eval` v1 on 12 held-out rollouts (every 10th): **LPIPS
0.313 refined vs 0.787 proxy (12 / 12), PSNR 17.1 vs 7.7 dB, SSIM 0.48 vs 0.36**; the VAE round trip of the target
scores 0.038 / 30.5 dB (the latent ceiling). Columns = proxy | refined | target, rows = frames 0, 5, 11, 16. The
refiner has learned the room from its own rollouts: layout from the proxy, appearance (sofa, side table, floor,
curtains) from memory, and it fills the splat's floater streaks; small objects are approximated. r00029 (orbit,
LPIPS 0.25) is typical; r00009 (fast first-person turn, LPIPS 0.44, the worst clip) hallucinates plants and rug
where the proxy packs many small boxes.

| r00029 (orbit) | r00009 (first person, worst) |
|---|---|
| ![r00029](mipnerf360_room/refiner_eval_v1_r00029_proxy_refined_target.png) | ![r00009](mipnerf360_room/refiner_eval_v1_r00009_proxy_refined_target.png) |

### Refiner recipe v2 (M5, Part F, 2026-11-08)

`refiner_train -v2`: the clip's first rgb frame as the context view, conditioning dropout 0.1 (so guidance over the
conditioning is defined), cosine lr, 270 train clips of the **v6** rollouts (one per rollout), 30 rollouts held out by
id; 2 781 of 3 000 LoRA steps before the budget (1.69 s/step, peak 3.5 GB), held-out velocity loss 0.369 → 0.137.
`refiner_eval -v2` on the 30 held-out clips with UniPC (20 steps) + CFG 3: **LPIPS 0.364 refined vs 0.792 proxy
(30 / 30), PSNR 15.1 vs 7.8 dB, SSIM 0.42 vs 0.34**, VAE round trip 0.044; without CFG 0.365 / 15.6 dB / 0.42 — the
guidance pass changes nothing measurable. 12.9 s per 17-frame clip (9.1 s sampling with CFG, 4.9 s without, 3.8 s
decode). Rows = proxy | refined | target, columns = frames 0, 5, 11, 16. The given first frame comes back almost
exactly and the later frames keep the proxy's layout with the room's appearance; the orbit clip r00059 (0.30) is
typical of the good half, the follow-camera turns r00009 (0.39; 0.44 under v1) and r00159 (0.45) smear the mid-turn
frames while the final frame recovers the right furniture.

| r00059 (orbit, 0.30) | r00009 (follow camera, fast turn, 0.39) | r00159 (follow camera, 0.45) |
|---|---|---|
| ![r00059](mipnerf360_room/refiner_eval_v2_r00059_proxy_refined_target.png) | ![r00009](mipnerf360_room/refiner_eval_v2_r00009_proxy_refined_target.png) | ![r00159](mipnerf360_room/refiner_eval_v2_r00159_proxy_refined_target.png) |

### Object names (M2, ADR-015, 2026-11-08)

`name_objects` v3 (CPU, 143 s): CLIP ViT-B/32 zero-shot over the five largest SAM 2 mask crops of each of the 67
proxy boxes, 44-class vocabulary, accepted at p ≥ 0.35 with ≥ 3 / 5 views agreeing. **24 named** (sofa 6, shelf 5,
piano 4, monitor 3, armchair 2, plant, rug, window, backpack). The sheet below is the first ten named by id (label +
the five crops): nine are right — the TV wall unit (id 1) is `monitor`, counted as right for a screen — and the blue
footstool (id 12) is wrong (`rug`). The unnamed 43 are mostly sofa / ottoman fragments and clutter whose probability
stayed under the threshold or whose views disagreed.

![names room](mipnerf360_room/name_objects_v3_sheet_first10.png)

### Rollouts (M3)

Each tile below is one rollout at its first and last frame: **rgb** (splat compositor: real room,
robot and moved objects) · **proxy** (flat-colour boxes, same geometry) · **seg** (object ids from
the lifted Gaussians; orange = robot). Cameras: `follow` (behind the builtin diff-drive robot),
`first` (robot's eye), `orbit` (room orbit).

| | |
|---|---|
| ![r00000 follow](mipnerf360_room/r00000_follow_rgb_proxy_seg.png) | ![r00001 first](mipnerf360_room/r00001_first_rgb_proxy_seg.png) |
| ![r00002 orbit](mipnerf360_room/r00002_orbit_rgb_proxy_seg.png) | ![r00003 follow](mipnerf360_room/r00003_follow_rgb_proxy_seg.png) |
| ![r00004 first](mipnerf360_room/r00004_first_rgb_proxy_seg.png) | ![r00005 orbit](mipnerf360_room/r00005_orbit_rgb_proxy_seg.png) |

What to look for: the robot drives through the real room (piano, plant, sofa are the splat, not a
mesh); pushed dynamic objects move in rgb, proxy and seg together; depth on robot pixels is
0.1–0.2 m nearer than the robot centre, i.e. the front face of its box. Known limits: SAM 2
fragments give noisy, over-segmented ids; views the capture never covered (looking down at the
floor near the room centre, the hallway behind the doorway) show splat floaters — rollouts v4 keep
robot and cameras out of low-density regions (`coverage_mask`).

## mipnerf360_garden (Mip-NeRF 360 `garden`, 185 images at `images_4`, outdoor, `layout: open`)

**Final chain** (what `mipnerf360_garden.md` reports, `world2-eval-mipnerf360-garden-final` v1): recon v1 · proxy v2 ·
name_objects v3 · rollouts v1 · jepa_features v1 · jepa_train v1 · jepa_plan_eval -v8 v1 (19 / 20 dead-reckoned with the
commanded heading, 20 / 20 true pose; the v7 planner reached 17 / 20, the first chain 16 / 20).

The second real scene, run through the whole chain on 2026-11-07 (one chain, one proxy re-run; ≈ 2.5
GPU-h). The lawn is the floor, there are no walls and no ceiling (ADR-009); the full eval report is
`mipnerf360_garden.md`.

| Stage | Kernel | Wall | Result |
|---|---|---|---|
| recon | `world2-recon-mipnerf360-garden` v1 (T4) | 1086 s (stage 1036 s) | 1024 × 663 (`max_image_side`), MCMC 7 000 steps, 800 000 Gaussians, **PSNR 25.08 / SSIM 0.802** on 8 held-out views (gate 24 / 0.80) |
| proxy | `world2-proxy-mipnerf360-garden` v2 (T4) | 837 s (stage 775 s) | open layout: 16-vertex hull of the dense lawn (67 m²), 0 walls; **39 boxes** (5 dynamic), median mask IoU **0.58**, settles; v1 had lifted the lawn into a 5.8 × 5.6 m slab (fixed: room-sized thin boxes are ground) |
| rollouts | `world2-rollouts-mipnerf360-garden` v1 (2 × T4) | 863 s (stage 805 s) | **200 × 60 frames**, 65 A* + 135 walks, turning 42 % of frames; pulled rollouts replay locally with identical actions and robot poses |
| jepa_features | `world2-jepa-features-mipnerf360-garden` v1 (2 × T4) | 326 s (stage 248 s) | 200/200 → (30, 16, 1024) fp16 latents, finite |
| jepa_train | `world2-jepa-train-mipnerf360-garden` v1 (T4) | 4127 s (stage 4053 s) | 16 000 × 32 on 4 200 windows (context 4 + horizon 6, pose head): held-out **−42 % / −44 %** vs copy-last at h = 1 / 4; pose head **0.028 m / 1.4°** at h = 6 |
| jepa_plan_eval | `world2-jepa-plan-eval-mipnerf360-garden` v1 (T4) | 1087 s (stage 1010 s) | critic AUROC **0.92** (wrong actions 0.75); pose gate PASS; **planning 16 / 20** (mean closest 0.64 m from 2.31 m; the 4 misses pressed into the table / hedge band with 50–73 blocked moves) |
| eval | `world2-eval-mipnerf360-garden` v1 (CPU) | 50 s | `report.json` / `report.md` → `mipnerf360_garden.md` |

### Recon and proxy

Held-out views (target | render) and two proxy views (photo | flat-colour boxes; the table is the red
box, the ball under it green, hedges and the ivy wall are tall boxes):

| DSC07956 (24.2 dB) | DSC07988 (21.0 dB, the worst held-out view) |
|---|---|
| ![DSC07956](mipnerf360_garden/recon_DSC07956_target_render.png) | ![DSC07988](mipnerf360_garden/recon_DSC07988_target_render.png) |

![proxy v2](mipnerf360_garden/proxy_photo_proxy_v2.png)

### Object names (M2, ADR-015, 2026-11-08)

`name_objects` v3 (CPU, 170 s) on the 39 garden boxes: **28 named** but only about 15 of them right. The first ten by
id (sheet below) are 5 / 10: the table parts (0, 7, 10) and the bushes (8, the ivy wall 9) are right; the 7.7 m and
4.0 m hedge / wall boxes behind the table (1, 2), a 2.2 m tree-trunk box (3), a shrub box (4) and the dried-flower
arrangement in the vase (5) all come out `garden_table` because the round table fills their padded crops. Among the
rest, the big vase and the planters are `flower_pot`, the steel sphere `ball`, four vase pieces `garden_table` and the
closed parasol `wheelbarrow`. Outdoors the padded crop carries the view's dominant object: the pass needs mask-only
crops (background blanked) or a size prior before its garden names can be used.

![names garden](mipnerf360_garden/name_objects_v3_sheet_first10.png)

### Rollouts (M3)

rgb | proxy | seg at four frames of a rollout (first to last), as for room:

| | |
|---|---|
| ![r00000 follow](mipnerf360_garden/r00000_follow_rgb_proxy_seg.png) | ![r00001 first](mipnerf360_garden/r00001_first_rgb_proxy_seg.png) |
| ![r00002 orbit](mipnerf360_garden/r00002_orbit_rgb_proxy_seg.png) | ![r00004 first](mipnerf360_garden/r00004_first_rgb_proxy_seg.png) |

What to look for: the robot drives on the lawn around the table, the follow camera stays on covered
ground (the coverage mask blocks 39 % of the grid: the hedges and everything beyond them), the splat
shows the usual floaters where the capture looked up at the sky. The seg layer is noisier than room's
(SAM 2 fragments of grass and leaves lifted to small boxes); 28 of the 39 boxes carry CLIP names since `name_objects` v3 (≈ 15 right, below).

### JEPA (M4)

Same protocol as room v6 (pose head, metric planning objective): prediction −44 % at h = 4, critic
0.92, pose head 0.028 m, planning **16 / 20** with 2.3 m mean start distance (room: 15 / 20 at
1.6 m). The hits drive straight to the goal with no blocked moves in 8–27 steps; the four misses are
the room failure mode again — the metric term pulls through the table / hedge band, the robot
presses against the inflated obstacle, and the pose head (trained on collision-free rollouts) keeps
predicting progress (one-step error 0.27–0.38 m on those goals vs 0.05–0.12 m elsewhere).
