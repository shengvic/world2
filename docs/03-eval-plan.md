# 03 — Evaluation plan and results

- **Status:** accepted (gates); results filled as Kaggle stages complete (M1–M4 on mipnerf360_room: planning 15/20 on the third chain, 20/20 with the obstacle-aware planner and the true pose / 13/20 dead-reckoned (v7) / **18/20 dead-reckoned with the commanded heading** (v8 tuned → v9, ADR-013 / ADR-014; true pose 19/20) → **20/20 dead-reckoned with the commanded heading and re-localisation against the splat every 5 steps** (v9-reloc headline, ADR-014 amendment); **M1–M4 on mipnerf360_garden on the first chain**: open-ground layout, planning 16/20, v7 planner 17/20 dead-reckoned / 20/20 true pose, **v8 ADR-014 protocol 19/20 dead-reckoned**)
- **Last updated:** 2026-11-08
- **Related:** `docs/04-roadmap-and-risks.md`, `docs/02-kaggle-orchestration.md`, `src/world2/eval/`

## 1. Principles

- Every stage emits `metrics.json`; `world2 eval` folds them into `eval/report.{json,md}` from
  one Kaggle push. Numbers in this document come only from those files (no hand-typed results).
- Synthetic SimRoom has ground truth for everything (cameras, boxes, poses), so it carries the
  hard gates; real scenes carry the sanity gates.
- Thresholds marked `[estimate]` are first guesses for a T4 budget; revise them after the first run
  and record the change in `memory/DECISIONS.md`.

## 2. Gates per milestone

| M | Metric | Gate | Measured by |
|---|---|---|---|
| M0 | smoke report | gsplat / SAM 2 / V-JEPA 2 / MuJoCo-EGL / pycolmap all OK with timings and peak memory in < 10 min; `make check` green locally and on CI (3.11 + 3.13) | `smoke_report.json`, CI |
| M1 | novel-view quality (held-out every 8th view) | PSNR ≥ 24, SSIM ≥ 0.80 `[estimate]` on Mip-NeRF 360 `room` at 7k iterations; `splats.ply` opens in SuperSplat | `recon/metrics.json` |
| M1 | COLMAP accuracy on SimRoom renders | pose error < 2 cm translation / 1° rotation after Sim(3) alignment to GT | `eval.recon_metrics.pose_error` |
| M1 | resumability | kill at 2k steps, re-run, identical final step count and PSNR within 0.1 dB | `recon` resume test |
| M2 | SimRoom object recovery | ≥ 80 % of GT objects recovered with 3D IoU ≥ 0.5 | `eval.proxy_metrics` |
| M2 | real-scene proxy | ≥ 6 named objects; median proxy-vs-mask IoU ≥ 0.5 across views — **passed on mipnerf360_room (24 named of 67 by the CLIP pass, ADR-015; IoU 0.53) and mipnerf360_garden (28 named of 39, 12 of them wrong — see §4.3; IoU 0.58)** | `proxy/metrics.json`, `name_objects/metrics.json` |
| M2 | program → MJCF | `scene.xml` loads; `settle()` ends with all dynamic objects at rest | `eval.sim_sanity` |
| M3 | determinism | same seed → byte-identical `rollout.npz` | `tests/test_rollout_determinism.py`, `eval.sim_sanity` |
| M3 | contacts | max penetration ≤ 2 cm after a 2 s settle (MuJoCo soft contacts under stacked boxes); velocities ≈ 0 | `eval.sim_sanity` |
| M3 | render alignment | object silhouettes in `seg.npz` match the proxy render; depth consistent with rasterized depth (median abs diff < 2 cm on SimRoom) | `eval.video_metrics` |
| M3 | throughput | 1000 rollouts × 64 frames rendered within the 4 GPU-h budget | kernel log |
| M4 | latent prediction | error at horizon 4 beats the copy-last baseline by ≥ 30 % | `jepa/metrics.json` |
| M4 | pose head | held-out position error of the predictor's pose head at the planning horizon < 0.3 m (prerequisite for the metric planning objective; planning still runs when it fails) | `jepa/plan_eval.json` |
| M4 | planning | success ≥ 50 % on 20 navigation goals (reach within 0.5 m) **dead-reckoned** (start pose + commanded heading + the pose head's translation, ADR-014; the true-pose run is the ablation); A* baseline reported alongside | `jepa/plan_eval.json` |
| M4 | critic | AUROC ≥ 0.8 separating real rollouts from corrupted ones (shuffled frames, teleported objects) | `jepa/metrics.json` |
| M5 | refiner probe | peak memory < 14 GB and < 8 s/step at 16×256×256 fp16, else abandon — **passed on mipnerf360_room (3.30 GB, 1.07 s/step at 17×256×256; §4.6)** | `refiner_probe/probe.json` |
| M5 | refiner quality | LPIPS(refined, splat target) < LPIPS(proxy, target) on held-out camera paths — **passed on mipnerf360_room (0.313 vs 0.787, 12 / 12 clips; §4.6)** | `refiner_eval/metrics.json` |
| M6 | reproducibility | `eval/report.md` regenerated from scratch by one `make kaggle-push STAGE=eval` | kernel log |

## 3. Metric definitions

- **PSNR / SSIM / LPIPS**: computed on held-out views at training resolution; LPIPS uses the AlexNet
  weights cached in `world2-models`.
- **Pose error**: after Sim(3) alignment of estimated to ground-truth camera centres (Umeyama),
  report median translation error (m) and median rotation error (degrees).
- **3D IoU**: axis-aligned IoU between the recovered box and the GT box in the world frame; an
  object counts as recovered when its best-matching box has IoU ≥ 0.5 and the same class.
- **Mask IoU**: for each view, IoU between the rendered proxy silhouette of an object and the
  segmentation mask assigned to it; the per-object median over views is reported.
- **Penetration**: `-min(contact.dist)` over all contacts after `settle()`.
- **Latent error**: mean L1 between predicted and encoded latent tokens at horizon h, normalised
  by the copy-last baseline (predict `z_t` for `z_{t+h}`).
- **Pose-head error**: the predictor's pose head run in the planner's regime (context true steps,
  then its own rollout) against the robot's true pose relative to the first context step; mean
  position error (m) and absolute heading error (degrees) per horizon step on the held-out windows,
  next to how far the robot really moved (the error of predicting no motion).
- **Planning success**: fraction of goals where the robot base ends within 0.5 m of the goal
  without a collision within 200 steps.
- **Critic AUROC**: energy of real vs. corrupted clips, area under the ROC curve.

## 4. Results (filled from Kaggle outputs)

### 4.1 Smoke (M0)

| Field | Value |
|---|---|
| Kaggle torch / CUDA / Python | — |
| gsplat fwd+bwd 5k Gaussians @256 px (ms) | — |
| SAM 2.1-small one image (s, peak GB) | — |
| V-JEPA 2 ViT-L 16×256×256 fp16 (s, peak GB) | — |
| MuJoCo EGL render | — |
| pycolmap on 12 SimRoom views (s) | — |

### 4.2 Reconstruction (M1)

| Scene | Views | Steps | PSNR | SSIM | LPIPS | #Gaussians | T4 minutes |
|---|---|---|---|---|---|---|---|
| mipnerf360_room (recon v1, 2026-11-04) | 311 at 779 × 519 (every 8th held out; 8 of the 39 held-out views scored, `max_val_views`) | 7 000 (gsplat MCMC) | 31.87 | 0.937 | — (LPIPS weights not cached) | 600 000 (cap) | 14 (stage 832 s, kernel 984 s) |
| mipnerf360_garden (recon v1, 2026-11-07) | 185 at 1297 × 840 → **1024 × 663** (`max_image_side`; every 8th held out, 8 of 24 scored) | 7 000 (gsplat MCMC) | **25.08** (per view 21.0–27.7) | **0.802** | — | 800 000 (cap) | 17 (stage 1036 s incl. a 320 s gsplat JIT build on the cu130 image, kernel 1086 s) |
| simroom (pose error) | — | — | — | — | — | — | — |

### 4.3 Proxy (M2)

| Scene | Objects found | Recovered (IoU ≥ 0.5) | Median mask IoU | Settles |
|---|---|---|---|---|
| simroom | — | — | — | — |
| mipnerf360_room (proxy v2, 2026-11-04) | 67 boxes (9 dynamic; no GT) | n/a (no GT) | 0.53 (37/67 ≥ 0.5; mean 0.29 → 0.51 by refinement) | yes (2 s settle: 0.1 mm penetration, 3 mm/s) |
| mipnerf360_garden (proxy v2, 2026-11-07, `layout: open`) | 39 boxes (5 dynamic; no GT; no names — SAM 2 gives none): table top, hedges / ivy wall as tall boxes, bench, planters, the vase and ball; v1 had lifted the lawn/patio into a 5.8 × 5.6 × 0.35 m slab (fixed: room-sized thin boxes are ground) | n/a (no GT) | **0.58** (26/39 ≥ 0.5; mean 0.34 → 0.55 by refinement) | yes (2 s settle: 0.01 mm penetration, deterministic); floor polygon 67 m² (16-vertex hull of the dense lawn), 0 walls, no ceiling; robot grid 27.7 m² free in one patch |
| mipnerf360_room, `name_objects` v3 (ff8c562, CPU, 2026-11-08, ADR-015): CLIP ViT-B/32 over 5 mask crops per box from the proxy v2 output, threshold p ≥ 0.35 and ≥ 3 / 5 views | **24 named of 67** (sofa 6, shelf 5, piano 4, monitor 3, armchair 2, plant, rug, window, backpack; mean p 0.63; 10 boxes used the projected-Gaussian box because no segment held ≥ 30 % of them); the 43 others stay `object_<id>` (mostly sofa / ottoman fragments and clutter with p 0.14–0.37 or split votes) | spot check on the contact sheet (`docs/results/mipnerf360_room/name_objects_v3_sheet_first10.png`): **9 / 10 of the first ten named by id are right** (sofa ×4, armchair ×2, piano ×2, plant; the 2.9 m TV wall unit came out `monitor` — counted right as a screen) and 1 wrong (the blue footstool → `rug`); over all 24 the only other clear miss is a loudspeaker → `monitor` (not in the vocabulary) and one blurry shelf poster is undecidable → **≈ 21 / 24 right** | unchanged (0.53; names do not move boxes) | unchanged (names never change the physics) |
| mipnerf360_garden, `name_objects` v3 (ff8c562, CPU, 2026-11-08, ADR-015): same pass over the proxy v2 output (masks at 1024 × 663, frames 1297 × 840) | **28 named of 39** (garden_table 19, flower_pot 4, bush 3, wheelbarrow, ball; mean p 0.68) | spot check (`docs/results/mipnerf360_garden/name_objects_v3_sheet_first10.png`): **5 / 10 of the first ten by id are right** (the table ×3, bush ×2 incl. the ivy wall), 5 wrong — the 7.7 m and 4.0 m hedge / wall boxes behind the table, a 2.2 m tree-trunk box and the dried-flower arrangement in the vase all come out `garden_table` because the round table fills their padded crops; over all 28: ≈ 15 right (table parts, bushes, the big vase and planters as `flower_pot`, the steel ball), 12 wrong (10 of them `garden_table` on vase pieces and background boxes, a closed parasol → `wheelbarrow`), 1 undecidable. Precision ≈ 55 %: the padded crop carries the dominant object of the view, so the pass needs mask-only crops (background blanked) or a per-class size prior before it can be trusted outdoors | unchanged (0.58) | unchanged |

### 4.4 Simulation and rendering (M3)

| Scene | Rollouts | Deterministic | Max penetration (mm) | Depth diff (cm) | Frames/s |
|---|---|---|---|---|---|
| simroom | — | — | — | — | — |
| mipnerf360_room (rollouts **v5**, 2026-11-06) | 300 × 60 frames as v4, policy mix 94 A* (random start heading) + 206 random walks: turning in 55 % of frames (v4: 4 %), stopped 10 %, reversing 3.5 %, full speed 15 % (v4: 61 %) | yes (replayed open-loop segments; pre-simulated on the robot grid, 0 blocked steps in walks) | 0.1 (2 s settle, 2.7 mm/s) | n/a | ≈ 8 per T4 (stage 1127 s on 2 × T4) |
| mipnerf360_garden (rollouts v1, 2026-11-07, open layout) | 200 × 60 frames (5 s at 12 fps, 256 × 192, follow / first / orbit) on 2 × T4: 65 A* + 135 random walks, turning 42 % of frames, stopped 3 %, reversing 3.6 %, full speed 23 %; robot and cameras on the covered lawn (coverage mask blocks 39 % of the grid) | yes (pulled r00000–r00005 replay locally with identical actions and robot poses; object poses within 1e-11) | 0.01 (2 s settle, deterministic) | n/a | ≈ 12 per T4 (0.08 s/frame; stage 805 s on 2 × T4) |
| mipnerf360_room (rollouts v4, 2026-11-05) | 300 × 60 frames (5 s at 12 fps, 256 × 192, follow / first / orbit) on 2 × T4 | yes (pulled `rollout.npz` = local CPU re-sim bit-exactly) | 0.1 (2 s settle, 2.7 mm/s) | n/a (no GT; robot-pixel depth 0.1–0.2 m in front of the robot centre, as its box front face) | ≈ 8 per T4 (rgb+depth, seg, proxy; 0.12 s/frame) |

### 4.5 JEPA predictor and planning (M4)

| Scene | Latent error h=1 / h=4 (vs copy-last) | Pose head (held-out, at the horizon) | Planning success (CEM / A*) | Critic AUROC |
|---|---|---|---|---|
| simroom | — | — | — | — |
| mipnerf360_garden (jepa v1 predictor, **v7 planner**, ADR-010, 2026-11-07) | as above (same predictor) | as above: 0.028 m / 1.4° (gate ✓); closed-loop one-step error 0.032 m dead-reckoned / 0.029 m true pose (current-step frame) | **Dead-reckoned 17 / 20** (misses 3, 16, 19: 5 / 27 / 50 blocked moves, drift 0.78 / 0.59 / 2.44 m at the end; hits drift 0.10–0.50 m; mean closest 0.57 m from 2.31 m) vs **true-pose ablation 20 / 20 with 0 blocked moves** (mean closest 0.46 m; goal 19 goes round the table along a 3-corner A* path, 3.43 m for 2.91 m straight) vs A* 20 / 20 — gate ✓, and the ≥ 17 / 20 dead-reckoned target met on this scene | as above (0.92) |
| mipnerf360_garden (jepa v1 = v6 config, open layout, 2026-11-07) | 0.40 / 0.46 vs copy-last 0.70 / 0.85 → **−42 % / −44 %** (held-out, horizon 6, 16 k steps on 4 200 windows; all windows −43 % / −46 %; h = 6: −41 %) | **0.028 m / 1.4°** at h = 6 in rollout mode (robot moved 0.58 m; 0.014 m / 0.9° at h = 1), 420 held-out windows; gate < 0.3 m ✓; closed-loop one-step error 0.05–0.12 m on free goals, 0.27–0.38 m on goals pressed against obstacles | **16 / 20** (same default protocol as room v6) vs A* 20 / 20 — **gate ≥ 10 / 20 ✓ (and ≥ 50 %)**; mean closest 0.64 m from 2.31 m (longer goals than room's 1.59 m: open lawn); the 16 hits need 8–27 steps and 0.9–2.6 m of driving with no blocked moves (goal 17: 12), the 4 misses stop 0.9–2.5 m away with 50–73 blocked moves of 80 (the table / hedge band, as room's misses) | **0.92** (shuffle 1.00, reverse 1.00, wrong actions 0.75; 200 clips) |
| mipnerf360_room (jepa **v9-reloc** = the v8 predictor, ADR-014 protocol + **re-localisation against the splat every 5 steps**, 2026-11-08) | as v8 (same predictor). Held-out under both split protocols: **by window −38 %** at h = 4 (630 windows of 270 rollouts; the v8 training split) and **by rollout −40 %** (630 windows of 30 rollouts) — both `seen_in_training`: the v8 checkpoint was trained with the window split, so a by-rollout split holds out no rollout it never saw; the first clean by-rollout number needs a `split: rollout` retrain | as v8: pose 0.025 m (window) / 0.020 m (rollout) at h = 6, blocked AUROC 1.000 under both splits; closed-loop one-step error 0.032 m; **blocked head closed-loop AUROC 0.475** at 256 × 192 (0.50 at 128 × 96 in v8, 0.49 in v9): resolution is not the cause | **Dead-reckoned (headline) 20 / 20** — start pose + commanded heading + the pose head's translation, corrected every 5 planner steps against the observed frame by rendering the explicit world at a coarse-to-fine grid of candidate poses (±0.3 m / ±15°, then ±0.1 m / ±5°; 47 corrections, estimate drift 0.115 m before → 0.051 m after each, mean shift 0.11 m, drift at the end 0.07 m vs 0.18 m without, heading 0.3°; 52 blocked moves / 29 re-plans / 7 back-offs vs 85 / 50 / 10; mean closest 0.44 m from 1.59 m; 30 s per goal). The two v9 misses are hits: goal 6 (wedged in v9) reached in 36 steps after 39 blocked moves and 6 back-offs, goal 7 (1.10 m of drift in v9) in 14 steps once its first correction pulled 0.41 m of drift to 0.04 m. Ablations: **no re-localisation 18 / 20** (the v9 row), **head heading + re-localisation 20 / 20** (v8 head heading alone 13 / 20: drift 0.14 m / 4.3° at the end, the corrections cancel on average — 0.148 m before and after — because a wrong heading makes the photometric search trade heading for position, but they hold the heading error at 1–11° instead of 38–98°), **true pose 19 / 20** (the v9 row) vs A* 20 / 20 — gate ✓, the ≥ 18 / 20 target met with margin. Caveat: the observation is itself a splat render, so the photometric match is at its best case; the number measures what re-localisation does to dead-reckoning drift, not camera-to-splat robustness | as v9 (0.88, wrong actions 0.63) |
| mipnerf360_room (jepa **v9** = the v8 predictor, ADR-014 protocol: commanded heading, back-off, 256 × 192 observations, 2026-11-08) | as v8 (same predictor) | as v8 held-out (0.025 m; blocked AUROC 1.000 window-split); closed-loop one-step error 0.032 m; **blocked head closed-loop 0.000 on every refused step at 256 × 192 too** (AUROC 0.49) | **Dead-reckoned (headline) 18 / 20** (misses 6: wedged, 40 blocked moves, 6 back-offs, 0.76 m short; 7: 1.10 m of translation drift over 3.24 m driven; heading drift 0° on every goal, mean position drift 0.18 m, mean closest 0.47 m, 85 blocked moves / 50 re-plans / 10 back-offs in all) vs **true-pose ablation 19 / 20** (goal 6 wedged: 75 blocked moves, 12 back-offs — the back-off reverses, the carrot pulls back in) vs A* 20 / 20 — gate ✓, ≥ 17 / 20 ✓ | 0.88 on the training window (wrong actions 0.63) |
| mipnerf360_garden (jepa v1 predictor, **v8 = ADR-014 protocol**, 2026-11-08) | as above | as above (0.028 m); no blocked head | **Dead-reckoned 19 / 20** (v7: 17 / 20; miss 2 wedged against the table band, 40 blocked moves, 6 back-offs; heading drift 0°, mean drift 0.16 m, mean closest 0.54 m from 2.31 m) vs **true pose 20 / 20, 0 blocked moves** vs A* 20 / 20 — gate ✓ | 0.90 (wrong actions 0.71) |
| mipnerf360_room (jepa **v8** = rollouts v6 with press segments + blocked-step head, ADR-013, 2026-11-08) | 0.47 / 0.56 vs copy-last 0.70 / 0.90 → **−33 % / −38 %** at h = 1 / 4 (held-out, horizon 6, 12 k steps on 6 300 windows; h = 6: −34 %) — gate ✓, lower than v6's −40 / −44 % because 11.5 % of the frames now carry no motion | **0.025 m / 2.4°** at h = 6 (robot moved 0.43 m; 0.011 m at h = 1), gate ✓; **blocked head AUROC 1.000** held-out (precision 0.91, recall 0.99 at 0.5, 3 780 steps, positive rate 11 %; gate ≥ 0.8 ✓) but **0.50 closed-loop** (probability 0.011 on average on the 111 executed steps the grid refused); closed-loop one-step pose error 0.036 m dead-reckoned / 0.034 m true pose | v7 planner + blocked-aware dead reckoning (`blocked_threshold` 0.5, CEM `blocked_weight` 2.0). **Dead-reckoned 13 / 20** (misses 0, 1, 2, 6, 7, 10, 17 with 10–67 blocked moves, 0.48–1.26 m **and 38–98° heading** drift at the end; the 13 hits drift 0.04–0.28 m and 1–19°; mean closest 0.69 m; the blocked head held the estimate on 2 steps in 20 episodes) vs **true-pose ablation 20 / 20** (6 blocked moves, mean closest 0.44 m) vs A* 20 / 20 — gate ✓, the ≥ 17 / 20 dead-reckoned target missed again; the position drift per step is the same on free and blocked steps (0.019 / 0.013 m): the heading drift, not the blocked translation, is what sends the robot into the band. **Tuned re-run (`-v8-tuned`, `yaw_source: command`): dead-reckoned 18 / 20** — the heading integrates the commanded rotation (exact in the simulator; a real robot's odometry) and the translation still comes from the pose head: misses 9 (0.58 m at the end, 29 blocked moves) and 10 (wedged, 67 blocked moves); heading drift 0° on every goal, position drift 0.02–0.41 m (mean 0.18 m), 141 blocked moves in all, mean closest 0.53 m — the ≥ 17 / 20 target met under that protocol | **0.88** (shuffle 1.00, reverse 1.00, wrong actions 0.65; 200 clips) |
| mipnerf360_room (jepa **v7** = the v6 predictor, obstacle-aware planner, ADR-010, 2026-11-07) | as v6 (same predictor: −40 % / −44 %) | as v6: 0.020 m / 1.8° at h = 6 (gate ✓); closed-loop one-step error, now measured against the frame the head predicts and in the current-step frame: **0.037 m** dead-reckoned (0.02–0.06 per goal), 0.030 m with the true pose | A*-on-the-proxy waypoints (lookahead 0.9 m), CEM collision term 4.0 on the grid inflated by a further 0.1 m, poses anchored at the last context step. **Dead-reckoned (headline) 13 / 20** (the planner's pose = start pose + the pose head's one-step predictions; misses 0, 2, 6, 7, 10, 17, 18 with 14–43 blocked moves of 80 and 0.43–1.54 m of drift at the end — every miss ends with the planner believing it has arrived, predicted goal distance 0.01–0.06 m, while the robot is 0.7–1.6 m away; the 13 hits drift 0.011 m per step, 0.04–0.26 m at the end, 1 blocked move in total; mean closest 0.58 m) vs **true-pose ablation 20 / 20** (4 blocked moves in all 20 episodes, mean closest 0.45 m, 7–20 steps, 14 s per goal) vs A* 20 / 20 — gate ≥ 10 / 20 ✓ either way; the session's ≥ 17 / 20 dead-reckoned target missed. Kernel v1 of the same id (poses in the head's native first-context-step frame, collision 2.0, no margin): 13 / 20 dead-reckoned, 15 / 20 true pose — the collision term never fired on the stuck goals because after blocked steps the head imagines context motion | as v6 (0.91) |
| mipnerf360_room (jepa **v6** = v5 features + pose head, 2026-11-07) | 0.43 / 0.51 vs copy-last 0.71 / 0.90 → **−40 % / −44 %** (held-out, horizon 6, 16 k steps; all windows −40 % / −45 %; h = 6: −40 %) | **0.020 m / 1.8°** at h = 6 in rollout mode (robot moved 0.28 m; 0.009 m / 1.0° at h = 1), 630 held-out windows; gate < 0.3 m ✓; closed-loop one-step error 0.07 m on free goals, 0.15–0.22 m on goals pressed against obstacles | **15 / 20** (default protocol: start heading ±0.8 rad off, moving goal clip, 16-frame clips, 4-step context; CEM horizon 6 × 96, cost = latent + 2.0 × metres to the goal pose + 0.3 × heading) vs A* 20 / 20 — **gate ≥ 10 / 20 ✓ (and ≥ 50 %)**; mean closest 0.64 m from 1.59 m; the 15 hits need 7–39 steps and 0.76–2.02 m of driving, the 5 misses stop 1.1–1.5 m away with 61–69 blocked moves of 80 (the metric term drives into the inflated obstacle band: the pose head does not predict blocked moves) | **0.91** (shuffle 1.00, reverse 1.00, wrong actions 0.72; 200 clips) |
| mipnerf360_room (jepa **v5** on rollouts v5, 2026-11-06) | 0.40 / 0.49 vs copy-last 0.71 / 0.91 → **−44 % / −46 %** (held-out split; all windows −45 % / −49 %) | — (no pose head) | **1 / 20** (default protocol with the moving goal clip, 4-step context + past actions; mean closest 1.26 m from 1.59 m) vs A* 20 / 20; tuned run (16-frame clips for goal and context, CEM horizon 6 × 96): **2 / 20** (mean closest 1.27 m; gate ≥ 10 / 20 missed) | **0.87** (shuffle 1.00, reverse 1.00, wrong actions 0.60; 200 clips) |
| mipnerf360_room (jepa v1, 2026-11-05) | 0.36 / 0.42 vs copy-last 0.70 / 0.84 → **−48 % / −50 %** (all 6 900 windows; val split during training: −47 % / −48 %) | — (no pose head) | **0 / 20** (CEM, default: start heading ±0.8 rad off the goal) vs A* 20 / 20; tuned run (facing the goal, forward-only, CEM horizon 6 × 128 samples): **2 / 20** (mean closest approach 1.09 m from 1.59 m; gate ≥ 10 / 20 missed) | **0.93** (shuffle 1.00, reverse 1.00, wrong actions 0.80; 200 clips) |

### 4.6 Refiner (M5, only if the probe passes)

| Scene / kernel | Probe peak GB | s/step | LPIPS proxy→target | LPIPS refined→target | Decision |
|---|---|---|---|---|---|
| mipnerf360_room, `refiner_probe` v3 (523a0eb, T4, 2026-11-07): Wan2.1-T2V-1.3B fp16 + LoRA r16 on 240 attention projections + widened patch embedding (12.1 M trainable), 17 × 256 × 256 (5 × 32 × 32 latents = 1 280 DiT tokens), batch 1, 8 real (proxy, rgb, context) clips from rollouts v5, gradient checkpointing, VAE off the GPU while training | **3.30** (reserved 3.70; 4.74 incl. VAE encode/decode; weights 3.38 with the VAE) | **1.07** (first step 1.95); 20-step Euler inference 6.2 s + decode 5.3 s per 17 frames | not measured (MAE/255: proxy 77, refined 49 — the refined clip after 40 steps is an unconditioned Wan sample, see the grid) | — | **go** on the cost gate (3.3 GB < 14, 1.07 s < 8); loss 0.29 → 0.22 (mean of first / last 5 of 40 steps, noisy: 0.12–0.66); no OOM, fallback unused; the quality gate (LPIPS) needs the `refiner-train` kernel (not run: no LoRA training in this phase) |
| mipnerf360_room, `refiner_train` v1 + `refiner_eval` v1 (6659611, T4, 2026-11-08): 3 000 LoRA steps at batch 2 on 320 clips (160 rollouts × 2, native 256 × 192 = 960 tokens), held-out velocity loss 0.354 → 0.123; eval on 12 held-out clips (every 10th rollout), 20 Euler steps, LPIPS-AlexNet | 3.54 (train), 4.42 (eval) | 1.41 (batch 2); sampling 9.3 s per 17-frame clip | **0.787** (PSNR 7.7 dB, SSIM 0.36) | **0.313** (PSNR 17.1 dB, SSIM 0.48; VAE round trip of the target 0.038 / 30.5 dB) | **pass: 12 / 12 clips** (per clip 0.25–0.44 vs 0.68–0.86); the refined clips follow the proxy layout and reproduce the room's appearance (sofa, side table, floor, curtains) learned from the scene's own rollouts, with splat floaters cleaned up; small objects are approximated and the worst clip (r00009, a fast first-person turn) hallucinates plants / rug where the proxy packs many small boxes — see `docs/results/README.md` |
