# 04 — Roadmap, milestones and risks

- **Status:** accepted (M0–M6 plan) — **M0–M6 done on mipnerf360_room, M0–M4 + M6 on mipnerf360_garden** (2026-11-09; §1 has status and actual GPU-hours per milestone). These are the milestone runs, not the audited state: the S1 acceptance reports of 2026-11-16 read `pending` on room, garden and simroom, with no gate failing (`docs/03` header, `docs/results/<scene>.acceptance.json`)
- **Last updated:** 2026-11-16
- **Related:** `docs/02-kaggle-orchestration.md`, `docs/03-eval-plan.md`, `docs/05-prd.md`, `docs/specs/`, `memory/DECISIONS.md`, `memory/SESSION_LOG.md`

## Current execution priority (2026-11-09)

Requirements, the definition of done and one spec per step are proposed in `docs/05-prd.md`
(§6 roadmap, §8 definition of done) and `docs/specs/S1…S8` (ADR-021, 2026-11-13). The PRD also
proposes a release plan (ADR-022, 2026-11-14): **v1.0** = steps 1–5 below, **v1.1** = step 6
(360 footage) and the items carried from v1.0, **v2.0** = steps 7–8 (few-view and single-image
worlds). Real-robot execution is a potential spinoff project, in no release. None of this
changes the order or the gates below.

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

1. M5 refiner entirely (the splat compositor stays the renderer) — *moot since 2026-11-08: M5 exit criteria met on room (ADR-012); the refiner remains optional and per scene.*
2. Object meshes / CoACD (boxes only, as Mundo).
3. G1 humanoid (keep Go2 or the built-in diff-drive base).
4. Prediction-energy critic (keep the planner).
5. Phone capture (keep Mip-NeRF 360 + SimRoom).
6. CEM planner (keep predictor error evaluation only).

## 3. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Python 3.13 on Kaggle and in the dev environment vs 3.11 in CI | CI matrix 3.11 + 3.13; pin nothing without cp313 wheels (`pycolmap`, `open3d`, `coacd` `[verify]` at smoke time); `uv pip install --system` on Kaggle, never `uv sync` |
| gsplat / torch combination unknown on Kaggle | wheel cache dataset; JIT build fallback (≈ 5–10 min `[estimate]`); gsplat kernels are fp32 (T4 ≈ 8 TFLOPS fp32); expect 6–10 GB with `cap_max` ≤ 1M and ≤ 1k px |
| No bf16 / flash-attention 2 on sm_75 | V-JEPA and SAM 2 under `torch.autocast(float16)` with SDPA; NaN checks in the smoke kernel; predictor trained fp32 |
| COLMAP fails on few or sparse views | exhaustive matching ≤ 150 images, sequential + loop detection for video, `single_camera=True`; accept the largest map and report the registered fraction; Mip-NeRF 360 ships COLMAP sparse models; VGGT stays a stub |
| Mask → Gaussian lifting is noisy (floaters, under-segmentation) | vote across ≥ 3 views with visibility tests, strip outliers before the OBB, merge labels by 3D IoU, carry `confidence`; GeometricRefiner corrects pose/size |
| Mesh collisions unstable | boxes by default (as Mundo); CoACD convex pieces only for dynamic objects that need them; `settle()` asserts penetration and velocities |
| Kaggle quota is wall time; sessions end | `-t` on every push, in-stage `--max-minutes`, `TimeBudget` checkpoints, ping-pong kernels, fp16 / mp4 outputs under 20 GB |
| Refiner memory on 16 GB | fixed prompt embedding precomputed and the text encoder dropped; fp32 master weights + GradScaler; gradient checkpointing; strict go/no-go from the probe — measured 3.3 GB at 17×256×256 (headroom for batch > 1, 33 frames or 384 px); the open risk is now quality: 40 probe steps leave the conditioning path untrained, and a LoRA run of several GPU-hours is needed before LPIPS can be judged |
| Model downloads blocked in the dev environment | all downloads happen inside Kaggle into `world2-models`; tests use random-weight stand-ins |
| Mundo code lands and differs from our reading | `docs/00-mundo-analysis.md` §7 lists what to re-check; the proxy export keeps formats comparable |

## 4. Longer roadmap (after M6)

Where these items now sit (PRD §4 and §6, ADR-022, proposed): **single-image worlds** are release
v2.0 (specs S7 and S8); **360 footage**, not listed here before, is release v1.1 (spec S6); the
**browser viewer** is release v1.0 (spec S5); **real robot policies** are a potential spinoff
project (PRD §6), in no release and outside every definition of done. The other items are not
scheduled.

- **Single-image worlds**: generate the unobserved parts (a generative 3D or video prior) when
  fewer than ~10 views exist; today we require a dense capture.
- **VLM refinement**: plug a vision-language model into the `Refiner` protocol for semantic fixes
  (missing objects, categories, articulation guesses) on top of the geometric loop.
- **Articulated objects**: drawers, doors and lids as `mobility: articulated` with joint
  estimation from masks over time.
- **Meshes everywhere**: SuGaR/TSDF object meshes with CoACD colliders; differentiable
  physics refinement (MuJoCo MJX) of mass and friction from observed motion.
- **Real robot policies**: use the world as a simulator for navigation and manipulation policies
  (SplatSim-style sim2real), evaluate on a real Go2 if available.
- **Browser viewer**: a web splat viewer that loads `splats.ply` + `scene_program.json` and replays
  rollouts (the world as a shareable asset).
- **Refiner acceleration**: distillation or causal video models for interactive rendering of
  unobserved regions, if the M5 gate ever passes.
