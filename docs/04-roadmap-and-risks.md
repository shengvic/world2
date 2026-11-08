# 04 — Roadmap, milestones and risks

- **Status:** accepted (M0–M6 plan); GPU-hour figures are `[estimate]`
- **Last updated:** 2026-11-08
- **Related:** `docs/02-kaggle-orchestration.md`, `docs/03-eval-plan.md`, `memory/DECISIONS.md`, `memory/SESSION_LOG.md`

## 1. Milestones

| M | Scope | Kaggle kernel(s) · GPU-h | Exit criteria |
|---|---|---|---|
| M0 | scaffold, docs 00–04 + ADR-001..007, synthetic SimRoom, CPU splat renderer, Kaggle CLI wrapper, smoke kernel, `fetch_data` CPU kernel (Mip-NeRF 360 `room` + `garden` at `images_4`; `playroom` backup) | `smoke` 10 min ×2–3 · 0.5 | `make check` green locally and on CI (3.11/3.13); smoke report green; datasets `world2-src`, `world2-wheels`, `world2-models`, `world2-data` exist |
| M1 | ingest + COLMAP + resumable gsplat trainer (MCMC cap 600k–1M, ≤ 1k px, 7k–15k it) + NVS metrics + PLY export | `recon` ×2 scenes · 4 | PSNR ≥ 24 / SSIM ≥ 0.80 on held-out views `[estimate]`; PLY opens in SuperSplat; SimRoom COLMAP pose error < 2 cm / 1° |
| M2 | SAM 2 masks → Gaussian ids → planes → OBBs → `scene_program.json` (+ Mundo geometry export) → MJCF; GeometricRefiner | `proxy` · 3 | SimRoom ≥ 80 % objects at 3D IoU ≥ 0.5; room ≥ 6 named objects, median proxy-vs-mask IoU ≥ 0.5; MJCF loads and settles — **named objects: 24 / 67 on room (≈ 21 right on the spot check) and 28 / 39 on garden (≈ 15 right) by the CLIP pass of 2026-11-08 (ADR-015, docs/03 §4.3)** |
| M3 | MuJoCo World, robots, occupancy + A*, action DSL, rollouts, one-call compositor, rollout dataset | `rollouts` (300–1000 × 64 frames @ 256 px; sharded over both T4s) · 4 | determinism; no penetration > 5 mm after settle; depth/seg aligned with RGB |
| M4 | V-JEPA features, action-conditioned predictor, CEM planner, critic, eval | `jepa-features`, `jepa-train`, `jepa-plan-eval` · 8 | latent error at h=4 beats copy-last by ≥ 30 %; planning success ≥ 50 % on 20 goals; critic AUROC ≥ 0.8 |
| M5 | optional refiner: probe (Wan2.1-1.3B LoRA at 16×256×256 fp16, fixed prompt embedding precomputed so the ≈ 11 GB T5 is dropped) → go/no-go → LoRA train (resumable) | `refiner-probe` 1 h, `refiner-train` ≤ 9 h · 12 (cut first) | probe < 14 GB and < 8 s/step else abandon — **probe passed 2026-11-07 (3.30 GB, 1.07 s/step; ADR-011)**; LPIPS(refined, target) < LPIPS(proxy, target) — **passed 2026-11-08: 0.313 vs 0.787 on 12 held-out clips after 3 000 LoRA steps (1.7 GPU-h; ADR-012, docs/03 §4.6); confirmed by the v2 recipe the same day: 0.364 vs 0.792 on 30 held-out rollouts of the v6 chain, UniPC + CFG, 2.2 GPU-h (ADR-011 outcome)** |
| M6 | eval kernel → `eval/report.md`, docs results, runbook, session log | `eval` · 2 | all metrics reproducible from one `make kaggle-push STAGE=eval` |

≈ 35 GPU-hours in total over 3–4 weeks (≤ 30 h in any week; weekly ≈ 5 / 7 / 10 / 14 h).

## 2. Cut order if behind

1. M5 refiner entirely (the splat compositor stays the renderer) — *moot since 2026-11-08: M5 exit criteria met on room (ADR-013); the refiner remains optional and per scene.*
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
