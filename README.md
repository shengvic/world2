# world2 — a customized world model from photos of one place

`world2` turns a handful of photos (or a video) of a real place into an **explicit, persistent,
editable world** you can look around in, modify, and simulate: a Gaussian-splat reconstruction for
appearance, a **scene program** (objects, poses, sizes, mass, friction, mobility) for state, MuJoCo
for physics, a splat compositor for photoreal video, and a **JEPA latent predictor** trained on the
world's own rollouts for fast planning and plausibility scoring.

It is an open-source re-think of [Mundo: Customized World Model](https://mundo-world-model.github.io/)
(NTU MMLab + ACE Robotics, Oct 2026) built from COLMAP, 3D Gaussian Splatting (gsplat), SAM 2,
MuJoCo and V-JEPA 2, sized to train on Kaggle's free T4 GPUs. See `docs/00-mundo-analysis.md` for the
analysis and `docs/01-architecture.md` for the design.

```
photos ─► COLMAP ─► gsplat ─► SAM2 masks ─► object Gaussians + boxes ─► scene_program.json ─► MuJoCo
      ─► rollouts ─► one-call splat compositor (rgb / depth / proxy / seg) ─► V-JEPA 2 latents
      ─► action-conditioned predictor ─► CEM planner + prediction-energy critic
```

## Status

**M0–M6 done on two real scenes** (Mip-NeRF 360 `room` and `garden`, 2026-11-03 → 2026-11-09, ≈ 25 T4 GPU-hours in
all). Every gate in `docs/03-eval-plan.md` is met on both scenes, including the optional refiner; since Part H
(2026-11-09) the planning numbers are pooled over 3 seeds × 20 goals with Wilson 95 % intervals and the room
predictor's held-out numbers come from rollouts it never trained on. See
[Results](#results) below, `memory/SESSION_LOG.md` for the day-by-day log and `docs/04-roadmap-and-risks.md` for what
comes next.

## Quick start (CPU, no downloads)
```bash
make install          # uv sync
make check            # ruff + mypy + pytest on the synthetic SimRoom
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

### Scoreboard (M1–M6)

Numbers come from each stage's `metrics.json`, collected by one CPU `eval` kernel per scene
(`world2-eval-mipnerf360-room-final2`, `world2-eval-mipnerf360-garden-final2`) and rendered into the per-scene pages
[`docs/results/mipnerf360_room.md`](docs/results/mipnerf360_room.md) and
[`docs/results/mipnerf360_garden.md`](docs/results/mipnerf360_garden.md); gates and history are in
[`docs/03-eval-plan.md`](docs/03-eval-plan.md), images and commentary in [`docs/results/README.md`](docs/results/README.md).

| M | Metric (gate) | `room` (311 views, indoor) | `garden` (185 views, outdoor, open layout) |
|---|---|---|---|
| M1 | recon PSNR / SSIM on held-out views (≥ 24 / ≥ 0.80) | **31.87 / 0.937** (600k Gaussians, 7k MCMC steps; recon v1) | **25.08 / 0.802** (800k Gaussians; recon v1) |
| M2 | proxy boxes (dynamic) · median proxy-vs-mask IoU (≥ 0.5) · settles | **67 (9) · 0.53** · yes, 0.1 mm penetration (proxy v2) | **39 (5) · 0.58** · yes (proxy v2) |
| M2 | named objects by the CLIP pass (≥ 6; ADR-015) | **23 of 67** named, ≈ 20 right on the spot check (first ten by id 9 / 10; name_objects v7) | **13 of 39** named, 11 right, 1 wrong, 1 undecidable — precision ≈ 85–92 % with the size prior and combined crops (v7; v3 had 28 named, 12 wrong) |
| M3 | rollouts · determinism (byte-identical replay) | **300 × 60 frames**, 11.5 % deliberately blocked frames; bit-exact CPU re-sim of 30 pulled rollouts (rollouts -v6 v2) | **200 × 60 frames**; identical actions and robot poses on replay (rollouts v1) |
| M4 | predictor vs copy-last at h = 4 on held-out windows (≥ 30 % better) | **−35 %** on 30 held-out rollouts that contributed no training window (jepa_train -v10, rollout split, 16k steps; the earlier −38 % / −40 % of -v8 were window-split, i.e. measured next to training windows) | **−44 %** (jepa_train v1, 16k steps, window split) |
| M4 | critic AUROC real vs corrupted clips (≥ 0.8) | **0.86** on the 30 held-out rollouts (shuffle 1.00 · reverse 0.99 · wrong actions 0.59; jepa_plan_eval -v10) | **0.90** (1.00 · 1.00 · 0.71; first 200 clips) |
| M4 | pose head at the planning horizon (< 0.3 m) · blocked-step head | **0.063 m / 2.7°** on unseen rollouts (-v10; -v8's 0.025 m was window-split) · AUROC 0.97 held-out, 0.50 closed-loop — diagnostic only since Part H (ADR-013 verdict) | **0.028 m / 1.4°** · no blocked head |
| M4 | planning, **3 seeds × 20 goals, dead-reckoned** (headline: commanded heading + re-localisation every 5 steps, ADR-014; Wilson 95 %) · no re-localisation · pose-head heading · true pose · A* | **59 / 60 (91–100 %)** (jepa_plan_eval -v10 / -v10b, v10 predictor) · 58 / 60 (89–99 %) · 39 / 40 (seeds 0–1) · 60 / 60 (94–100 %) · 60 / 60 | **60 / 60 (94–100 %)** (jepa_plan_eval -v9, v1 predictor) · 20 / 20 (seed 0; -v8: 19 / 20) · — · 59 / 60 (91–100 %) · 60 / 60 |
| M5 | refiner probe (< 14 GB, < 8 s/step at 17 × 256 × 256) | **3.30 GB, 1.07 s/step** (refiner_probe v3) | not repeated (same model and clip size; train peak 3.49 GB, 1.39 s/step) |
| M5 | refiner LPIPS refined vs proxy on held-out clips (refined < proxy) | **0.364 vs 0.792** on 30 / 30 clips, PSNR 15.1 vs 7.8 dB, 12.9 s per 17-frame clip, peak 4.4 GB (refiner_eval -v2) | **0.397 vs 0.818** on 20 / 20 clips, PSNR 14.6 vs 9.2 dB, 13.6 s per clip (refiner_train / refiner_eval v1, 1 294 LoRA steps) |
| M6 | one eval kernel regenerates the page (every stage found) | `eval -final2` v1: 9 / 9 stages | `eval -final2` v1: 8 / 9 stages + the plan-eval `-v9` output merged from its pull (Kaggle never marked that run complete) |

**GPU hours** (T4 session time; dual-T4 kernels counted once): smoke ≈ 1.6 h, recon 0.6 h, proxy 0.9 h, rollouts 2.6 h,
JEPA chains 13.9 h (nine rounds of features / train / plan-eval across both scenes; Part H: the clean retrain 1.2 h and
the two 3-seed plan evals 1.5 h), refiner 5.4 h (garden train + eval 1.2 h), naming and eval 0 (CPU) —
**≈ 25 GPU-h** against the 35 h plan (`docs/04-roadmap-and-risks.md` §1 has the per-milestone comparison).

### What it looks like

Rollout frames (first and last of a 5 s rollout) as **rgb · proxy · seg** from one compositor call; the robot and the
pushed objects move in all three together:

| `room`, follow camera (rollouts) | `garden`, follow camera (rollouts) |
|---|---|
| ![room r00000](docs/results/mipnerf360_room/r00000_follow_rgb_proxy_seg.png) | ![garden r00000](docs/results/mipnerf360_garden/r00000_follow_rgb_proxy_seg.png) |

Object names (CLIP over SAM 2 mask crops with a size prior, the first ten named boxes of `room`; nine are right):

![names room](docs/results/mipnerf360_room/name_objects_v7_sheet_first10.png)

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
