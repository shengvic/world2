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

**M0–M6 done on two real scenes** (Mip-NeRF 360 `room` and `garden`, 2026-11-03 → 2026-11-09, ≈ 21 T4 GPU-hours in
all). Every gate in `docs/03-eval-plan.md` is met on `room`; `garden` lacks only the optional refiner. See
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
(`world2-eval-mipnerf360-room-final`, `world2-eval-mipnerf360-garden-final`) and rendered into the per-scene pages
[`docs/results/mipnerf360_room.md`](docs/results/mipnerf360_room.md) and
[`docs/results/mipnerf360_garden.md`](docs/results/mipnerf360_garden.md); gates and history are in
[`docs/03-eval-plan.md`](docs/03-eval-plan.md), images and commentary in [`docs/results/README.md`](docs/results/README.md).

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

### What it looks like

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
