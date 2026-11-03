# 03 — Evaluation plan and results

- **Status:** accepted (gates); §4.1 filled from the first green smoke kernel (2026-11-02, v5); other
  results tables empty until the first Kaggle runs
- **Last updated:** 2026-11-02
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
| M2 | real-scene proxy | ≥ 6 named objects; median proxy-vs-mask IoU ≥ 0.5 across views | `proxy/metrics.json` |
| M2 | program → MJCF | `scene.xml` loads; `settle()` ends with all dynamic objects at rest | `eval.sim_sanity` |
| M3 | determinism | same seed → byte-identical `rollout.npz` | `tests/test_rollout_determinism.py`, `eval.sim_sanity` |
| M3 | contacts | max penetration ≤ 5 mm after settle; velocities ≈ 0 | `eval.sim_sanity` |
| M3 | render alignment | object silhouettes in `seg.npz` match the proxy render; depth consistent with rasterized depth (median abs diff < 2 cm on SimRoom) | `eval.video_metrics` |
| M3 | throughput | 1000 rollouts × 64 frames rendered within the 4 GPU-h budget | kernel log |
| M4 | latent prediction | error at horizon 4 beats the copy-last baseline by ≥ 30 % | `jepa/metrics.json` |
| M4 | planning | success ≥ 50 % on 20 navigation goals (reach within 0.5 m); A* baseline reported alongside | `jepa/plan_eval.json` |
| M4 | critic | AUROC ≥ 0.8 separating real rollouts from corrupted ones (shuffled frames, teleported objects) | `jepa/metrics.json` |
| M5 | refiner probe | peak memory < 14 GB and < 8 s/step at 16×256×256 fp16, else abandon | `refiner/probe.json` |
| M5 | refiner quality | LPIPS(refined, splat target) < LPIPS(proxy, target) on held-out camera paths | `refiner/metrics.json` |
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
- **Planning success**: fraction of goals where the robot base ends within 0.5 m of the goal
  without a collision within 200 steps.
- **Critic AUROC**: energy of real vs. corrupted clips, area under the ROC curve.

## 4. Results (filled from Kaggle outputs)

### 4.1 Smoke (M0)

Kernel `shengruan/world2-smoke-simroom` v5, 2026-11-02 (v6 on 2026-11-03 reproduced it: 790 s wall,
376 s probes, same numbers within noise), `ok: true`, 600 s wall (210 s stack install incl. SAM 2 from
git, 305 s gsplat JIT build, 387 s probes), 2× Tesla T4 15 360 MiB, driver 580.178.04.

| Field | Value |
|---|---|
| Kaggle torch / CUDA / Python | torch 2.11.0+cu128 / CUDA 12.8 / Python 3.13.15 (gsplat 1.5.3, pycolmap 4.2.1, mujoco 3.17.0, transformers 5.16.1, diffusers 0.40.0) |
| gsplat fwd+bwd, SimRoom 91.6k Gaussians @640×480 | fwd 7.5 ms per render (v6, after a warm-up render; v5's 38 s figure included the 305 s JIT build), bwd ok, peak 0.06 GB |
| SAM 2.1-small one image (s, peak GB) | 5.4 s incl. model load, 2.03 GB, 2 segments on the probe image |
| V-JEPA 2 ViT-L 16×256×256 (s, peak GB) | 0.96 s per 16-frame clip (15.6 s incl. load), 1.98 GB, latent `[1, 8, 16, 1024]`, finite |
| MuJoCo EGL render | ok (240×320, mean 144.6); settle: max penetration 1.3e-5 m, max speed 7e-11 m/s |
| pycolmap on 20 SimRoom views @640×480 (s) | 28.8 s, 20/20 registered, 1 452 points, 1 map (exhaustive) |
| mp4 write + read (8 frames) | 0.3 s |

Earlier versions: v1 looked for the source under `/kaggle/input/world2-src` (Kaggle mounted it at
`/kaggle/input/datasets/shengruan/world2-src`); v2 passed a `str` where `install_gpu_stack` wanted a
`Path`; v3/v4 failed gsplat and pycolmap on gsplat 1.5.3's `backgrounds` shape assertion in packed
mode (the wrapper now composites the background itself).

### 4.2 Reconstruction (M1)

| Scene | Views | Steps | PSNR | SSIM | LPIPS | #Gaussians | T4 minutes |
|---|---|---|---|---|---|---|---|
| mipnerf360_room | — | — | — | — | — | — | — |
| mipnerf360_garden | — | — | — | — | — | — | — |
| simroom (pose error) | — | — | — | — | — | — | — |

### 4.3 Proxy (M2)

| Scene | Objects found | Recovered (IoU ≥ 0.5) | Median mask IoU | Settles |
|---|---|---|---|---|
| simroom | — | — | — | — |
| mipnerf360_room | — | — | — | — |

### 4.4 Simulation and rendering (M3)

| Scene | Rollouts | Deterministic | Max penetration (mm) | Depth diff (cm) | Frames/s |
|---|---|---|---|---|---|
| simroom | — | — | — | — | — |
| mipnerf360_room | — | — | — | — | — |

### 4.5 JEPA predictor and planning (M4)

| Scene | Latent error h=1 / h=4 (vs copy-last) | Planning success (CEM / A*) | Critic AUROC |
|---|---|---|---|
| simroom | — | — | — |
| mipnerf360_room | — | — | — |

### 4.6 Refiner (M5, only if the probe passes)

| Probe peak GB | s/step | LPIPS proxy→target | LPIPS refined→target | Decision |
|---|---|---|---|---|
| — | — | — | — | — |
