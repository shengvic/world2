# Session log — world2

Newest first. Each entry: date, what changed, what's next, open threads.

## 2026-11-03 (later) — Smoke v10 all green; wheels + gsplat JIT cache promoted
- **Done:** one more round approved by the orchestrating session. Smoke kernel v10 (source at 373b9df)
  passed all six checks: mp4 0.41 s · mujoco_egl 1.07 s · gsplat 325 s (315 s JIT build; 91 604
  Gaussians fwd+bwd at 640×480, peak 0.06 GB) · vjepa2 16.3 s, 1.35 s per 16-frame clip, peak 1.98 GB ·
  sam2 5.6 s/image, peak 2.03 GB · pycolmap 28.1 s, 20/20 images registered, 1 058 points. Stage 402 s,
  kernel 632 s. `make kaggle-promote-wheels` → `shengruan/world2-wheels` now has `sam_2`, `lpips`,
  `einops` wheels and `torch_extensions/py313_cu128/gsplat_cuda/gsplat_cuda.so` (23 MB). Smoke now
  mounts `world2-wheels` and times the first (JIT) render separately from the per-frame forward.
- **Next:** (1) optional smoke v11 to confirm the JIT cache restores and read the real gsplat
  per-frame time; (2) `make kaggle-push STAGE=fetch_models SCENE=simroom TIMEOUT=7200 &&
  make kaggle-promote-models`; (3) `fetch_data` for `mipnerf360_room` → promote → recon.
- **Open threads:** kernel-output mount path for `kernel_sources` still `[verify]`; gsplat per-frame
  speed unknown (the 39.5 s "fwd" in v10 was the JIT amortised over 8 renders); SAM 2 found only 2
  segments on the synthetic probe image (expected for a flat image; real-scene recall untested).
  Kaggle budget used today: ~0.6 GPU-h over four smoke kernels.

## 2026-11-03 — First Kaggle T4 smoke runs (v7–v9): 4/6 checks green, gsplat fix pending re-run
- **Done:** Kaggle CLI 2.2.5 works from the dev env (token + `www.kaggle.com` allowed). `make kaggle-src`
  versions `shengruan/world2-src` and now waits for `ready`. Three smoke kernels:
  v7 found no source (Kaggle mounts datasets at `/kaggle/input/datasets/<user>/<slug>/`, not
  `/kaggle/input/<slug>/`); v8 found it but `install_gpu_stack` got a `str` for a `Path`; v9 ran the
  whole stage in 616 s: **mp4 ok, mujoco_egl ok, vjepa2 ok** (latents `[1, 8, 16, 1024]`, 1.46 s per
  16-frame clip, peak 2.0 GB), **sam2 ok** (5.8 s/image at 640×480, peak 2.0 GB), **gsplat failed**
  (gsplat 1.5.3 asserts on `backgrounds` with `packed=True`; its JIT build took 308 s), **pycolmap
  failed** only because its images are rendered with gsplat. Image: Python 3.13.15, torch 2.11.0+cu128,
  driver 580 / CUDA 13.0, 2× T4 15 GB, transformers 5.16.1, mujoco 3.17.0, pycolmap 4.2.1, gsplat 1.5.3.
  Fixes committed (3 commits on main): mount discovery (`paths.kaggle_mounts/kaggle_mount`, used by
  `find_input`, `kaggle_env`, `install_gpu_stack`), robust source lookup + clear failure in `run.py`,
  source extracted to `/kaggle/tmp` (not output), per-stage `margin_s` (smoke 120 s), `SMOKE_TIMEOUT=1800`,
  gsplat background composited in `GsplatRenderer` instead of `backgrounds=`, gsplat JIT build
  saved/restored through the `world2-wheels` dataset, version reporting for sam2/lpips.
  `make kaggle-promote-wheels` uploaded `sam_2`, `lpips`, `einops` wheels to `shengruan/world2-wheels`.
  Docs 02 + runbook updated; 39 CPU tests green.
- **Next:**
  1. `make kaggle-src && make kaggle-smoke` once more (kernel v10) to confirm gsplat + pycolmap go
     green and that the JIT cache lands in `wheels/torch_extensions/`; then `make kaggle-promote-wheels`
     again so later kernels skip the 5-min gsplat build.
  2. `fetch_models` (CPU) → promote; `fetch_data` for `mipnerf360_room` → promote; then recon.
- **Open threads:** kernel-output mount path (`kernel_sources`) still `[verify]` — `find_input` walks
  three levels so either layout works. SIFT on flat-coloured SimRoom renders may register few images
  (the pycolmap check has never run to completion). gsplat 1.5.3 on torch 2.11 is JIT-only (PyPI
  sdist); sam2 from git builds in ~110 s. Kaggle budget used: ~0.4 GPU-h.

## 2026-11-02 — M0–M4 code on CPU; Kaggle kernels generated (no GPU run yet)
- **Done:** Research memo on Mundo (`docs/00`), architecture/data contracts (`docs/01`), Kaggle
  orchestration (`docs/02`), eval plan (`docs/03`), roadmap/risks (`docs/04`), runbook, ADR-001..007.
  Package `world2`: common (OpenCV cameras, wxyz SE3, atomic IO, TimeBudget), capture (ingest,
  pycolmap wrapper, synthetic SimRoom), recon (GaussianSet .pt/.ply, CPU fit + gsplat MCMC trainer,
  NVS metrics), proxy (SAM2/synthetic segmenters, z-buffer mask lifting with co-occurrence merging
  and bounded label growth, floor/room estimation, cluster-filtered yaw boxes with class priors,
  scene_program.json v1 + Mundo geometry export, MJCF compiler, mask-IoU GeometricRefiner), sim
  (MuJoCo World with mocap diff-drive robot, occupancy + A*, action timeline, camera paths, rollout
  recorder), render (exact CPU EWA splatter + gsplat backend, mesh→Gaussians, one-call compositor →
  rgb/depth/proxy/seg), jepa (HF V-JEPA 2 wrapper + TinyEncoder, latent windows, block-causal
  action-conditioned predictor, CEM planner, energy critic), eval (3D box IoU matching, sim sanity,
  horizon curves, critic AUROC, closed-loop planning success, report), stages + typer CLI, Kaggle
  stage runner / artifacts / bootstrap / smoke probe / data fetcher / refiner probe / push CLI and
  43 generated kernels. 36 CPU tests; ruff + mypy clean; `make e2e-cpu` runs the whole pipeline on
  SimRoom in ~3 min (recon PSNR 44.5 from GT init, 7 objects found with 4/8 at IoU ≥ 0.5, 4 rollouts,
  tiny predictor + planner + critic exercised end to end).
- **Decisions:** ADR-001..007 (explicit state + MuJoCo; splat compositor renderer, refiner gated;
  JEPA predictor on self-generated rollouts; CPU-testable backend protocols; Kaggle stage kernels
  with a source dataset; COLMAP first; Mundo-compatible proxy schema + quantitative refinement).
- **Next:**
  1. User: Kaggle token as environment secret (`KAGGLE_API_TOKEN` or `KAGGLE_USERNAME`+`KAGGLE_KEY`),
     allow `www.kaggle.com` in the dev network policy, confirm `user:` in `configs/kaggle/kaggle.yaml`.
  2. `make kaggle-src && make kaggle-smoke` → fix whatever the smoke report flags (gsplat/torch
     combo, SAM2 id, V-JEPA token shapes, pycolmap options, MuJoCo EGL) → promote wheels/models.
  3. `fetch_data` for `mipnerf360_room`/`garden` → capture → recon → proxy → rollouts → jepa_* → eval.
  4. Refiner probe only after M1–M4 pass their gates.
- **Open threads:** every GPU path is written against documented APIs but unexecuted `[verify]`
  (gsplat MCMC strategy call signature, `facebook/sam2.1-hiera-small` id, V-JEPA 2 HF feature
  layout, pycolmap 4.x `FeatureExtractionOptions`, menagerie `Robot.path()`/MjSpec attach, Kaggle
  `machine_shape` field, Mip-NeRF 360 mirror URL). Proxy recall on small objects at coarse spacing
  is low (bin/box missed in SimRoom at 0.2 m); real scenes use ~0.03 m spacing. Planning success on
  the tiny CPU run is 0 (150 training steps) — only the GPU run is meaningful. CI on GitHub not yet
  observed. The `fetch_data` stage needs ~13 GB scratch for the Mip-NeRF 360 archive `[verify
  /kaggle/tmp]`.

## 2026-11-02 (later) — Kaggle username set to shengruan
- **Done:** `configs/kaggle/kaggle.yaml` now says `user: shengruan`; all 43 kernels re-rendered so
  kernel ids, `kernel_sources` and `dataset_sources` use `shengruan/...` (the GitHub owner stays
  `shengvic`). CI run 4 was green on 3.11 and 3.13.
- **Next:** user adds the Kaggle token as an environment secret and allows `www.kaggle.com` (+
  `storage.googleapis.com`); then `make kaggle-src && make kaggle-smoke`.
- **Open threads:** unchanged (GPU paths `[verify]`).
