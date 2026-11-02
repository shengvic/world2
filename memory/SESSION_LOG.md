# Session log — world2

Newest first. Each entry: date, what changed, what's next, open threads.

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
