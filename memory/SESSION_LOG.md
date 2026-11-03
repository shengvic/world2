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

## 2026-11-02 (later still) — first Kaggle round trip: src dataset up, smoke kernel pushed
- **Done:** `uv sync --extra kaggle` in the dev environment (torch 2.15 + CUDA 13 runtime wheels,
  kaggle CLI 2.2.5; ~5 GB cache). `uv run kaggle kernels list --mine` works with the
  `KAGGLE_API_TOKEN` secret, so `www.kaggle.com` is now reachable. `make kaggle-src` created the
  private dataset `shengruan/world2-src` (336 KB tgz of commit 47efe37 + `COMMIT`; status `ready`).
  `make kaggle-smoke` pushed `shengruan/world2-smoke-simroom` version 1 (T4, internet on); it was
  `QUEUED` at 15:59 UTC. The regenerated `kaggle/kernels/world2-smoke-simroom/run.py` now embeds
  commit 47efe37 and `TIMEOUT_S = 7200`: `make kaggle-smoke` passes the Makefile's `TIMEOUT`
  default (7200 s), which overrides `configs/kaggle/smoke.yaml` (`timeout_s: 1800`).
- **Next:** `make kaggle-status STAGE=smoke SCENE=simroom`, then
  `make kaggle-output STAGE=smoke SCENE=simroom` and read `out/kaggle/smoke/simroom/smoke_report.json`;
  fix any red check (gsplat/torch combo, SAM 2 id, V-JEPA 2 shapes, pycolmap options, MuJoCo EGL),
  then `make kaggle-promote-wheels`, `fetch_models`, `fetch_data`.
- **Open threads:** unchanged (GPU paths `[verify]` until the smoke report is in).

## 2026-11-02 (evening) — smoke kernel green on Kaggle (v5)
- **Done:** five versions of `shengruan/world2-smoke-simroom`, each fixing what the previous log
  showed: v1 the source lookup (Kaggle mounts inputs at `/kaggle/input/datasets/<owner>/<slug>`, not
  `/kaggle/input/<slug>`; inputs are now resolved by slug under either layout —
  `world2.common.paths.kaggle_input_roots()`, the same inline in `run.py`, which also logs the mount
  roots); v2 `install_gpu_stack` getting a `str` path; v3/v4 gsplat 1.5.3 rejecting `backgrounds` in
  packed mode (`GsplatRenderer` composites the background itself, like the CPU renderer; test with a
  fake gsplat module); v5 **all six probes ok** (torch 2.11.0+cu128, Python 3.13.15, gsplat 1.5.3,
  pycolmap 4.2.1 20/20 views registered, SAM 2.1 small, V-JEPA 2 ViT-L `[1, 8, 16, 1024]`, MuJoCo
  EGL, mp4; results in `docs/03` §4.1). The smoke stage now prints each failure's traceback and the
  whole report into the kernel log, because output files are served from
  `www.kaggleusercontent.com`, which the dev network policy blocks (log-only download:
  `kaggle kernels output … --file-pattern '^$'`). Runbook and docs/02 updated accordingly.
- **Next:**
  1. User: allow `www.kaggleusercontent.com` → `make kaggle-output STAGE=smoke SCENE=simroom` and
     `make kaggle-promote-wheels` (the v5 output holds the gsplat/sam2 wheels).
  2. `make kaggle-push STAGE=fetch_models SCENE=simroom TIMEOUT=7200` → `make kaggle-promote-models`;
     `fetch_data` for `mipnerf360_room`; then recon → proxy → rollouts → jepa_* → eval per the runbook.
  3. Re-run smoke once to get a real gsplat forward timing (v5's included the JIT build).
- **Open threads:** every GPU run pays ~3.5 min SAM 2 source install + ~5 min gsplat CUDA JIT build
  until wheels are promoted; caching `~/.cache/torch_extensions` next to the wheels would remove the
  JIT build too. `make kaggle-smoke` passes the Makefile `TIMEOUT` (7200 s) over `smoke.yaml`'s
  1800 s. The 43 tracked kernels embed the HEAD commit, so `kaggle push` leaves a one-line diff after
  every commit. Stages still read `world2-models` / `world2-data` as datasets; mounting the
  `fetch_*` kernel outputs via `kernel_sources` instead would avoid the download/promote round trip.

## 2026-11-03 — kernel outputs reachable; wheels promoted; JIT cache wired
- **Done:** with `www.kaggleusercontent.com` allowed, `make kaggle-output STAGE=smoke SCENE=simroom`
  pulled v5's `smoke_report.json`, `probe.mp4` and four wheels; `make kaggle-promote-wheels` created
  `shengruan/world2-wheels` v1 (gsplat 1.5.3, sam_2 1.0, lpips, einops — all `py3-none-any`, so the
  gsplat CUDA ops are still JIT-built on first use). `install_gpu_stack` now pins the cached wheels
  by filename with dependencies from PyPI (the old `--no-index` install would fail on any missing
  dependency and fall back to building SAM 2 from git), directs gsplat's JIT build into
  `wheels/torch_extensions/` with a `manifest.json {torch, cuda, python}` in the smoke kernel, and
  restores that cache to `/kaggle/tmp/torch_extensions` in later kernels only when the manifest
  matches (`jit_cache: ok|stale|absent` in the `[run] gpu stack:` log line). Kernels extract the
  source to `/kaggle/tmp/src` so it is no longer part of every kernel output. 40 CPU tests.
- **Next:** (1) optional but worth it: `make kaggle-smoke && make kaggle-promote-wheels` once more
  so `world2-wheels` v2 carries the JIT cache (and the real gsplat forward timing lands in docs/03);
  (2) `make kaggle-push STAGE=fetch_models SCENE=simroom TIMEOUT=7200 && make kaggle-promote-models`;
  (3) `make kaggle-push STAGE=fetch_data SCENE=mipnerf360_room TIMEOUT=10800 && make kaggle-promote-data SCENE=mipnerf360_room`;
  (4) recon on `mipnerf360_room`, then proxy → rollouts → jepa_* → eval per the runbook.
- **Open threads:** the wheel-cache and JIT-cache paths are written but unexecuted `[verify]`
  (first real GPU stage kernel exercises them; `--dir-mode zip` must leave `torch_extensions/`
  extracted on Kaggle). `/kaggle/tmp` writability is assumed (`data.py` already relies on it).

## 2026-11-03 (later) — smoke v6, wheels v2 with the JIT cache, fetch_models promoted
- **Done:** `make kaggle-smoke` v6 green again (gsplat fwd **7.5 ms** per 640×480 render of 91.6k
  Gaussians after the warm-up; docs/03 §4.1). `make kaggle-promote-wheels` → `world2-wheels` v2:
  wheels + `manifest.json` + `torch_extensions/gsplat_cuda/` (33 outputs, 48 MB; Kaggle extracted
  the zipped folder). Because torch's loader always runs ninja, `restore_jit_cache` now runs after
  the pip installs, gives each output the mtime recorded in `.ninja_log` (ninja v7, ns) and
  back-dates gsplat's installed sources to 2000-01-01, so ninja sees nothing to rebuild
  (`jit_cache: ok(33 outputs)` expected in the next GPU kernel's `[run] gpu stack:` line).
  `make kaggle-push STAGE=fetch_models SCENE=simroom` (CPU, 71 s; V-JEPA 2 ViT-L + SAM 2.1 small
  HF snapshots + menagerie `unitree_go2`, 6.4 GB) and `make kaggle-promote-models` uploaded
  `hf.zip` (6 GB) + `menagerie.zip`; Kaggle took ~8 min to process it (`datasets status` answers
  403 and the dataset is not listed until then) — `world2-models` v1 ready at 00:41 UTC, 73 files,
  6.8 GB, `hf/hub/models--facebook--{vjepa2-vitl-fpc64-256,sam2.1-hiera-small}` extracted. The dev
  environment's disk is 24 GB: the promote holds the download, a copy and the zip at once, so the
  download copy was deleted mid-upload; `fetch_models` is in `render-all` now (44 kernels).
- **Next:** confirm `shengruan/world2-models` is `ready` and its `hf/` tree is extracted; then
  `make kaggle-push STAGE=fetch_data SCENE=mipnerf360_room TIMEOUT=10800 && make kaggle-promote-data SCENE=mipnerf360_room`
  (≈ 5 GB output: free disk before promoting, or promote from a fresh session); then recon.
- **Open threads:** the JIT-cache realignment is `[verify]` until a GPU stage kernel logs it;
  `promote()` copies the whole output before zipping (3× disk) — stream or move instead; the HF
  snapshot is 6.4 GB for two models (check for duplicate weight formats in `snapshot_models`).
