# CLAUDE.md — world2 project memory (read this first)

**world2** is a *customized world model*: from photos/video of one real place it builds an explicit,
persistent, editable 3D world (Gaussian splat + scene program), simulates it with MuJoCo, renders
photoreal video from the splat itself, and learns a JEPA latent predictor on the world's own rollouts
for planning and plausibility scoring. It is our open-source answer to **Mundo** (NTU MMLab + ACE
Robotics, Oct 2026): same split (proxy world · scene program · simulator · renderer), but the
renderer is the splat (diffusion is an optional, gated refiner), the analysis-by-synthesis loop is
quantitative (mask IoU), and a JEPA layer gives fast latent planning. Compute target: Kaggle T4.

## Current phase
- **M0–M4 code written with CPU tests** (synthetic SimRoom); Kaggle kernels generated, not yet run.
- **Next:** user provides the Kaggle API token (+ allows `www.kaggle.com` in the dev network policy)
  → `make kaggle-src && make kaggle-smoke` → M1 recon on Mip-NeRF 360 `room`/`garden` → proxy →
  rollouts → jepa. Refiner (M5) only after a passing T4 probe.
- Before starting work, read `memory/SESSION_LOG.md` (latest entry) and `memory/DECISIONS.md`.

## Doc map
| Doc | What it decides |
|---|---|
| `docs/00-mundo-analysis.md` | What Mundo is, relatives, critique, what we borrow and change |
| `docs/01-architecture.md` | Components, backend protocols, data contracts between stages |
| `docs/02-kaggle-orchestration.md` | Stage kernels, datasets, chaining, resume, budgets |
| `docs/03-eval-plan.md` | Metrics, gates per milestone, results tables |
| `docs/04-roadmap-and-risks.md` | Milestones M0–M6, cut order, risks |
| `docs/runbooks/kaggle-run.md` | Step-by-step: token, smoke, stages, pulling outputs |

## Conventions
- Specs are the source of truth; when code diverges, update the doc in the same commit.
- Every doc starts with a header block: Status / Last updated / Related.
- Decisions go in `memory/DECISIONS.md` as ADRs (append-only; supersede, don't edit).
- End each session by appending to `memory/SESSION_LOG.md` (date, what changed, next, open threads).
- Vocabulary: `memory/GLOSSARY.md`. Unverified claims are marked `[verify]`; estimates `[estimate]`.
- Real data (photos, splats, rollouts, weights) never goes in git (`data/`, `artifacts/`, `out/`).

## Repo layout
```
src/world2/common    paths, config, camera (OpenCV conventions), se3 (wxyz quats), io, TimeBudget, log
src/world2/capture   ingest (video/photos → frames), colmap (pycolmap), sparse_model, synthetic SimRoom
src/world2/recon     GaussianSet (.pt/.ply), dataset, init, losses, gsplat trainer (resumable), NVS eval
src/world2/proxy     segment (SAM2/synthetic), lift (masks → Gaussian ids), planes, objects (OBB), priors,
                     program (scene_program.json v1 + Mundo geometry export), compile_mjcf, refine
src/world2/sim       World (MuJoCo), robots (menagerie / builtin diff-drive), occupancy + A*, actions DSL,
                     camera paths, rollout recorder
src/world2/render    SplatRenderer protocol (gsplat GPU / CPU torch), mesh2splat, palette, compositor
src/world2/jepa      encoder (V-JEPA 2 HF / TinyEncoder), features, data, predictor, train, CEM planner, critic
src/world2/eval      recon/proxy/sim/jepa/planning/video metrics + report
src/world2/kaggle    stage runner (budget, resume, manifests), artifacts, bootstrap, push CLI
configs/             scene/*.yaml recon/ proxy/ sim/ render/ jepa/ refiner/ kaggle/<stage>.yaml
kaggle/              templates/run.py.j2, kernels/<stage>/ (generated kernel-metadata.json + run.py)
tests/               CPU-only; SimRoom fixture; tests/gpu/ marked `gpu` run only inside Kaggle
```

## Dev commands
```
make install      # uv sync
make check        # ruff + mypy + pytest (CPU, synthetic scenes, < 2 min)
make synth        # out/simroom
make e2e-cpu      # out/e2e full pipeline with CPU stand-ins
make kaggle-src kaggle-smoke kaggle-push STAGE=… SCENE=… kaggle-status kaggle-output kaggle-promote
```

## Invariants the code relies on
- `cameras.json` (`R` world→cam, `t`, `fx fy cx cy`, `w h`; OpenCV axes) is the only pose format
  downstream code reads. Quaternions are `wxyz` everywhere. World frame is z-up with the floor at z=0.
- Every stage writes `artifacts/<stage>/<scene>/manifest.json` and only reads upstream artifacts
  through `world2.kaggle.artifacts.find_input`; stages checkpoint atomically and resume.
- `scene_program.json` v1 is the contract between proxy, sim, render and eval; change the schema and
  its tests and docs together. Object ids are stable integers; `-1` is background.
- GPU stacks (gsplat, SAM 2, V-JEPA 2, diffusers) are imported lazily behind backend protocols; every
  module has a CPU stand-in so `pytest` needs no GPU and no downloads.
- Kaggle kernels never contain secrets; code arrives via the private `world2-src` dataset.
- Rollouts are deterministic for a given seed and program hash; eval relies on it.
