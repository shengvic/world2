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
Phase M0–M4 code with CPU tests; Kaggle T4 kernels generated and awaiting the first GPU runs.
See `memory/SESSION_LOG.md` for the latest state and `docs/04-roadmap-and-risks.md` for what is next.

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

## Layout
```
src/world2/{common,capture,recon,proxy,sim,render,jepa,eval,kaggle}   configs/   kaggle/{templates,kernels}
docs/   memory/{DECISIONS,SESSION_LOG,GLOSSARY}.md   tests/
```
