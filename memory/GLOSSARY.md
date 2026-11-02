# Glossary

- **Status:** living document
- **Last updated:** 2026-11-02
- **Related:** `docs/00-mundo-analysis.md`, `docs/01-architecture.md`

| Term | Meaning in this repo |
|---|---|
| **World model** | A system that keeps a state of an environment and predicts how it changes under actions; here: explicit state (splat + scene program), a simulator, a learned latent predictor, and renderers. |
| **Customized world model** | Mundo's term: a world model built for one specific place from its photos, rather than a general generative model. |
| **Proxy world** | The coarse explicit 3D state: per-object boxes (or meshes) with categories, plus floor/wall/ceiling surfaces; what the simulator moves and what proxy frames show. |
| **Scene program** | The JSON (Mundo: code) that lists objects, poses, sizes, physical properties, mobility and robots; compiled to MJCF for MuJoCo. Schema v1 in `docs/01-architecture.md`. |
| **Analysis-by-synthesis** | Refining the proxy by rendering it and comparing with the photos; Mundo uses a VLM judge, world2 maximises mask IoU numerically. |
| **Gaussian splat / 3DGS / gsplat** | A scene represented by millions of anisotropic 3D Gaussians with opacity and spherical-harmonic colour, rasterized differentiably; `gsplat` is the library we use. |
| **MCMC densification** | gsplat's strategy that treats Gaussian positions as MCMC samples with a hard cap on their count (`cap_max`), replacing the classic split/clone heuristics. |
| **COLMAP / SfM** | Structure-from-Motion: feature matching + incremental mapping that yields camera poses, intrinsics and a sparse point cloud; we call it through `pycolmap`. |
| **SAM 2** | Segment Anything Model 2 (Meta); its automatic mask generator gives per-view object masks that we lift onto the Gaussians. |
| **OBB** | Oriented bounding box; in v1 yaw-only boxes around each object's Gaussians. |
| **MJCF** | MuJoCo's XML model format; `sim/scene.xml` is compiled from the scene program. |
| **Rollout** | One simulated episode: per-frame object and robot poses, actions, camera trajectory; stored as `rollout.npz` with rendered videos. |
| **JEPA / V-JEPA 2** | Joint-Embedding Predictive Architecture: predict in representation space, not pixels. V-JEPA 2 is Meta's self-supervised video encoder (ViT-L/16 used here, frozen). |
| **Latent predictor** | Our small action-conditioned transformer that predicts future V-JEPA latents of this world from past latents and actions. |
| **CEM** | Cross-Entropy Method: sampling-based optimisation over action sequences; our planner minimises the distance between predicted and goal latents. |
| **Prediction energy / critic** | The predictor's error on a clip; low energy = physically plausible for this world. Used to rank renders and flag hallucinations. |
| **Refiner** | The optional video diffusion model (LoRA on a small open model) that repaints proxy video into photoreal video; only trained if the T4 probe passes. |
| **Stage kernel** | One Kaggle script kernel per (stage, scene), generated from `kaggle/templates/run.py.j2`. |
| **Manifest** | `manifest.json` written by every stage: stage, scene, commit, config hash, inputs, status, metrics. |
| **TimeBudget** | Helper that stops a stage before the Kaggle session limit so it can checkpoint and resume. |
| **Ping-pong kernels** | Two alternating kernel ids (`-a`, `-b`) so a resumed stage can mount its own previous output. |
| **SimRoom** | Our synthetic box room with ground-truth cameras, boxes and poses; the CPU test fixture and the hard-gate scene. |
| **Tier A / Tier B rendering** | Tier A = Gaussian-splat compositor (always); Tier B = diffusion refiner (gated). |
| **`[verify]` / `[estimate]`** | Tags for unconfirmed facts and first-guess numbers; both must be resolved before they are quoted externally. |
