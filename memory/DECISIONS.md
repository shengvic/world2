# Architecture Decision Records — world2

Append-only. Supersede with a new ADR instead of editing an old one.

## ADR-001 — Explicit world state + simulator as rule engine (accepted, 2026-11-02)
**Context.** Mundo and Code World Model show that a world model whose state lives in explicit,
executable form (3D proxy + scene program + physics engine) is persistent, editable and
rule-consistent, while pure video world models drift and hallucinate.
**Decision.** world2's state is a Gaussian splat (appearance) plus a `scene_program.json` (objects,
poses, sizes, mass, friction, mobility, rules) compiled to MuJoCo MJCF. All dynamics come from the
simulator; learned components never own the state.
**Consequences.** Editing is a JSON/DSL change; determinism is testable; physics realism is bounded
by the proxy's fidelity (boxes first, meshes later).

## ADR-002 — The splat is the renderer; diffusion is an optional, gated refiner (accepted, 2026-11-02)
**Context.** Mundo renders flat-colour proxy videos with a video diffusion model trained on
(video, proxy video) pairs. On a 16 GB T4 without bf16 that model is slow to train and hallucinates
around small interactions; it also cannot run in real time.
**Decision.** Photoreal frames come from one `gsplat` rasterization per frame of background
Gaussians + rigidly transformed object Gaussians + robot-link Gaussians (meshes sampled to splats).
RGB, depth, flat proxy colours and semantic ids come from the same call and camera path. A
proxy-conditioned video LoRA (Wan2.1-1.3B class) is only pursued after a T4 feasibility probe passes
(memory < 14 GB, step < 8 s at 16×256×256).
**Consequences.** Real-time, exact camera control, no hallucination; unobserved regions stay
unobserved (holes) until the refiner exists.

## ADR-003 — JEPA latent predictor trained on self-generated rollouts (accepted, 2026-11-02)
**Context.** The reconstructed world yields unlimited labelled rollouts (actions, cameras, physics).
JEPA predicts in representation space instead of pixels and supports planning by energy minimisation.
**Decision.** A frozen V-JEPA 2 ViT-L encoder (HF `facebook/vjepa2-vitl-fpc64-256`, fp16 autocast)
produces latents; a small block-causal, action-conditioned transformer predicts future latents;
planning is CEM over action sequences towards a goal latent; the prediction energy doubles as a
plausibility critic for any rendered video (including refiner output). A `TinyEncoder` stand-in keeps
the whole path CPU-testable.
**Consequences.** Planning cost is independent of rendering; the critic gives a number where Mundo
has only visual inspection.

## ADR-004 — Backend protocols with CPU stand-ins; GPU validated only on Kaggle (accepted, 2026-11-02)
**Context.** The development environment has no GPU and cannot reach model hosts; Kaggle is the only
GPU and runs Python 3.13.
**Decision.** `SplatRenderer`, `Segmenter`, `VideoEncoder` and `PoseSource` are protocols. Each has a
production backend (gsplat, SAM 2, V-JEPA 2, pycolmap) imported lazily and a synthetic/CPU backend
(naive torch splatting, colour-id masks, random tiny ViT, ground-truth cameras). `pytest` runs the full
pipeline on the synthetic SimRoom in minutes; a 10-minute smoke kernel validates every GPU dependency
before milestone work.
**Consequences.** CI is cheap and deterministic; GPU regressions surface only on Kaggle, so the smoke
kernel is mandatory after dependency changes.

## ADR-005 — Kaggle orchestration: stage kernels, source dataset, budgets, resume (accepted, 2026-11-02)
**Context.** ~30 T4-hours/week, sessions ≤ 12 h, ~20 GB output, no secrets in code, private repo.
**Decision.** One script kernel per stage generated from a template (`machine_shape NvidiaTeslaT4`,
internet on). Code arrives as the private `world2-src` dataset (git archive at a SHA); wheels, models
and data are cached in `world2-wheels`, `world2-models`, `world2-data` datasets. Stages read inputs
via `find_input` over `/kaggle/input/*`, run under a `TimeBudget`, checkpoint atomically and exit 0
with `status: partial`; resume uses ping-pong kernel ids or promoted artifact datasets.
**Consequences.** Every run is reproducible from a commit + config; quota is spent only on work.

## ADR-006 — COLMAP first, feed-forward reconstruction as fallback; first scenes (accepted, 2026-11-02)
**Context.** COLMAP remains the quality reference for dense captures; feed-forward models (VGGT/DA3)
win only on sparse views and are unverified on a T4.
**Decision.** `pycolmap` (CPU SIFT) is the primary pose source; a `vggt` fallback is an interface
stub. First real scenes: Mip-NeRF 360 `room` and `garden` (COLMAP sparse shipped), Deep Blending
`playroom` as backup, the user's phone capture later; `SimRoom` (synthetic) for tests and gates.
**Consequences.** Sparse-view captures are out of scope for v1.

## ADR-007 — Mundo-compatible proxy schema and quantitative analysis-by-synthesis (accepted, 2026-11-02)
**Context.** Mundo's proxy is axis-aligned boxes per object with layers (objects/floor/wall/ceiling),
a category palette, and OpenCV cameras; its refinement loop is a VLM judging renders.
**Decision.** `scene_program.json` v1 keeps box proxies (yaw allowed), layers and palette, and exports
Mundo's `geometry.json` format for side-by-side comparison when their code lands. Refinement optimises
box pose/size against per-view 2D masks (IoU), with a `VlmRefiner` hook left as an interface.
**Consequences.** Refinement is measurable and cheap; semantic errors (wrong class, missing object)
need the optional VLM hook or manual edits.
