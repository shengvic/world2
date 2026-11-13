# Architecture Decision Records — world2

Append-only. Supersede with a new ADR instead of editing an old one.

Numbering note (2026-11-09): ADR-012 (refiner kept as an optional post-process) and ADR-013 (blocked-step supervision)
were assigned on the same day by two sessions working in parallel; the numbers follow the order the sessions appended,
not the order the work ran (the ADR-013 chain was pushed before the ADR-012 eval finished). Both numbers are kept as
they are referenced from docs and the session log. The `-v9-reloc` outcome paragraph of the ADR-014 amendment had been
appended under ADR-015 by the same parallel editing and sits under ADR-014 since 2026-11-09 (text unchanged).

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

## ADR-008 — The predictor carries a metric pose head; planning minimises latent + metric goal cost (accepted, 2026-11-06)
**Context.** On mipnerf360_room the JEPA predictor (−46 % vs copy-last at h = 4) and critic (AUROC 0.87)
pass their M4 gates but closed-loop CEM planning reached 1/20 goals (2/20 tuned; gate ≥ 10/20). The
diagnosis: pooled V-JEPA latents encode position weakly (normalised token MSE 1.1 at the same pose, 1.6
after 1 rad of heading or 1.2 m of travel), so latent distance cannot separate "1 m short" from "at the
goal, slightly turned" and the planner circles 0.7–2 m away.
**Decision.** `ActionConditionedPredictor` gains an auxiliary pose head on the step embedding (mean over
the step's tokens → MLP → `(dx, dy, sin Δyaw, cos Δyaw)` of step s+1 relative to the sequence's first
step, in that step's robot frame). Labels come free from `rollout.npz` (`robot_base`): `jepa_features`
stores a `pose` array (x, y, yaw at the first frame of each tubelet) next to the latents, and
`LatentWindowDataset` derives it from the rollouts mounted alongside when a features artifact predates it
(so features v5 is reused). Training adds `pose_weight ×` (teacher-forced + rollout-mode L1) to the
latent losses; the checkpoint records `pose_trained`, and `load_predictor` builds older checkpoints
without a head. The CEM cost becomes `latent_weight · latent distance + pose_weight · metres between the
head's pose at the horizon and the goal pose (+ ¼ of the mean distance along the path) + heading_weight ·
(1 − cos Δyaw)`; the goal pose is known from the goal view's camera pose and is expressed relative to the
first context step, whose pose the eval tracks. `jepa_plan_eval` reports the head's held-out error
(metres / degrees at the horizon, rollout mode) before planning and gates on `pose_gate_m` (0.3 m), logging
a failure but still running planning so a number exists. The pose head is part of the predictor contract
(`PredictorConfig.pose_head`, default on); the planner's metric terms are optional (weights 0 → the
previous objective).
**Consequences.** The planner has a metric objective at the cost of a head trained on the simulator's
own ground truth (robot pose), which only exists for self-generated rollouts; the head's accuracy is a
measurable prerequisite that the eval prints before the planning number. Planning context and goal
remain latent, so the objective still carries the visual match; the metric term is what the latent one
lacked.

## ADR-009 — Open-ground layout for outdoor scenes (accepted, 2026-11-07)
**Context.** The proxy stage always fitted a Mundo-style room: `planes.estimate_room_layout` →
`Room.rectangle` with four walls pushed to the strongest vertical planes and a ceiling, the
architecture mask dropped near-wall and above-ceiling Gaussians, `compile_mjcf` wrote wall boxes and
the Mundo export wrote wall surfaces. On Mip-NeRF 360 `garden` (lawn, table, trees, no walls) that
produces a huge "room" bounded by trees, walls where there are none and a ceiling over the sky.
**Decision.** A scene setting `proxy.layout: room | open` (default `room`; `open` in
`configs/scene/mipnerf360_garden.yaml`). In `open` mode `fit_floor` still picks the lowest
well-supported plane with every camera above it (the lawn, not the table top), and
`planes.estimate_open_layout` outlines the **dense floor cells** — the largest connected patch of
cells holding a fair share of the typical floor cell, the same density-relative rule the room layout
uses (sparse floor Gaussians far away and under the trees do not count) — as a convex hull (or a
minimum-area rectangle, `floor_outline: rect`); `walls = []`, `ceiling_height = None`,
`Room.layout = "open"`. The schema stays **v1**: `ceiling_height` was already optional and every
consumer already treats an empty wall list and a missing ceiling as "nothing there" — the
architecture mask excludes only the floor band, `compile_mjcf` writes the floor plane only, the Mundo
export writes the floor surface only, the occupancy grid is the floor polygon ∩ the coverage mask
(uncovered cells stay blocked) inflated by the robot radius, and `Room.bounds()`, the free-floor
centroid for cameras and the planning eval's goal sampler work unchanged. The dense-cell rasteriser
grows its cell for clouds sparser than the cell and relaxes the absolute per-cell minimum when the
typical cell cannot meet it, so synthetic SimRoom clouds at 0.25 m spacing outline correctly too.
**Consequences.** Outdoor scenes get a floor-only world whose free space is exactly the captured
ground; objects outside the lawn's bounding box are pruned as before ("outside"), so trees beyond it
stay background. The "≥ 6 named objects" M2 gate is a room gate and is reported, not enforced, on
open scenes. Non-convex ground (an L-shaped yard) is approximated by its hull in v1.

## ADR-010 — Obstacle-aware metric planning over the explicit world; dead-reckoned localisation (accepted, 2026-11-07)
**Context.** With the pose head and the metric goal term (ADR-008) closed-loop planning reaches
15/20 goals on mipnerf360_room and 16/20 on garden. Every miss has the same shape: the metric term
pulls straight at the goal, the robot presses into the inflated obstacle band (50–73 of 80 moves
blocked) and the pose head — trained on rollouts whose blocked steps were pre-simulated away — keeps
predicting progress, so the planner never looks for a way around. The scene program already carries
the geometry; the planner just was not asking it. The eval also handed the planner the simulator's
pose for the goal-pose frame, which a real deployment does not have.
**Decision.** (1) *Waypoints from the proxy.* At every planning step the eval runs A* on the robot's
inflated occupancy grid (`occupancy_from_program` — the grid is the scene program) from the robot's
estimated pose to the goal and aims the metric + heading terms at the point `lookahead_m` (0.9 m)
ahead along that path (`carrot`); the latent goal stays the final goal view; the path is re-planned
after a blocked move or when the estimate has left it; within the lookahead the final goal pose
takes over. (2) *Collision penalty in CEM.* `cem_plan` takes a `collision` callable; the cost adds
`collision_weight ×` the fraction of a sample's predicted poses (the pose head's, already computed
per horizon step) that fall into occupied cells (`grid_collision`). (3) *Localisation is part of the
protocol.* `localization: deadreckon` is the headline: the planner's pose is the known start pose
integrated with the pose head's one-step prediction of each executed step (`compose_pose`); the
planner never reads the simulator's pose during the episode; success is still scored on the true
pose and the eval reports the drift. `localization: gt` (the simulator's pose) runs as the ablation
(`localization_ablations`, reported as `planning_gt`) so the localisation error is a separate
column. (4) *Poses anchored at the current step.* The head's poses are native to the first context step, up to four steps back; after blocked steps it imagines context motion that never happened, so with that frame every predicted horizon pose lay past the obstacle and the collision term stayed 0 while the robot was blocked (room v7 kernel v1: 13/20 dead-reckoned, 15/20 gt). `pose_anchor: current` rebases the horizon poses by the head's own estimate of the last context step (`context_pose`, `rebase_pose`) so the goal pose, the collision term and the dead-reckoning step start from the planner's current pose; the collision grid carries an extra `collision_margin_m` (0.1 m) beyond the executor's 5 cm. No retrain: the predictor and its pose head are unchanged (v6 upstream).
**Consequences.** The planner is a hybrid — latent + metric CEM over the learned predictor for the
next 0.5 s, A* over the explicit world for the route — which is the point of a customized world
model (Mundo plans over its program too). The waypoint planner depends on the proxy's correctness
(an unmodelled obstacle still blocks the robot; a phantom box makes it detour), so proxy IoU now
bears on planning. Dead reckoning accumulates the pose head's error (≈ 0.02 m per step held-out),
which the drift column measures; a re-localisation against the splat is future work. The eval's
one-step pose error now compares the head's prediction with the pose at the *first* frame of the
executed step (the frame it predicts), not the step's last frame as the v6 eval did (one frame late,
≈ 0.07 m at full speed) — v6 and v7 `pose_err_1step_m` are therefore not directly comparable.

## ADR-011 — Refiner probe recipe: fixed prompt embedding, channel-concat conditioning, LoRA with fp32 masters (accepted, 2026-11-07)
**Context.** ADR-002 gates the optional diffusion refiner on a T4 probe (< 14 GB, < 8 s/step at
16×256×256 fp16). The probe must measure what a real LoRA fine-tune of Wan2.1-T2V-1.3B on
(proxy video, context view) → photoreal video pairs costs, without the pieces a T4 cannot hold
(the ≈ 11 GB umT5-XXL text encoder, bf16, flash attention) and without a ControlNet copy of the DiT.
**Decision.** (1) *Fixed prompt, encoded once.* The refiner is proxy-conditioned, so the text prompt is
a constant. The CPU `fetch_models` kernel downloads the umT5 encoder to scratch, encodes one generic
prompt (and the empty negative prompt) exactly as `WanPipeline._get_t5_prompt_embeds` does
(512 tokens, zero-padded), stores `prompt_embeds.pt` next to the snapshot in `world2-models`, and
deletes the encoder; GPU kernels load transformer + VAE only. The transformer is stored in fp16
(≈ 2.8 GB). (2) *Conditioning by channel concatenation.* The VAE-encoded proxy video (16 ch) and the
VAE latent of one real context view broadcast over the latent frames (16 ch) are concatenated to the
noisy latents; the DiT's `patch_embedding` Conv3d is widened from 16 to 48 input channels with the
pretrained weights on the first 16 and zeros on the rest, so step 0 is exactly the pretrained model and
the conditioning path (≈ 0.3 M parameters) is learned with the LoRA — the same mechanism Wan I2V uses
for its image latents, no ControlNet. (3) *LoRA on the attention projections* (`to_q/k/v/out`, self- and
cross-attention, rank 16) with fp32 master weights for every trainable tensor, fp16 autocast, GradScaler,
gradient checkpointing, the VAE moved off the GPU during training; a 30-line `LoRALinear` wrapper instead
of peft so the whole path runs in CPU tests on a tiny stand-in DiT (same math as peft's `LoraConfig`).
(4) *Rectified-flow objective* with the pipeline's shifted schedule (`σ' = sσ / (1 + (s − 1)σ)`, s = 3 for
480p), velocity target `ε − x₀`, Euler sampling without classifier-free guidance (one DiT pass per
step). (5) *Clip length 17.* The Wan VAE takes `4k + 1` frames; the gate's 16 frames are measured at 17
(5 latent frames, 5 120 tokens at 256×256), the valid length nearest and not easier than 16. The probe
runs on real pairs from the rollouts stage (proxy.mp4 → rgb.mp4, the context view a later rgb frame of
the same rollout), records ≥ 20 steps, one 20-step inference and a proxy | refined | target grid, and tries
ONE fallback configuration (9 frames) after an OOM.
**Outcome (probe kernel v3, 2026-11-07).** **Go** on the cost gate: peak 3.30 GB and 1.07 s per LoRA step at
17 × 256 × 256 on a T4 (batch 1, 8 real pairs, 40 steps; 20-step inference 6.2 s + 5.3 s decode). The
margin is large because Wan's 1 × 2 × 2 patching leaves 1 280 tokens at this size; batch 2–4, 33 frames or
384 px all fit. The loss fell 0.29 → 0.22 but 40 steps leave the conditioning path untrained — the refined
clip is an unconditioned Wan sample — so the quality gate (LPIPS) is open until a `refiner-train` run.
**Consequences.** No training-time dependence on the text encoder or on bf16; the prompt cannot vary per
scene (it never needed to). The widened patch embedding is a full new parameter block, saved with the
LoRA. Any refiner trainer inherits this recipe; if the gate fails, M5 is abandoned as ADR-002 provides.
**Outcome, recipe v2 (Part F, 2026-11-08; `refiner_train -v2` / `refiner_eval -v2`).** Four changes to the
trainer, none to the model: the context view is the clip's own first rgb frame (`context_view: first_frame`,
an image-to-video reading of the task; v1 used a frame outside the clip), the condition is dropped with
probability 0.1 so classifier-free guidance *over the conditioning* is defined (guidance over the fixed
prompt would be meaningless), cosine lr with warm-up, 30 of 300 rollouts held out by id with one clip per
train rollout, and a signed latent cache so a resume never mixes recipes; inference switched to the model
card's UniPC (diffusers, flow sigmas, shift 3) with CFG 3. Trained on the v6 rollouts (press segments,
11.5 % blocked frames) for 2 781 of 3 000 steps (budget, 1.84 GPU-h): held-out velocity loss 0.369 → 0.137.
**Go**: LPIPS 0.364 refined vs 0.792 proxy on all 30 held-out clips (30 / 30), PSNR 15.1 vs 7.8 dB, SSIM
0.42 vs 0.34, VAE round trip 0.044; 12.9 s per 17-frame clip on a T4 (9.1 s sampling with the two CFG
passes + 3.8 s decode). The no-CFG ablation on the same clips: 0.365 / 15.6 dB / 0.42 — guidance over the
conditioning buys nothing at this adapter and costs a second DiT pass, so the recommended inference is
UniPC without guidance (`cfg_scale: 1`); the dropout stays in training because it is free and keeps the
option open. The adapter format stays the own wrapper (documented in docs/01 §9 and `model.py`), not peft.
v1 (0.313 on 12 clips of the v4 rollouts) and v2 are not comparable: different rollouts, clip count and
context rule. Open: finish the 219 steps by ping-pong, mask-only or longer training, 384 px, a temporal
metric, garden.

## ADR-012 — The refiner is kept as an optional, per-scene post-process; the splat compositor stays the renderer (accepted, 2026-11-08)
**Context.** ADR-002 made the diffusion refiner conditional on two gates. Both passed on mipnerf360_room:
the probe (ADR-011: 3.30 GB, 1.07 s/step) and the quality gate — after 3 000 LoRA steps (batch 2, 1.7 GPU-h)
on 320 clips of the scene's own rollouts, LPIPS(refined, splat target) is 0.313 against 0.787 for the proxy
on 12 held-out clips (12 / 12), PSNR 17.1 vs 7.7 dB, with the VAE round trip at 0.038 as the ceiling. The
refined clips follow the proxy's layout and reproduce the room's appearance from memory, and they fill the
splat's floater streaks; small objects are approximated and fast first-person turns hallucinate.
**Decision.** (1) The refiner is an *optional post-process per scene*: a LoRA trained on that scene's rollouts
(the recipe of ADR-011, `refiner_train` / `refiner_eval`), applied to proxy videos when a photoreal rendering
of *edited or unobserved* content is wanted (a moved object, a hole in the splat). (2) The splat compositor
remains the renderer for everything the pipeline depends on — rollouts for JEPA training, planning
observations, the eval's targets — because it is exact, deterministic and 0.1 s per frame, while the refiner
is 9 s per 17-frame clip and a sample, not a measurement. (3) Refiner outputs are never used as training
targets or as ground truth; the critic (ADR-003) is the tool to score them. (4) M5 is marked met on room; a
second scene (garden) repeats train + eval before the recipe is called general.
**Consequences.** world2 now has the Mundo-style photoreal path (proxy → video) end to end on a T4 with
≈ 2 GPU-h per scene. The honest limits stand in the eval: PSNR 17 dB against the splat (the refiner
re-imagines, it does not reconstruct), no temporal metric yet, 12 clips. Open: the critic's AUROC on refined
clips, longer training / 384 px, a proxy-edit demo (move an object, refine, compare), and the garden scene.
**Outcome, garden (Part H, 2026-11-09; `refiner_train` / `refiner_eval` garden v1).** The recipe repeated on the
second scene without a change: 180 training clips of the garden's `rollouts` v1, the budget-fitted schedule
stopped at **1 294 of 3 000 LoRA steps** (3 900 s kernel, 0.89 GPU-h; held-out velocity loss 0.324 → 0.128,
where room's v2 reached 0.137 after 2 781 steps), eval on the **20 held-out rollouts**: **LPIPS 0.397 refined vs
0.818 proxy, 20 / 20 clips** (per clip 0.31–0.51 vs 0.76–0.92), PSNR 14.6 vs 9.2 dB, SSIM 0.264 vs 0.262, VAE
round trip 0.076 (0.044 indoors — foliage), 13.6 s per clip, 0.27 GPU-h. The refined clips paint lawn, hedges,
patio and the round table where the proxy's boxes stand; SSIM does not move because the texture is foliage.
So (4) of the decision is met — the recipe is **general across the two scenes** at ≈ 1.2–2.2 GPU-h per scene —
and the refiner stays what (1)–(3) say: optional, per scene, never a target or the renderer. The garden latent
cache is promoted (`world2-refiner-latents-mipnerf360-garden` v1), so a longer garden run skips the 23 min
encode. Still open: a temporal metric, the critic on refined clips, the proxy-edit demo.

## ADR-013 — Blocked-step supervision: rollouts with deliberate blocked segments and a blocked-step head on the predictor (accepted, 2026-11-08)
**Context.** With the true pose the obstacle-aware waypoint planner (ADR-010) reaches 20/20 goals on
mipnerf360_room; dead-reckoned from the pose head it stays at 13/20 (garden 17/20). Every dead-reckoned
miss starts with a blocked move: the pose head, trained on rollouts that contain **zero blocked steps**
(random walks are pre-simulated collision-free, A* follows free cells; `meta.json` has
`n_blocked_steps: 0` in every v5 rollout), predicts ≈ 0.07 m of progress per blocked frame, the estimate
runs ahead of the robot, the planner acts on a pose that is not the robot's, more moves are blocked, and
the estimate reaches the goal radius while the robot is 0.7–1.6 m short. The predictor has never seen
"forward action, no motion", so it cannot know it.
**Decision.** (1) *Rollouts with deliberate blocked segments.* `RolloutConfig.blocked_frac` (0.45 in
`configs/rollouts.yaml`) makes that share of the rollouts a **press** walk (`sample_timeline` →
`random_walk_timeline(press=True)`): `press_prob` (0.6) of its segments — at least one per rollout, forced by a quarter of the frames — turn
toward an obstacle (`obstacle_heading`: of eight ray-marched random headings that meet an occupied cell of
the robot's grid within the drive's reach, the one cheapest in frames of turning plus driving, at least
0.3 m away; else the nearest occupied cell), drive at it at 0.4–1.0 of full speed and keep
the forward command for `press_frames` (8–20) more frames once the grid refuses the move, sometimes while
turning slowly against it; a forced turn-away follows. The pre-simulation mirrors the grid-checked
`Executor` exactly (blocked = position kept, rotation applied, same quaternion round trip), so the replay
stays bit-exact and the expected count is known (`info.blocked_expected`). The other policies are
unchanged and `blocked_frac` 0 reproduces the v5 mix bit-exactly (one rng draw selects the policy). The
executor exposes `last_blocked`; `rollout.npz` gains a per-frame `blocked` flag next to `action`
(`Rollout.blocked`; zeros for rollouts before this date), `meta.json` keeps `n_blocked_steps`, and the
stage logs `blocked_frac` / `n_blocked_rollouts` in `actions`. The rendered frames of blocked steps show
the robot standing still under a forward command (the renderer reads `robot_base`), which is the visual
signal. Target: 10–20 % of all frames blocked (local re-simulation of the mipnerf360_room config: a press rollout is
≈ 26 % blocked, so 0.45 of the rollouts ≈ 12 % of the frames). The A* policy is fixed alongside: the robot
turns in place onto the path before following it, the executor re-plans a `FollowPath` whose step was blocked,
and A* shortcuts need half a cell of clearance (`planner.segment_free`) — in v5, 42 of the 94 A* rollouts
had drifted off the path while turning and stood blocked for 40–59 of 60 frames (1 603 blocked frames, 8.9 %
of the dataset, all degenerate: a static context, not the approach-then-block transition the planner meets),
which the v7 diagnosis had missed because the few pulled rollouts had none. (2) *Blocked-step head.* Next to the pose head the
predictor carries `blocked_head` (MLP on the step embedding → one logit per step: "the action of step s is
blocked"), trained with BCE (`blocked_weight` 1.0, teacher-forced and on the predictor's own rollout)
on the per-latent-step label = the share of the tubelet's frames the executor refused
(`blocked_from_frames`; `jepa_features` stores it as `blocked` next to `pose`, `LatentWindowDataset`
derives it from `rollout.npz` when a features artifact lacks it, `has_blocked`). The pose head's labels
carry zero translation on blocked steps once such steps exist, so it learns the same fact
implicitly. Train and eval report the head's held-out AUROC, precision and recall at 0.5 in rollout
mode (`blocked_curve`, `blocked_metrics`; gate AUROC ≥ 0.8, docs/03 M4, logged, planning runs anyway).
`forward_heads` / `rollout_heads` return (latents, pose, blocked logit); `forward_with_pose` /
`rollout_with_pose` stay as wrappers; `load_predictor` builds checkpoints without the head as before.
(3) *Planner.* `cem_plan` adds `cem.blocked_weight ×` the mean predicted blocked probability along a
sample to the cost (2.0; complements the grid collision term with what the predictor itself sees) and
returns the chosen sequence's probabilities (`Plan.blocked`). The dead-reckoning step integrates a step
as **rotation only** when the head's probability for the executed action exceeds
`cem.blocked_threshold` (0.5); `localization: gt` stays the ablation. Per goal the eval records the
head's probability and the executor's truth for every step (`blocked_pred_trace`, `blocked_true_trace`,
`n_est_blocked`, `blocked_head_acc`) and scores the head closed-loop (`blocked_head`).
**Outcome of the first chain (rollouts v6 / train v8 / plan eval v8, 2026-11-08).** The head is near-perfect on
held-out windows (AUROC 1.000, precision 0.91, recall 0.99) and useless in the closed loop: on the 111 executed
steps the grid refused, its probability is 0.011 on average (median 0.000, one above 0.5; closed-loop AUROC 0.50),
so the dead-reckoning gate fired twice in 20 episodes and planning stayed at **13/20 dead-reckoned, 20/20 with
the true pose** — the same as v7. The traces point elsewhere: the dead-reckoned *heading* is off by 38–98° at the
end of every miss against 1–19° on the hits, while the position drift per step is the same on free and blocked
steps (0.019 vs 0.013 m); the pose head already predicts little translation on blocked steps now. The heading
error is what sends the robot into the band; the blocked moves are its consequence, not its start.
**Amendment (same day).** The dead-reckoning protocol gains `yaw_source`: `head` (the pose head's heading, the
v7 / v8 protocol) or `command` — the heading integrates the *commanded* rotation of the executed frames
(ω · max_w · dt), which the executor applies in full whether or not a move is blocked and which a real robot's
odometry knows; the translation still comes from the head (zero when its blocked probability exceeds the
threshold). The one tuned plan-eval re-run of this session uses `yaw_source: command` (reported as the tuned row,
the `head` row stays the comparable headline).
**Consequences.** The training distribution now contains the situation the planner gets into, at the
price of ≈ 12 % of frames in which nothing moves (a predictor trained on them must learn that a forward
action sometimes changes nothing, which is the point). The blocked label is the simulator's, so it only
exists for self-generated rollouts — like the pose label (ADR-008). The head is a second, learned source
of obstacle awareness next to the explicit grid (ADR-010): the grid knows the modelled boxes, the head
knows what the view and the recent motion say, so an unmodelled obstacle can still be felt. Rollouts v5
and the v6/v7 predictors carry no blocked labels: a `jepa_train` on them leaves the head untrained
(`blocked_trained: false`) and the eval reports the head as unavailable.
**Verdict (Part H, 2026-11-09) — the head leaves the dead-reckoning rule and stays a reported diagnostic.**
Two cheap experiments, no retrain. (1) *Offline, CPU, the v8 predictor on the v6 latents*
(`eval.jepa_metrics.blocked_transition_metrics`): at the planner's first horizon step the head is perfect
whatever the context held — AUROC 1.000 on all 6 300 windows, **1.000 on the 5 532 windows whose context
held no blocked step** (126 blocked steps there, mean p 0.9999), 1.000 on the 768 with an already-blocked
context; on the 826 *first* blocked steps of a run (previous action free — the approach-then-block
transition the planner meets) p = 0.995 on average, 99.5 % above 0.5; free steps p = 0.011. So the
stop-segment / static-context hypothesis of the ADR-014 outcome is **refuted**: the head does not need to
see the robot standing still, it recognises the transition from the view and the action in the rollout
distribution. (2) *Closed loop* (the `-v9-reloc` traces): on the 24 executed steps the grid refused the
head's probability for the executed action is 0.0001 on average and **0.003 at most** (277 steps, AUROC
0.475), which leaves two readings — the CEM selects only actions the head calls free (and the grid then
refuses them anyway: head and grid disagree about where the band is), or the eval's observation / action
stream is outside the press-rollout distribution. The `-v10` plan-eval kernel separates them by logging the
head's highest probability over *all* CEM samples on every refused step (`blocked_max_trace`,
`blocked_head_diag`) with the head's cost term switched off (`cem.blocked_weight: 0`), so the executed
action's probability is an unbiased reading. Either way the head has never changed an outcome (0–2 steps
held in 20 episodes across v8 / v9 / v9-reloc), so the headline protocol no longer zeroes the translation on
its say-so (`blocked_head_rule: false`); the grid collision term (ADR-010) stays, the head's probability is
still traced and scored (closed-loop AUROC, `blocked_head_diag`) and its held-out AUROC remains an M4 row.
**Closed-loop reading (`jepa_plan_eval -v10`, the clean v10 predictor, head without a cost term).** Over the
723 executed steps of the 60 headline episodes the grid refused 34; **33 of them followed a frame the grid had
already refused** (the wedged state after the carrot pulls back into the band) and there the head's probability
for the executed action is **0.031** on average (median 0.000, 2 above 0.5); the **one approach-then-block
transition got 0.949**, exactly as offline. The CEM population is not the explanation: the head's highest
probability over all 96 samples' first action on a refused step averages 0.247 and only 5 of the 19 refused
planning steps had any sample above 0.5 (the other 15 refused steps were back-off manoeuvres). So the head is
**systematically blind in the wedged state** — the actions executed there (the carrot's small forward plus a
turn after a back-off, the reverse of the back-off itself) are outside the press rollouts' distribution, where a
blocked context always continues with a ≥ 0.4 forward command — and sharp on the transition it was trained for,
which the planner almost never meets because the grid collision term already steers around visible boxes.
Closed-loop AUROC 0.499 (0.535 / 0.516 / 0.554 under the ablations). Verdict confirmed: the head stays out of the
dead-reckoning rule and out of the CEM cost; its held-out AUROC (0.967 clean) and these closed-loop diagnostics
are reported per kernel. If it is ever to help, the press rollouts need blocked segments under the planner's own
action mix (turn-and-push, reverse-then-push), not only straight presses.

## ADR-014 — Dead reckoning takes its heading from the commanded rotation; held-out splits by rollout; back-off after consecutive blocked steps; critic on the training window (accepted, 2026-11-08)
**Context.** The v8 chain (ADR-013) left room at 13/20 dead-reckoned with the pose head's heading and reached 18/20
when the heading came from the commanded rotation (the `-v8-tuned` run): the misses were heading drift (38–98° at the
end) that steered the robot into the inflated band. Three smaller flaws surfaced with it: the held-out split was by
window, so neighbouring windows of one rollout sat on both sides and the blocked head scored a meaningless 1.000; a
wedged robot (goal 10, 67 blocked moves of 80) pressed into the band for the whole episode because the carrot path
kept pulling through it; and the critic scored whole 29-step clips while the predictor was trained on 10-step windows
(wrong-action AUROC 0.65).
**Decision.** (1) `yaw_source: command` is the headline dead-reckoning protocol: the planner's heading integrates the
commanded angular velocity of the executed frames (ω · max_w · dt), which the executor applies in full whether or not a
move is blocked and which a real robot's wheel odometry or gyro provides; the translation still comes from the pose
head (zero when the blocked head's probability exceeds the threshold). `yaw_source: head` stays available as the
v7 / v8 protocol. (2) `TrainConfig.split: rollout` holds out whole rollouts (`split_dataset`); the plan-eval metrics
read the split from the checkpoint's `train_cfg` and default to `window` for older checkpoints, so numbers stay
comparable within a chain. (3) **Back-off**: after `backoff_after` (3) consecutive planner steps that each had a
blocked move the eval reverses straight for `backoff_steps` (2) steps at `backoff_speed` (−0.5) instead of planning,
with the predictor still asked for the executed motion (`planner.evaluate_sequence`), then re-plans the carrot path
from the estimate. (4) `critic_window: train` scores each clip's first context + horizon steps. (5) The eval renders
its first-person observations at the rollouts' frame size (`image: [256, 192]`, was 128 × 96) so the predictor's heads
see the resolution they were trained on — the first test of why the blocked head is blind in the loop.
**Outcome (room `-v9`, garden `-v8`, same day).** Room **18/20 dead-reckoned** (headline now) and 19/20 with the true
pose; garden **19/20 dead-reckoned** (17/20 under v7) and 20/20 true pose. Heading drift is 0° everywhere; the remaining
misses are wedged states (room 6, garden 2: 40–75 blocked moves) where the back-off reverses and the carrot path pulls
the robot straight back into the band, plus one room goal with 1.1 m of translation drift. The blocked head is **still
0.000 on every refused step at 256 × 192**, so the observation-resolution hypothesis is refuted; the static-context /
stop-segment ambiguity (or the CEM's own selection: the head is only ever asked about actions it already judged free)
remains. The critic's wrong-action AUROC did not move with the training window (0.63 / 0.71).
**Consequences.** Dead reckoning no longer depends on the head for the one quantity the actuators know; its
remaining error is the head's translation (≈ 0.02 m per step). Rollout-level held-out numbers are lower and honest;
v8 and earlier rows were window-split. The back-off is a hand-written recovery rule inside the eval protocol, not a
learned behaviour, and is reported per goal (`n_backoffs`).
**Amendment (same day) — re-localisation against the explicit world, protocol ablations, both held-out splits.**
(6) *Re-localisation.* Dead reckoning drifts (0.02–0.41 m at the end of the `-v8-tuned` episodes) and nothing in the
protocol ever looked back at the world. Every `reloc_every` (5) planner steps the eval now corrects the estimate of the
observed frame against that observation using the explicit world as the map: the scene is rendered with the same
assets and renderer that produce the observations at a coarse-to-fine grid of candidate poses around the estimate
(3 × 3 × 3 at ±0.3 m / ±15°, then a third of the step around the best; ≈ 54 renders) and the estimate moves to the
candidate whose frame matches best (mean absolute difference after 2 × 2 pooling; `eval.relocalize`). On SimRoom an
estimate 0.2 m / 10° off is pulled back to within the fine step (0.1 m / 5°). The observation is itself a splat render,
so the match is at its best case: the number says what re-localisation does to dead-reckoning drift, not how a camera
image matches a splat (that gap is the proxy's or the refiner's problem, not the planner's). (7) *Protocol ablations.*
The planner protocol is one dict (`localization`, `yaw_source`, `reloc_every`, `backoff_after`, `image`);
`protocol_ablations` (name → overrides → `planning_<name>`) replace the single `localization_ablations` list, so a
kernel reports the headline (command heading + re-localisation) next to `noreloc` (dead reckoning alone, the v8 tuned
protocol), `head` (the pose head's heading, the v7 / v8 headline) and `gt`. (8) *Both held-out splits reported.* Because
the v8 predictor was trained with the by-window split, a by-rollout number for it holds out no rollout it never saw;
the plan-eval stage therefore reports `held_out.window` and `held_out.rollout` side by side with `seen_in_training`,
and only a retrain under `split: rollout` gives a clean by-rollout number. (9) *Pinned dataset versions* for kernels
(`world2 kaggle push --pin slug=N`, `dataset_versions` in the Kaggle configs; `<user>/<slug>/<N>` in
`kernel-metadata.json`) so a kernel pushed right after a promote never attaches a stale version.

**Outcome of the amendment (kernel `-v9-reloc`, 2026-11-08).** Room **20 / 20 dead-reckoned** with the commanded heading and
re-localisation every 5 steps (v9 without it: 18 / 20; true pose 19 / 20): 47 corrections, estimate drift 0.115 m before →
0.051 m after each, drift at the end 0.07 m (0.18 m without), 52 blocked moves (85 without). The wedged goal 6 and the
drifting goal 7 are both hits — goal 7's 0.41 m of drift was pulled to 0.04 m at its first correction. With the pose head's
heading plus re-localisation the room is also 20 / 20 (13 / 20 without), but the corrections cancel on average: with a
wrong heading the photometric grid trades heading for position, so the commanded heading stays the headline and
re-localisation is its complement, not a substitute. The blocked head is blind in the loop at 256 × 192 as well (AUROC
0.475); the held-out numbers of the v8 predictor are −38 % (window) and −40 % (rollout) at h = 4 with both splits marked
`seen_in_training`. The kernel landed on a cu130 image, built the `cu130/` gsplat wheel in 346 s instead of paying the
JIT, and that wheel is in `world2-wheels` v8 next to `cu128/` (three smoke runs in a row had landed on cu128).

**Outcome, Part H (2026-11-09) — the numbers over three seeds, on the clean room predictor.** Every protocol now
runs over `seeds: [0, 1, 2]` (20 goals each, a different start / goal draw per seed) and is reported as k / 60 with a
Wilson 95 % interval (`pool_planning`); the room rows use the `-v10` predictor (rollout split, 16 000 steps), the
garden rows the v1 predictor; the blocked head is out of the dead-reckoning rule and the CEM cost (ADR-013 verdict).

| protocol | room (`-v10` + `-v10b`) | garden (`-v9`) |
|---|---|---|
| headline: commanded heading + back-off + re-localisation every 5 steps | **59 / 60 (91–100 %)**, seeds 19 / 20 / 20 | **60 / 60 (94–100 %)**, 20 / 20 / 20 |
| no re-localisation (dead reckoning alone) | **58 / 60 (89–99 %)**, 18 / 20 / 20 | 20 / 20 (84–100 %), seed 0 only |
| pose-head heading + re-localisation | 39 / 40 (87–100 %), seeds 0–1 | not run (budget) |
| true pose | **60 / 60 (94–100 %)** | **59 / 60 (91–100 %)**, 20 / 19 / 20 |
| A* | 60 / 60 | 60 / 60 |

Re-localisation's effect is now one goal in 60 on room (59 vs 58; the remaining miss, seed 0's goal 6, is a wedge:
62 blocked moves, 9 back-offs, drift 0.05 m, a miss under every protocol but the pose-head heading) and nothing on
garden's open lawn (60 / 60 vs 20 / 20 on the one seed); what it does change is the estimate: drift at the end
0.05 m vs 0.13 m on room (121 corrections 0.093 → 0.045 m), 0.06 m on garden (176 corrections 0.080 → 0.047 m), with
81 vs 112 blocked moves. The single-seed 20 / 20 of `-v9-reloc` was therefore a lucky draw by one goal, which is
what the interval is for; the ≥ 50 % gate holds with its lower bound at 89 % on room and 94 % on garden. The
garden's true-pose miss (seed 1, goal 6) ends 0.54 m from the goal with no blocked move: the 40-step cap, not the
world. The budget guard added with this outcome (a run stops between goals, a job starts only with time for it)
explains the two cells with fewer than 60 goals.

## ADR-015 — Object names from CLIP over mask crops; names never change the physics (accepted, 2026-11-08)
**Context.** SAM 2 segments without labels, so every real-scene box has been `object_<id>` since the first
proxy run (67 on room, 39 on garden) and the M2 gate "≥ 6 named objects" could not be evaluated. Names are
what makes the program editable in words ("move the sofa"), what the Mundo export compares on (`category`),
and what the proxy palette keys on. Mundo gets its names from a VLM in the loop; world2 has no VLM budget
and the dev environment cannot reach model hosts, so the pass has to be a small cached model in a Kaggle
kernel with a CPU stand-in for tests.
**Decision.** (1) *Zero-shot CLIP over mask crops* (`proxy.naming`): for each object, its Gaussians are
projected into every segmented view; the segment most of them land on (≥ 30 % of the visible projections)
is its mask there; the 5 views with the largest such masks give crops (mask box padded by 15 %, from the
capture images at the proxy's image cap). HF CLIP ViT-B/32 (`openai/clip-vit-base-patch32`, 0.6 GB in
`world2-models`, fetched by `fetch_models`) scores the crops against three prompt templates over a fixed
vocabulary of 44 classes: Mundo's indoor categories plus what the two Mip-NeRF 360 scenes hold (piano,
plant, vase, bowl, …), garden objects (tree, bush, planter, bench, …) and `other`. (2) *Decision rule*: the
class with the highest mean probability over the views is accepted when that probability is ≥ 0.35 (chance
is ≈ 0.02) and at least half of the views pick it on their own; `other` is never written. Accepted objects
get `cls`, `name = <cls>_<id>`, `cls_source: clip`, `cls_confidence`; the rest keep `object_<id>` with the
probability recorded. (3) *Names never change the physics.* Mass, friction and mobility stay as the proxy
stage set them (`apply_priors: false`): the settle decisions (ADR-007's post-processing) were made on the
geometry, a class prior would override them blindly, and the rollouts / JEPA chain of a scene must stay
replayable from the same dynamics; only the program hash changes. (4) *Where it runs*: a separate CPU stage
`name_objects` over a finished proxy output (it mounts the proxy and capture kernels, no SAM 2 or lift
re-run, ≈ 1 min on 4 cores) writes its own `scene_program.json` / `geometry.json` / `naming.json` /
`naming_sheet.png`; the proxy stage can run the same pass in place (`naming.enabled: true`) for future
scenes. The schema stays v1: `cls_source` and `cls_confidence` are new optional fields with defaults.
(5) *Evaluation* is a manual spot check: the contact sheet (crops + label per object) is read by a person
and 10 boxes per scene are judged right / wrong / undecidable; the M2 "≥ 6 named objects" gate counts
accepted names.
**Outcome (name_objects v3 on both scenes, 2026-11-08).** Room: 24 of 67 boxes named (sofa 6, shelf 5, piano 4,
monitor 3, armchair 2, plant, rug, window, backpack), ≈ 21 of them right on the contact sheet (9 / 10 of the first
ten by id; misses: the footstool as `rug`, a loudspeaker as `monitor`) — the M2 "≥ 6 named objects" gate passes.
Garden: 28 of 39 named but ≈ 15 right (5 / 10 of the first ten): the round table fills the padded crops of the small
vase pieces and of the tall hedge / wall / trunk boxes behind it, so 10 of them come out `garden_table`; a closed
parasol is `wheelbarrow`. The decision rule holds on an indoor scene with distinct furniture and fails on crops whose
background is one dominant object; mask-only crops (background blanked or blurred) and a size prior per class are
the next two levers. 0 GPU-h (CPU kernels, 143 s and 170 s).
**Outcome, Part H (2026-11-09; `name_objects` v4–v7 on both scenes, all CPU).** Three changes to the decision,
none to the physics: (1) a **size prior** (`SIZE_PRIORS`, `size_prior: true`): classes whose range of the
box's longest side excludes the object are dropped from the decision — `garden_table` needs 0.6–3 m, so a
0.3 m vase piece or a 7.7 m hedge box cannot be one; indoor furniture keeps small lower bounds (0.3 m)
because SAM 2 splits a sofa, a shelf or a piano into fragments that are still right to name (a first
version with 1.2 m for `sofa` cost the room its six sofa names); (2) a **minimum of two real-segment
views** (`min_views: 2`; projected-Gaussian fallback boxes do not count); (3) **mask-aware crops**
(`mask_only`): the pixels outside the object's segment greyed out. Mask-only crops alone give high precision
and low coverage — garden 10 / 39 named, all ten right, but room 24 → 9 (CLIP needs the room around a
sofa fragment) — so the default stays the padded crop and the garden scene uses `both`: the class
probabilities of the padded crop and of its masked twin are averaged per view, which keeps the context
without letting the dominant background object decide. Results (spot check on the contact sheets, first
ten named by id and over all): **garden 13 / 39 named** (bush 6, garden_table 5, flower_pot, ball; mean p
0.51): first ten **8 right, 1 wrong** (a 2.2 m tall box behind the table as `garden_table`), 1 undecidable
(an ivy-covered trunk as `bush`); over all 13: 11 right, 1 wrong, 1 undecidable — precision ≈ 85–92 %, from
≈ 55 % (28 named, 12 wrong) in v3, with the 10 false `garden_table` names gone; plain crops with the prior
alone still give 17 named with 4 wrong `garden_table`. **Room 23 / 67 named** (sofa 6, piano 4, shelf 3,
plant 3, monitor 2, armchair 2, rug, window, backpack; mean p 0.61): first ten **9 / 10** (the footstool
as `rug`), over all ≈ 20 right, 2 wrong (+ a loudspeaker as `monitor`), 1–2 undecidable — the v3 quality
with one name fewer (24 → 23). The M2 "≥ 6 named objects" gate holds on both scenes, now with ≥ 85 %
precision on garden too. The garden refiner (ADR-012 outcome) was trained on proxies rendered from the
unnamed v2 program, as room's was.
**Consequences.** Semantic labels exist without a VLM and without touching any trained artifact. The
vocabulary is closed (an object outside it lands on a near neighbour or stays unnamed) and crops carry
background, so thin or small objects and SAM 2 fragments of one object are the expected failure modes;
the confidence threshold trades coverage for precision and is reported with every run. The refiner's
proxy videos were rendered with the fallback palette; a future proxy render of a *named* program uses
Mundo's category colours, so a refiner trained on unnamed proxies must not be applied to named ones (or
be retrained on them).

## ADR-020 — Shared capture registry, index only (accepted, 2026-11-13)
**Context.** Spatial Data Foundry, WLdex and world2 read the same raw captures on the external data
root (`6.SLI`). Products kept private copies (one clip exists five times) and nothing recorded which
capture a result came from. The copy on the drive is not fully content-verified and other products'
records point at its current paths.
**Decision.** Leave every file in place. Add `sources/captures.json` (one entry per raw capture: ID =
file stem, size, SHA-256, companions, copies) and an append-only `products/<product>/ingests.jsonl`
per product. One standard-library tool, `world2.capture.sli_sources` (copied to `tools/` on the drive),
provides `scan`, `verify`, `record`, `report`. The world2 capture stage accepts
`source: {kind: video, capture: <id>}` with the root from `SLI_DATA_ROOT` and appends its own record.
Rejected: reorganising `sources/` and replacing duplicates with references (changes paths other
products rely on, on an unverified copy; can follow later using the registry); a content-addressed
store (unreadable when browsing, forces every product to change at once).
**Evidence.** Drive scan registers 22 captures (8.09 GB), finds 7 copies and backfills 5 records;
`verify --full` reports 0 problems; a before/after listing shows only added files. 24 CPU tests.
**Consequences.** `scan` never rewrites the id, path, size or hash of an existing entry (companions
and copies are refreshed): a changed file is reported by `verify`, and a deliberately replaced capture
needs its entry removed by hand. `record` re-hashes the capture by default (`--skip-hash` opts out).
The world2 stage accepts `.mp4` captures only and hashes the capture before writing any frame; its
record carries `n_frames`/`registered`, is `failed` when either is zero, and supersedes the earlier
record for the same output directory; a record that cannot be written is logged and put in the
manifest as `ingest_error`, it does not fail the stage. The record is appended before the stage
runner writes the `done` manifest. `report` flags unreadable record lines and records whose capture
is unregistered or has different content. Backfilled records claim only that a
product holds a copy. Foundry and WLdex code is unchanged, so their future ingests are recorded only
if someone runs `record`. world2 still cannot reconstruct from 360 footage; that is separate work.
