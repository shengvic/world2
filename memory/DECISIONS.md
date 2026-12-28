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
**Consequences.** Semantic labels exist without a VLM and without touching any trained artifact. The
vocabulary is closed (an object outside it lands on a near neighbour or stays unnamed) and crops carry
background, so thin or small objects and SAM 2 fragments of one object are the expected failure modes;
the confidence threshold trades coverage for precision and is reported with every run. The refiner's
proxy videos were rendered with the fallback palette; a future proxy render of a *named* program uses
Mundo's category colours, so a refiner trained on unnamed proxies must not be applied to named ones (or
be retrained on them).


## ADR-016 — Auditable validation before further product development (accepted, 2026-11-09)
**Context.** The M0–M6 summary masks unmeasured synthetic gates, overlapping
training/evaluation rollouts, and an A* "success" field assigned from reachability.
The user authorized validation, scene reliability, an edit demonstration, fresh
phone capture, then a browser viewer, in that order.
**Decision.** Keep acceptance thresholds unchanged. Count proxy recovery only when
both geometry and class match; report geometry-only recovery separately. Implement
camera pose accuracy after proper Sim(3) alignment. Require at least two rollouts
for a rollout split, fit normalization on training frames, and persist split/data
provenance and normalization in predictor checkpoints. Refuse incompatible or
unrecorded resumes; preserve historical checkpoints for evaluation. New reports
label unverified holdouts and legacy A* reachability explicitly.
**Consequences.** Earlier result files remain historical records. Existing predictor
checkpoints cannot be resumed under the new clean-training protocol; a fresh run
is required. CPU integration checks, synthetic gates, measured A* execution and
new GPU results are still pending. No improved model quality is claimed by these
source changes.

## ADR-017 — Preserve reconstruction state and bound coarse-mask refinement (accepted, 2026-11-09)
**Context.** Installed dependencies exposed three baseline failures and incomplete synthetic validation.
CPU reconstruction discarded sampling metadata and reset Adam/view RNG on resume. At 20 cm sampling,
small objects fall below real-scene point-count thresholds; unrestricted 2D silhouette fitting distorted
otherwise accurate 3D boxes. The CPU colour naming stand-in was dominated by crop background.
**Decision.** Preserve CPU reconstruction metadata, Adam and sampling state; completed runs retain their
step count. Keep GPU resume explicitly unverified. SimRoom uses a ten-point minimum and refinement limits
of 5 cm translation, 10% size and 0.1 rad yaw; real-scene defaults remain unchanged. Add optional
`background=mean` naming crops, preserving foreground pixels and projection-box fallback.
Executed A* and CEM both score arrivals on every frame under equal maximum frame budgets.
**Evidence.** Ruff, mypy and 129 CPU tests pass; full CPU e2e completes. Reconstructed object recovery is
7/8 (87.5%) at the original class + IoU gate. Independent textured ray-box SimRoom images register 52/52
views with COLMAP (median 0.000984 m / 0.0167 degrees). The coarse splat images register zero cameras,
and their preliminary depth error against exact surfaces is 0.181 m; no dense-render gate pass is claimed.
**Consequences.** Synthetic reference pose success does not establish phone-capture quality. Clean GPU
retraining remains necessary. Its prepared private snapshot identifies uncommitted source by SHA-256,
rather than falsely treating the current HEAD archive as the new implementation. Upload is blocked by
session DNS; no new GPU run or later roadmap milestone has been completed.


## ADR-018 — Complete reconstruction checkpoints and independently sampled critic (accepted, 2026-11-11)
**Context.** The clean planning audit passed navigation but its critic sampled the first 200 clips,
including training trajectories. GPU reconstruction checkpoints saved only weights and step number.
**Decision.** For rollout-trained checkpoints with provenance, the critic verifies the dataset hash
and training-frame normalization then scores recorded validation trajectories only. Legacy scores
carry no independence claim. GPU training persists Adam, schedule, strategy and random state;
legacy or changed-config continuation is rejected rather than called reproducible.
**Evidence.** CPU regressions cover critic overlap/content rejection, exact stochastic state restoration,
and real subprocess termination/restart plus completed-run step preservation. Actual CUDA acceptance
is pending the prepared 2,000/7,000-step room experiment; no GPU quality pass is inferred.
**Consequences.** Historical artifacts are retained. The new source snapshot and fresh GPU kernels
must be executed before closing Step 1. Dense ray-box depth and complete-session throughput measurements
retain their original thresholds; silhouette review and later roadmap work remain open.


## ADR-019 — Explicit projection smoothing for dense synthetic depth (accepted, 2026-11-12)
**Context.** Increasing surface density alone left four of twenty views above the 2 cm depth gate.
**Decision.** Expose finite, nonnegative `eps2d` in both renderer constructors/factory and
`renderer_eps2d` in stage configuration. Use 0.05 with 0.03 m sampling for the validated synthetic
profile; preserve the 0.3 default for existing real-scene rendering and reconstruction training.
**Evidence.** Controlled T4 comparison passes 20/20 views at 0.03 m / 0.05, worst median 0.017452 m.
All 80 saved case/view arrays reproduce reported metrics; coverage and proxy/seg agreement are 1.0.
CPU integration passes 153 tests and full e2e; narrow independent review approves.
**Consequences.** Original failed experiments remain intact. GPU evidence uses the frozen source
with an override; the new API itself has CPU/adapter validation. Real-scene appearance at 0.05 is
unvalidated. The queued throughput baseline retains frozen source and default real-scene smoothing.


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

## ADR-021 — Product requirements, step specs and a definition of done (proposed, 2026-11-13)
**Context.** The repo had gates (`docs/03` §2) and an approved order of five steps (ADR-016), but
no statement of who the product is for, what v1.0 contains, or when a step counts as finished. A
review against the gates on 2026-11-13 found: the milestone summary and README say every gate is
met, while two gates fail as written (M1 resume, M3 depth on default settings) and the
blocked-motion detector fails in closed loop; step 1 has evidence but is not closed; steps 3–5
have no contract to build against.
**Decision.**
1. `docs/05-prd.md` is the product requirements document: problem, goals and non-goals, personas,
   v1.0 scope, roadmap, functional and non-functional requirements with acceptance criteria,
   success metrics, risks, open questions.
2. `docs/specs/` holds one spec per roadmap step: S1 audited baseline, S2 blocked motion, S3
   object edit, S4 own-place capture, S5 browser viewer. Each has requirements traced to the PRD,
   data contracts, acceptance criteria and a build order.
3. The definition of done (PRD §8) has three levels: a change, a roadmap step, v1.0. It also lists
   what never counts as done.
4. Two vocabularies stay separate. A **gate** is a binding threshold in `docs/03`; none changes
   here (ADR-016). A **target** is a PRD number tagged `[estimate]`; it is logged, not binding,
   until an ADR confirms it when its step exits. New step thresholds enter the gate register with
   `binding: false`.
5. Reports use four statuses: `pass`, `fail`, `pending`, `exception`. An exception needs its own
   accepted ADR.
6. The specs name these contracts: `world2.acceptance/1`, `world2.blocked-decision/1`,
   `world2.edits/1`, `world2.edit-metrics/1`, `world2.preflight/1`, `world2.viewer-bundle/1`.
**Evidence.** No new measurement; this ADR records documents. The review used the audited numbers
already in `docs/03` and the two runbooks. Facts checked in code while writing: the capture stage
keeps `fx fy cx cy` and drops the distortion term COLMAP estimates, with no undistortion;
`relocalize` searches x, y and yaw only, on a 0.1 m / 5° refined grid; `GaussianSet.transformed`
does not rotate colour coefficients; rollout metadata carries `program_sha` and `fps`.
**Consequences.** No gate, threshold, code or result changes with this ADR. It stays *proposed*
until the owner answers PRD §11 (Q1–Q9); the defaults written there apply meanwhile. The two
failing gates stay `fail` until the owner decides on the drafts in S1 §6. README and the results
pages are not edited here; regenerating them from the acceptance report is S1 work. When a step
exits, its `[estimate]` tags are settled by ADR and removed from the PRD in the same commit.

## ADR-022 — Release plan v1.0 / v1.1 / v2.0; real-robot execution as a potential spinoff (proposed, 2026-11-14)

**Context.** ADR-021 gave the project a PRD whose scope and definition of done covered v1.0
only (roadmap steps 1–5). Everything after it sat in one list of non-goals: 360 footage,
few-view and single-image worlds, filling areas the camera never saw, a real robot. The owner
asked what later versions would hold, then decided: the PRD and specs should carry v1.0, v1.1
and v2.0, and real-robot work should be a potential spinoff project, not a version and not part
of any definition of done.

**Decision.**
- Three releases, each with its own definition of done in PRD §8. **v1.0 "One measured place"**
  = steps 1–5 (S1–S5); its definition of done is unchanged from ADR-021. **v1.1 "The captures
  you already have"** = step 6 (S6, 360 footage) plus a second own-place scene (FR-F5), the
  scale check (FR-F4) and planning in an edited world (FR-E6). **v2.0 "Less capture"** = step 7
  (S7, few-view worlds) and step 8 (S8, single-image worlds and completion).
- Each release includes the one before. A later release never weakens an earlier gate. Releases
  exit in order; a slice with no dependency on the open release may start early.
- The spec number is the roadmap step number. Three specs are added: `S6-360-footage.md`,
  `S7-few-view-worlds.md`, `S8-single-image-worlds.md`.
- Every requirement in PRD §7 names its release in a **Rel** column. Within a release, P0 = the
  release cannot ship without it, P1 = wanted and may slip to the next release, P2 = not
  scheduled, and the design must not block it. A requirement moves between releases only by ADR.
- Rows re-mapped: FR-A5, FR-C6 and FR-G5 are P1 in v1.1; FR-E6, FR-F4 and FR-F5 are P0 in v1.1;
  FR-A6 is superseded by groups H and I; the fill that FR-E7 and S3-R12 carried is now FR-J2 and
  S8-R5; S4-R13 is now spec S6. New groups: **H** (360 footage, v1.1), **I** (few-view, v2.0),
  **J** (single image and completion, v2.0). New NFR-8 (provenance) and NFR-9 (model licences).
- **Real-robot execution is a potential spinoff project** (PRD §6). It is no release, has no
  step and no gate, and is outside every definition of done. No requirement in the PRD may be
  justified by the spinoff alone. If it is ever taken up, it starts with its own PRD and ADR,
  and a robot acts only on observed geometry.
- Two contracts are proposed with the new specs: the sidecar `views.json` (`world2.views/1`,
  S6), which leaves `cameras.json` untouched, and `scene_program.json` **v2** (S8), which adds
  provenance and loads v1 files as fully observed. Neither exists in code yet.

**Evidence.**
- At least 11 of the 22 registered captures are 360 footage (10 raw `.insv`, at least one
  7680 × 3840 equirectangular `.mp4`), and the capture stage refuses or cannot use them
  (`src/world2/stages.py`; `run_colmap` takes one pinhole-family camera and no rig). The team
  already holds the input v1.1 needs.
- `docs/04` §4 already lists single-image worlds as longer-roadmap work. `capture/vggt.py` is a
  stub that raises `NotImplementedError` (ADR-006), and the reconstruction loss has no depth
  term and no mask support, so few-view input is new work, not a setting.
- Nothing in v1.0–v2.0 needs robot hardware: planning, re-localisation and the critic are
  judged in simulation and against held-out photos. A robot would add safety, hardware and
  sim-to-real work that no current gate measures.

**Consequences.** Docs only. No code, config, gate, threshold or result changes; `docs/03`
gates stay as they are (ADR-016). Every new number is tagged `[estimate]` and every unchecked
fact about a third-party model or library `[verify]`; new thresholds would enter the gate
register with `binding: false` and become binding by ADR at the exit of their step. This ADR
stays `proposed` until the owner answers PRD §11 Q10–Q15 (the release plan itself, which 360
capture, the few-view count, T4-only generation, model licences, the spinoff); the defaults
written there apply meanwhile. v2.0 carries the largest unknowns: both of its steps open with a
probe and a licence check, and S8 has a stop rule under which the model-free `plane_patch`
completer still ships if no generative candidate fits a T4. The order of steps 1–5 and the
v1.0 definition of done are untouched, so work in progress is not re-planned.

## ADR-023 — M1 resume gate is measured on the shared-prefix protocol (accepted, 2026-11-14)

**Context.** The M1 resumability gate reads "kill at 2k steps, re-run, identical final step
count and PSNR within 0.1 dB" (`docs/03` §2). Two GPU runs trained independently from step 0
differ by 0.1535 dB, so the gate fails as written. S1 §6.1 set out three options: (a) make GPU
training bit-deterministic, (b) keep the threshold and name a protocol that measures the restart
alone, (c) widen the threshold. The owner chose (b) on 2026-11-14 (PRD §11 Q3).

**Decision.** `M1.resume_psnr` is measured on the **shared-prefix protocol**: continue one run
to the end; restart twice from a byte-identical copy of its step-2,000 checkpoint; require exact
restoration of optimizer, schedule, strategy and RNG state, the same final step count, and every
pairwise PSNR difference ≤ 0.1 dB. The threshold stays 0.1 dB. The difference between
independent runs is reported beside it as the noise floor and is not gated.

**Evidence.** `out/validation/gpu-diagnostic-audit.json` (2026-11-13): both restarts restore
state exactly; all three runs end at step 7,000; the pairwise differences are 0.0108 dB
(continuous vs restart A), 0.0746 dB (continuous vs restart B) and 0.0639 dB (A vs B). Two
restarts from the same bytes still differ by 0.06 dB, so the noise of GPU training alone is of
that size and no two independent runs can meet 0.1 dB reliably, resumed or not.

**Consequences.** The acceptance report shows this gate as `exception`, never as `pass`, and
keeps the 0.1535 dB default-protocol result beside it (S1-R4). The evidence file calls itself
`diagnostic_only`: that described its role before this ADR; it is the first measurement under
the protocol and the report may read it as the exception's evidence without a new run. The gate
text and threshold in `docs/03` §2 are unchanged; a note there names the protocol. Option (a) is
not scheduled. No code, config or result changes with this ADR; the exception entry in
`configs/gate_exceptions.yaml` is S1 work.

## ADR-024 — M3 depth gate is bound to a committed dense profile; per-asset smoothing goes to the retrospective (accepted, 2026-11-14)

**Context.** The M3 render-alignment gate asks for a median absolute depth difference under 2 cm
on SimRoom (`docs/03` §2). With the default 0.3-pixel projection smoothing it fails in 12 of 20
views at 0.03 m proxy spacing. ADR-019 added an opt-in smoothing value and showed that 0.05
passes all 20 views, and kept 0.3 as the default because trained splats were optimised with it.
S1 §6.2 set out three options: (a) one global smoothing value, (b) smoothing per asset, (c) bind
the gate to a committed dense profile. The owner chose (c) on 2026-11-14 (PRD §11 Q3) and asked
for (b) to be listed as later work in a retrospective section.

**Decision.**
- `M3.depth_alignment` is measured with the profile in a committed file,
  `configs/validation/synthetic-dense.yaml`: 0.03 m spacing, `renderer_eps2d: 0.05`, the 20
  recorded views. The run reads that file and takes no command-line override. The threshold
  stays 2 cm. The default-profile result is reported beside it.
- Renderer defaults do not change: real scenes keep 0.3 (ADR-019).
- Per-asset smoothing (mesh-derived proxies at 0.05 and trained splats at 0.3 in one image) is
  item **RT-1** of the retrospective list in PRD §6: tuning that refines the results of a release
  after it ships. It is outside every definition of done and enters a release only by ADR.

**Evidence.** `out/validation/depth-filter-audit.json` (2026-11-13, ADR-019): at 0.03 m spacing,
8/20 views pass with 0.3 (worst per-view median 2.36 cm) and 20/20 with 0.05 (worst 1.745 cm);
at 0.015 m, 16/20 with 0.3 and 20/20 with 0.05 (worst 1.00 cm). All 80 saved arrays reproduce
the reported values. That run used the frozen source with a command-line override.

**Consequences.** The report shows `exception` once a run from the committed profile passes;
until the file exists and that run is inspected the gate is `pending`, with the 2026-11-13
figures as the expected result. The file and the run are S1 work (the step's 0–0.5 GPU-hour
allowance covers it). Known limit, to be stated in `docs/03`: the depth channel of real-scene
rollouts is outside this gate. Proxy objects there are rendered at the scene's spacing with 0.3
smoothing, so their depth edges can be off by more than 2 cm. RGB and segmentation are not
affected by this decision. When RT-1 is taken up and the gate passes on the default profile,
a new ADR supersedes this one and the exception is removed.

## ADR-025 — Step-4 capture: source, privacy and compute (accepted, 2026-11-14)

**Context.** Step 4 (S4) needs one capture of a place the team controls, and nothing own-place
has been uploaded anywhere yet. PRD §11 Q4 asked which capture; Q5 asked whether it may go to a
private Kaggle dataset and whether an own-place world may be hosted publicly. All 22 registered
captures are Insta360 footage; the flat clips among them are wide-angle and no ordinary phone
clip exists (S4 §2). The owner answered both questions on 2026-11-14.

**Decision.**
- **Source.** The step-4 scene is a fresh phone clip recorded to the S4 guide. The second option
  is an existing registered Insta360 clip in flat (single-lens) form. It is used when no fresh
  clip is available once the CPU slices of S4 are built, or when the fresh clip and its spare
  take both fail pre-flight or registration. 360 exports of those captures wait for S6 (v1.1).
- **Privacy, now.** The capture may be uploaded to a private Kaggle dataset. No image of the
  place enters git: no frame, splat, render or thumbnail; results pages for the scene carry
  numbers only. Because the footage sits on a hosted third-party service in exchange for free
  GPU time, the room is chosen so that nothing sensitive is in view. The same test applies to
  the second option: an existing clip is looked through by the owner before any upload.
- **Why this is enough for now.** The hypothesis under test is that the pipeline turns an own
  place into a passing world (S4 exit). A room with nothing sensitive in view tests it at no
  cost on the free T4.
- **Privacy, later.** Once that hypothesis holds, a stricter path is added: the same stages on a
  **paid GPU rented on RunPod**, offered as an advanced option beside the free T4, so that a
  sensitive place never has to be uploaded to Kaggle. Recorded as PRD NFR-10 and S4-R14.
- **The free T4 stays the default and the reference.** Gates, GPU-hour budgets and published
  numbers are judged on the free path (NFR-1, G5). No gate may depend on the paid option.
- **Public hosting of an own-place world is not granted.** It stays out of every release until
  the owner says otherwise.

**Evidence.** Registry report under ADR-020 (22 captures, all Insta360: 10 raw `.insv`, 12
`.mp4`). The capture stage keeps `fx fy cx cy` and drops the distortion term with no
undistortion today (S4 §2), so a wide-angle clip depends on the lens work in S4 §6.3. One clean
room chain took about 2.5 GPU-hours on a T4.

**Consequences.** S4 slices 5 and 6 are unblocked except for two facts the owner still owes: who
records, and which room. If the second option is used, the report names the source and its lens,
and undistortion may crop the view; a clip that loses more than a third of its area is treated
as unsuitable (S4 §9). The private compute option is not built and has no spec beyond S4 §6.8;
its placement (v1.1, P1), its cost cap and the choice of GPU are proposals tagged `[estimate]`,
and facts about RunPod are `[verify]` (PRD §11 Q16). It needs a second runner beside
`src/world2/kaggle` that reuses the stage commands, manifests and artifact layout, and its API
key follows the rule for all secrets (NFR-4). PRD §11 Q13 (may the one-off generation stage of
step 8 use a larger GPU?) is a separate question and stays open. Docs only.

## ADR-026 — v1.0 is not a public release; no licence is chosen (accepted, 2026-11-14)

**Context.** PRD §11 Q9 asked whether v1.0 is a public release, which would need a licence and
a sanitising pass. The repository has no licence file. The owner answered on 2026-11-14: no
public licence.

**Decision.** v1.0 is not a public release. No licence is added and the repository stays
private. Later releases inherit this until an ADR changes it.

**Evidence.** No `LICENSE` or `COPYING` file exists at the repository root. Third-party models
in use or planned carry their own terms (NFR-9), some of them research-only `[verify]`.

**Consequences.** Nothing in the v1.0 definition of done depends on publication. "Public" in
FR-D2 and PRD §9 means the README and results pages as the team reads them, not a published
site. The default of PRD §11 Q14 applies: research-only model licences are acceptable while no
release is public, and each is recorded in the manifest of the stage that uses the model.
`README.md` and `CLAUDE.md` describe world2 as open-source: that is the aim, not the present
state, and the wording is left as it is. Before any future public release: an ADR that
supersedes this one, a licence, a sanitising pass over history and docs, a licence check on
every model and dataset shipped or shown, and no own-place data (ADR-025). Docs only.

> Note 2026-12-17 (superseded in part): ADR-055 supersedes the clause "the repository stays
> private". The owner switches the repository between private and public on GitHub to get free CI
> minutes. The rest stands: no release is public and no licence is chosen. The text above is
> unchanged.

## ADR-027 — Paid GPU is a fallback and a production path, not development work; the owner records the step-4 clip (accepted, 2026-11-16)

**Context.** ADR-025 added a paid GPU rented on RunPod as a stricter privacy path, to follow
once step 4 had passed. PRD NFR-10 and S4-R14 placed it in v1.1 at P1, as a proposal (PRD §11
Q16). On 2026-11-16 the owner said that the RunPod choices are optional once the Kaggle T4
cannot satisfy the needs, because RunPod may be an extra cost in the project development plan,
and that RunPod could be used at production time once there is a corresponding paid contract.
In the same message the owner said they can record the room clip, which answers the part of Q4
that ADR-025 left open.

**Decision.**
- **Development runs on the free Kaggle T4.** The paid GPU is not development work. It belongs
  to no release, has no build slice, and nothing is spent on it in the development plan.
  NFR-10 and S4-R14 become P2: not scheduled, but the design must not block it.
- **Case 1: the T4 cannot meet a need.** During development the paid GPU may be taken up only
  when a measurement shows that a requirement of the release in hand cannot be met on the T4.
  It then needs its own ADR, which names the need, the measurement and a cost cap, and the
  owner's go-ahead for the spend.
- **Case 2: production under a paid contract.** The paid GPU may be used at production time
  once a corresponding paid contract exists. The contract carries the cost.
- **A sensitive place waits.** The stricter privacy path of ADR-025 is no longer scheduled.
  During development an own-place capture is a room with nothing sensitive in view, as before.
  A place that fails that test is not captured during development. It waits for case 2.
- **Unchanged.** The free T4 is the default and the reference for every gate, GPU-hour budget
  and published number. Whenever the paid GPU is used, the rules of S4 §6.8 apply: the same
  stage commands and gates, a labelled report, the API key in no tracked file, kernel, manifest
  or log, and storage in the owner's account that is removed when the run ends.
- **Who records.** The owner records the step-4 clip to the S4 guide (§5) and chooses the room
  under the rule of ADR-025.

**Supersedes.** The "Privacy, later" clause of ADR-025 and the placement "v1.1, P1" in its
consequences. The rest of ADR-025 stands: the order of the two sources, the privacy rules for
the free path, the free T4 as default and reference, and no public hosting of an own-place
world.

**Evidence.** No measurement was needed for this decision. M0–M6 took about 21 T4 GPU-hours,
one clean room chain about 2.5, and the throughput run produced 1,000 × 64 frames in 47.61
minutes. None of the gates that fail today fails for lack of GPU capacity.

**Consequences.** PRD §11 Q16 is answered: no release; the cost cap, the GPU and the hosting
tier are set by the ADR of case 1 or by the contract of case 2, and the figures in S4 §6.8 stay
as notes tagged `[estimate]` and `[verify]`. Q4 is answered in full. The option is renamed from
"private compute option" to "paid compute option" in the PRD, the specs and the glossary,
because privacy is no longer what starts it. S4 build slice 8 loses the option, and slice 5
waits only for the owner's clip. Q13 (may the one-off generation stage of step 8 use a larger
GPU?) stays open: case 1 is the rule under which it would be decided, and its default stays T4
only. "Production" and "paid contract" are conditions, not a plan: the PRD defines no
production phase and no release is public (ADR-026). Work for a paying party is commercial use,
so the default of Q14 (research-only model licences are acceptable while no release is public)
would not cover it; a licence check on every model and dataset comes before any production run
`[verify]`. Reading "cannot satisfy the needs" as a measured shortfall recorded by ADR is the
writer's reading; the owner corrects it if it is wrong. Docs only.

## ADR-028 — The owner defines the two cases of ADR-027: a T4 shortfall, and production (accepted, 2026-11-16)

**Context.** ADR-027 named two cases in which a paid GPU may be used. It worded case 1 as "a
measurement shows that a requirement of the release in hand cannot be met on the T4" and marked
that wording as the writer's reading. It worded case 2 as "production under a paid contract"
without saying what production is. On 2026-11-16 the owner gave both meanings: "cannot satisfy
the needs" means that the specs and performance of the Kaggle T4 cannot satisfy the GPU needs of
the product; "paid work" means the commercial projects that apply the product.

**Decision.**
- **Case 1, in the owner's words.** The specs or the performance of the Kaggle T4 cannot satisfy
  a GPU need of the product. Specs are what the card has, for example its 16 GB of memory.
  Performance is how long the product's work takes on it.
- **Case 2, in the owner's words.** Production is a commercial project that applies the product.
  The paid GPU may be used in such a project once its paid contract exists. The contract carries
  the cost.
- **Procedure for case 1, carried over from ADR-027.** The shortfall is shown on the T4 by a
  failed run or a measurement. Its own ADR names the need, the evidence and a cost cap, and the
  owner approves the spend.

**Supersedes.** The wording of case 1 and case 2 in ADR-027, and its sentence that marks case 1
as the writer's reading. The rest of ADR-027 stands.

**Evidence.** None needed. As of 2026-11-16 no case-1 shortfall is on record: M0–M6 and the
validation runs fit the T4 (ADR-027, Evidence).

**Consequences.**
- The wording is replaced in PRD NFR-10, the risk row, Q13 and Q16; in S4-R14 and S4 §6.8, §9
  and §10; in `docs/04`, `CLAUDE.md` and the glossary, which gains the term "production".
- A GPU need of the product is something the product must do, written as a requirement in the
  PRD or a spec. A shorter wait for the developer is not one. This sentence is the writer's
  reading of "the GPU needs of the product".
- Commercial use is now the owner's stated meaning of production, so a licence check on every
  model and dataset the project uses is a precondition of case 2. What each licence allows is
  still to be checked `[verify]`.
- PRD §11 Q14 stays open, and its default now has a cost: a feature built on a model whose
  licence forbids commercial use could not be used in a commercial project. The row says so.
- Commercial projects are a condition, not a plan. The PRD has no production phase, no persona
  and no requirement for them, and no release is public (ADR-026). Making commercial use a goal
  of the product would be a PRD change with its own ADR.
- Q13 stays open, with its default T4 only. A generation stage that does not fit the T4 would be
  a case-1 shortfall; whether a release may depend on a paid GPU is the part still to decide,
  because NFR-1 keeps every GPU stage on one free T4 session.
- Docs only.

## ADR-029 — Edit file format `world2.edits/1` (proposed, 2026-11-16)

**Context.** S3 (object edit) needs a file that says which objects of a scene program move, go,
are copied or are added, and that can be replayed exactly. S3 §5.1–§5.3 sketched it; the S3 build
plan (rulings 5–10, 24) fixed the open points. The file goes in git, so it must carry no image and
no path.

**Decision.**
- **Schema.** `world2.edits/1`: `{schema, name, scene, base_program_sha, ops[]}`, at least one op.
  `name` matches `^[a-z0-9][a-z0-9_-]{0,63}$`. Ops: `move` (exactly one of `to` and `by`), `remove`,
  `duplicate` (exactly one of `to` and `by`, optional `name`, default `<source name>_<new id>`) and
  `add`. Validation is strict: unknown keys are errors, and every apply-time error names its op
  index and kind (`op <i> <kind>: …`). Files live at `configs/edits/<scene>/<name>.json`
  (amendment (a)).
- **Hash binding.** `base_program_sha` must equal `SceneProgram.sha()` of the input, and `scene`
  its name; otherwise the edit is refused, because it was written against a different world.
- **Poses.** `to` (of `move` and `duplicate`) takes `pos` (2 numbers keep the height, 3 set it;
  `add` needs 3) and either `yaw_deg` or a wxyz `quat` (norm within 1 %), and keeps the old
  orientation when neither is given. `by` takes `dpos` (2 or 3 numbers) and `dyaw_deg`, applied
  as a z rotation on the left of the old quaternion. Moving an articulated object is an error.
- **New IDs (amendment (b)).** New ID = `max(IDs in the input program, meta.edit.max_id of the
  input, IDs assigned earlier in the file) + 1`. `max_id` counts IDs that were created and then
  removed in the same file, so no ID is given out twice along a lineage.
- **`meta.edit`.** `{name, edits_sha, base_program_sha, max_id, ops[{index, kind, id, new_id}],
  created{"<id>": {from, root}}, transient[]}`. `created` holds surviving new objects only; `root`
  is the input-program ID the copy descends from (null for an `add` and for copies of added
  objects). Lineage is computed by one replay pass before any object is built. The scene program
  stays at version 1; only `meta` grows.
- **`add` (amendment (c)).** Path-free primitives only; today that is `box`. A mesh needs file
  paths, which an edit file never carries, so a mesh `add` is an error. Added and duplicated
  objects get `source: "edit"` and confidence 1.0.
- **Placement (amendment (i)).** Each named object is reported with: overlaps by 15-axis SAT on
  oriented boxes (walls as boxes; overlap tolerance 0.005 m `[estimate]`); inside the floor
  polygon and below the ceiling, tested on all 8 corners; support, measured from the lowest of the
  8 corners, within 0.02 m of the floor or of the top face of a level object whose top overlaps the
  footprint. A tilted object is never a supporter. A tilted edited object is supported only by
  the floor; resting on another object it is unsupported with `support_reason:
  "tilted_object_needs_floor"`. `possible` is no overlap above tolerance, inside, below the
  ceiling and supported.
- **Later in the same version.** The `set` op (S3-R10) joins `world2.edits/1` in S3 Task 8 under
  ADR-031; it adds an op kind and changes nothing above.

**Consequences.**
- `src/world2/proxy/edit.py` holds `EditFile`, `apply_edits`, `lineage`, `edited_ids` and
  `placement_report`; tests in `tests/test_edit_program.py`.
- S3 §5.1–§5.4, `docs/01` §6.6 and the glossary row "Edit file" describe this format.
- Thresholds stay `[estimate]`; the S3 gates are not changed by this ADR.

## ADR-031 — `set` op in `world2.edits/1` (proposed, 2026-11-17)

**Context.** ADR-029 announced a fifth op of `world2.edits/1`, `set` (S3-R10, P1): change named fields
of one object without moving it. S3 Task 8 builds it.

**Decision.**
- **Op.** `{op: "set", id, name?, cls?, mobility?, mass?, color?}`. At least one field is given
  (`op <i> set: nothing to set`); `mobility` is `static` or `dynamic`; `mass` > 0; `color` is 3 numbers
  in [0, 1]; unknown keys are errors. Setting the `mobility` of an articulated object is an error.
  The format version stays `world2.edits/1` (an op kind is added, nothing else changes).
- **Program.** `apply_edits` writes the named fields only. A `cls` set also records
  `cls_source: "manual"` and clears `cls_confidence`, because the class is now decided by hand
  (ADR-015). `meta.edit.ops` gets `{index, kind: "set", id, new_id: null, fields: [names]}`.
- **Splat.** A `set` changes no Gaussian. `color` changes the program field only: `proxy` mode ignores
  `obj.color` and the photographic splat is never recoloured. The op report has `appearance: null`.
- **Stage.** A set-only file has no edit site, so it takes the no-site branch of S3 §5.4 (g): no clip,
  `site: null`, `clips: null`, `locality_psnr_db: null`, `clips_skipped_reason: "no_edit_site"`,
  complete, `world2 edit` exits 0.

**Consequences.**
- `src/world2/proxy/edit.py` (`SetOp`), `src/world2/render/edit.py` (docstring only) and the tests in
  `tests/test_edit_program.py`, `tests/test_edit_splats.py` and `tests/test_edit_stage.py`.
- `docs/01` §6.6, S3 §5.1 and the glossary row "Edit file" describe it. No gate or threshold changes.

## ADR-030 — S3 critic threshold (proposed, 2026-11-17)

**Context.** S3-R7 measures whether the JEPA critic gives an impossible edit (object embedded in
another, floating, or a ghost with no collision) a higher energy than its possible twin. S3-R8 says
the threshold for that AUROC is set by ADR after the first measurement; until then the spec carries
0.70 `[estimate]`. The first room measurement is in.

**Measurement (room, 2026-11-17).** Edit kernel `shengruan/world2-edit-mipnerf360-room-s3demo-v2`
version 1 (code at `4d0edb8b`); predictor from `shengruan/world2-jepa-train-mipnerf360-room-clean-20261109`
version 1 (the clean rollout-split predictor, unchanged). The numbers below are the local recompute
from the kernel's pair records, `out/s3/r3-recompute-20261117b/recomputed.json` (sha256
`ed362dd7cbb1094870b842fc3f6004e36c2f214e19dd53b39b5b562271a211e0`); the valid-pair rows equal the
kernel's own summary. Intervals are 95 % bootstrap intervals (1,000 resamples of pairs, seed 0).

| Pairs | Class | n pairs | AUROC | 95 % interval |
|---|---|---|---|---|
| valid | overall | 23 | 0.573 | 0.454 – 0.684 |
| valid | embedded | 8 | 0.469 | 0.281 – 0.656 |
| valid | floating | 8 | 0.484 | 0.328 – 0.641 |
| valid | ghost | 7 | 0.816 | 0.571 – 1.000 |
| distinct | overall | 21 | 0.569 | 0.433 – 0.692 |
| distinct | embedded | 7 | 0.429 | 0.224 – 0.612 |
| distinct | floating | 8 | 0.484 | 0.328 – 0.641 |
| distinct | ghost | 6 | 0.806 | 0.500 – 1.000 |

62 pairs were tried (embedded 15, floating 13, ghost 34) on 8 configured objects of the room's 67;
23 were valid (from 7 of the 8 objects; object 20 gave none), 21 of them distinct. S3-A11 (AUROC over
at least 20 pairs, overall and per class, with intervals) is met as a measurement.

**Decision (proposed).**
- No threshold is set in code, and none is accepted here. 0.70 stays `[estimate]` in S3 and the
  critic AUROC stays a reported number: it is not a gate in `configs/gates.yaml`.
- The result is negative and is recorded as such. The overall AUROC is below 0.70 and its interval
  includes 0.5, so on this set the critic does not separate impossible edits from possible ones.
  Only the ghost class is above chance over valid pairs, and over distinct pairs its interval
  reaches 0.5.
- Accepting a threshold is the owner's decision. The controller's recommendation: accept none yet.
  With about 20 pairs the interval is about ± 0.12 wide, so no threshold between 0.5 and 0.7 can be
  told apart from the result. A threshold needs a larger pair set (more objects than the 7 that gave
  valid pairs) and, for embedded and floating, a critic that sees the violation at all.

**Consequences.**
- S3-R8 stays open (P1) until the owner accepts or replaces this ADR. No gate, threshold or code
  changes with it.
- The plausibility claim of the product (PRD: the critic scores edits) has no supporting result on
  the room for embedded and floating edits. This is an input to the owner's choice of what follows S3.

## ADR-035 — Blocked motion (S2): the head is neither kept nor retired; step 2 stays open (proposed, 2026-11-18)

**Context.** S2 asks whether the predictor's blocked-step head earns its place in closed-loop planning
(FR-C5). The S2 §6.6 rule, as amended on 2026-11-17, decides on evaluation episodes with a configuration
frozen beforehand: keep the head if its counterfactual probe is accurate and the `head` arm is no worse
than `nohead`; retire it if the frozen candidate arm meets the outcome limits and is no worse than `head`;
otherwise the step stays open. This ADR is the controller's record of that decision under the owner's
delegation of 2026-11-16. It is proposed and open to veto.

**Evidence (room, 2026-11-18).** Kernel `shengruan/world2-blocked-motion-mipnerf360-room-s2-eval`
version 1 (code at `6ff5cc5`, `world2-src` v64), predictor from
`shengruan/world2-jepa-train-mipnerf360-room-clean-20261109` version 1. Frozen profile
`configs/validation/blocked-motion-eval.yaml`, sha256
`96477dd2423b2d05b6022ef314bbe0c60ce8ad3fbfa3008167963b5c99c73e3d`, committed before the launch; the
kernel and the decision file record the same hash (S2-A5). The decision
file is `out/s2/world2-blocked-motion-mipnerf360-room-s2-eval-v1-decision/blocked-decision.json`, written
by `python -m world2.eval.blocked_motion decide` after it checked the pulled files against
`artifact_hashes.json` and recomputed the arm table and the probe from `trace.npz` (S2-A7).

| Quantity | `head` | `nohead` (retire candidate) | Limit |
|---|---|---|---|
| Goals reached of 80 | 79 | 78 | retire: rate ≥ 0.90 and ≥ executed A* (73) |
| Mean final drift | 0.0831 m | 0.0782 m | retire: ≤ 0.15 m |

Paired difference `nohead` − `head` on the 80 goals (goal-cluster bootstrap, 2,000 replicates, seed 0):
success −1 (95 % interval −4 to 2); drift −0.0049 m (−0.0234 to 0.0141).

| Probe of the head (label: majority-blocked, threshold 0.5) | Positives | Goals | Precision | Recall | AUROC |
|---|---|---|---|---|---|
| Pooled (27,090 pairs) | 883 | 15 | 0.0851 | 0.2741 | 0.6625 |
| Forward | 646 | 12 | 0.0851 | 0.3746 | 0.7776 |
| Reverse | 237 | 9 | undefined | 0.0 | 0.6347 |
| Turn | 0 | 0 | undefined | undefined | undefined |

The keep limits are recall ≥ 0.80 at precision ≥ 0.80 and reverse recall ≥ 0.60, all `[estimate]`.

**Decision (proposed).**
- The exit is `open`. The head is not kept: its probe is far below the keep limits, and on reverse actions
  it flags no blocked step at all. The head is not retired: the candidate `nohead` meets the outcome limits
  (78 of 80, above executed A*, drift 0.078 m) but reaches one goal fewer than `head`, and the rule retires
  the head only when the candidate is not worse.
- No default changes. `configs/jepa_plan_eval.yaml` keeps `blocked_correction: head` and
  `cem.blocked_weight: 2.0`; `backoff_speed` stays −0.5 (fix D did not fire on tuning). No threshold and no
  gate wording changes.
- `M4.blocked_motion` stays `binding: false`. The decision file records `closed: null`, so the gate reads
  `pending` (logged). It is `null` and not `false` because the rule reads a class with an undefined metric
  as pending: the head predicted no blocked reverse step, so reverse precision is undefined, although the
  reverse support minima are met (237 positives from 9 goals; minima 30 and 5). The rule is applied as
  frozen; it is not changed after the result.
- No further S2 run is made. Fix C (retraining the head) did not qualify on tuning, and the plan has no run
  after the evaluation.

**Reading of the result.**
- Both arms beat executed A* (79 and 78 against 73 of 80), with and without the head. The one-goal
  difference between them is inside its interval (−4 to 2): this run does not show that the head helps, and
  it does not show that it can be removed without loss.
- The head is a poor detector of blocked moves in closed loop (pooled precision 0.085, recall 0.274), in
  contrast to its offline AUROC of 0.9614, which stays a logged value (`M4.blocked_auroc`).

**Budget.** S2 used 2.2444 session wall hours of the 4.0 h ceiling (tuning 0.8217, evaluation 1.4228);
1.7556 h are unspent. On two T4s this is 4.4889 allocated GPU hours. S2-A9 holds if the ceiling is read in
session wall hours, as the plan does, and does not hold if it is read in allocated hours; the unit is the
owner's to confirm.

**Consequences.**
- Step 2 stays open on blocked motion. Steps 3 and 5 do not depend on it; step 4 inherits the limit
  (S2 §6.6). S2-A8 is met only in part: this ADR records the decision with its numbers and the config and
  docs match it, but the acceptance report shows neither a pass nor a retired head.
- For the owner: accept or veto this ADR; confirm the unit of the ceiling; accept or change the §6.6
  amendment of 2026-11-17, including whether an undefined precision at met support should read `measured`
  (the exit would still be `open`, with `closed: false` and the gate a logged fail; `decide` can be re-run
  on the same pull at no GPU cost).
- Paths out of `open`, each a new plan and the owner's choice: a larger evaluation set to resolve the
  one-goal difference; a change of the retire condition from "not worse" to a paired interval; or a fix to
  the head (fix C, or more reverse-action training data) followed by a new evaluation.

## ADR-032 — Viewer bundle format `world2.viewer-bundle/1`, track matching by accepted hashes with named legacy forms, and the label overlay (proposed, 2026-11-16)

**Context.** S5 §5.1 sketched a bundle layout and a rule that refuses a rollout whose
`meta.program_sha` differs from the program's hash. Building the exporter (S5 build slice 1)
showed three gaps. The sketch did not say what makes two bundles the same, so a bundle could not
be cited. Rollouts recorded before ADR-015 hash a program whose objects had no `cls_source` /
`cls_confidence`; the current model fills those keys, so the plain rule would refuse rollouts
that were recorded in exactly this world. The CLIP names of the name_objects stage live in a
second program whose hash differs from the proxy's, so the names and the tracks could not both
attach. The exporter also needed a rule for where it may write, so it can never overwrite an
input, an artifact, `data/` or a tracked file.

**Decision.**
- **Format.** A bundle is one folder: `bundle.json`, `program.json` (byte copy of the proxy
  program), `labels.json` (only when the overlay applies), `pieces/background.ply` and
  `pieces/obj_<id>.ply` (3DGS binary `.ply`; objects in their own frame), `tracks/<name>.json`
  (`world2.viewer-track/1`, an exact float64 copy of the float32 rollout), `media/<name>.mp4`
  (optional) and, unless `--data-only`, the built viewer. `bundle.json` lists every data file with
  its sha256 in `files` and every viewer file in `viewer.files`, and holds no timestamp and no
  absolute path. The **bundle hash** is `sha256` of `bundle.json`; it is written last, after the
  folder is assembled beside the destination and renamed into place.
- **Matching.** A rollout attaches when its recorded `program_sha` equals one accepted hash of the
  proxy program: `current` (`SceneProgram.sha()`) first, then each named **legacy hash form**
  whose object defaults hold. The one form today is `pre-adr015`: drop `cls_source` and
  `cls_confidence` from every object, accepted only when every object holds `cls_source: "prior"`
  and `cls_confidence: null`. Each track records the hash it carried and the form that matched.
  A rollout with no match or no `program_sha` refuses the whole export before any write; the
  message names the rollout, the recorded hash and every accepted hash with its form. A new
  legacy form is added only by name, with its defaults, in `world2.viewer.programs.LEGACY_FORMS`.
- **Label overlay.** The name_objects program supplies `name`, `cls`, `cls_source` and
  `cls_confidence` only when it equals the proxy program after those four object fields are
  removed. Then `labels_status` is `applied` and `labels.json` carries the names; otherwise it is
  `refused: <first differing path>`, the proxy names stay and the export still succeeds. Tracks
  always match the proxy program.
- **Output guard.** The exporter refuses a destination that is, contains or lies inside a folder
  it reads, the workspace `artifacts/`, an input root (and the folder of a root named
  `artifacts`), or a `data/` folder; inside a git repository the destination must be ignored by
  git, and any git failure refuses. `--force` replaces only an empty folder or a bundle.

**Alternatives.** Re-hashing every rollout against the program at export time (rejected: it
would hide a real mismatch). Rewriting old rollouts' `meta.json` (rejected: upstream artifacts
are read only). Accepting any hash that matches after dropping arbitrary keys (rejected: it would
attach a rollout to a world that differs in a field the drop hides). Exporting the name_objects
program as the bundle program (rejected: the tracks would no longer match it).

**Consequences.**
- S5 §5.1 is amended to this layout, `docs/01-architecture.md` gains §6.6 and the glossary the
  terms "Bundle hash", "Legacy hash form" and "Label overlay".
- The exporter, its CLI (`world2 viewer export`, hidden `world2 viewer synth-workspace`) and CPU
  tests land in build slice 1; edited-world bundles (`EditSource`) arrive with a later slice.
- Proposed: the owner may still change the format before v1.0; a change bumps the schema name.

## ADR-033 — Browser splat library: Spark (proposed, 2026-11-17)

**Context.** S5 needs one WebGL Gaussian-splat library for the browser viewer: it must draw the
room bundle (600,000 Gaussians) and SimRoom, move one object piece every frame, blend Gaussians of
different pieces in one depth order, draw in a headless browser for the CI e2e, work offline under
the ruling-17 CSP, and come under a licence that permits private use. Three candidates were
measured with a throwaway harness (`viewer/bakeoff/`, git-ignored, not committed) on the
`world2.viewer-bundle/1` pieces: Spark (`@sparkjsdev/spark` 2.4.0, MIT, released 2026-10-20),
GaussianSplats3D (`@mkkellogg/gaussian-splats-3d` 0.4.7, MIT, last release 2025-01-25) and
PlayCanvas (`playcanvas` 2.23.3, MIT, released 2026-10-15). Each run was a 10 s orbit at
1280×720 in headed Chromium 156 (Playwright 1.64.1), paced by vsync. The candidates were
interleaved, three repetitions per cell. "move 7" also rewrites the matrix of piece 7 every frame
(room `object_7`, 6,457 Gaussians; SimRoom `trash_bin_7`).

| Candidate | Scene | Path | Runs ok | Median fps | Slowest 1 % fps | First frame (ms) | Load (1 min) |
|---|---|---|---|---|---|---|---|
| Spark | SimRoom | orbit | 3/3 | 59.9 | 53.8 | 248 | 6.2–26.1 |
| Spark | SimRoom | move 7 | 3/3 | 59.9 | 53.5 | 231 | 6.8–23.9 |
| Spark | room | orbit | 3/3 | 59.9 | 53.5 | 417 | 12.4–31.2 |
| Spark | room | move 7 | 3/3 | 59.9 | 53.8 | 388 | 5.3–11.0 |
| GaussianSplats3D | SimRoom | orbit | 3/3 | 59.9 | 53.8 | 271 | 6.4–24.9 |
| GaussianSplats3D | SimRoom | move 7 | 3/3 | 59.9 | 53.5 | 340 | 13.2–24.3 |
| GaussianSplats3D | room | orbit | 0/3 | — | — | — (loader `RangeError`) | — |
| GaussianSplats3D | room | move 7 | 0/3 | — | — | — (loader `RangeError`) | — |
| PlayCanvas | SimRoom | orbit | 3/3 | 59.9 | 53.5 | 188 | 6.4–25.4 |
| PlayCanvas | SimRoom | move 7 | 3/3 | 59.9 | 53.8 | 232 | 13.7–28.1 |
| PlayCanvas | room | orbit | 3/3 | 59.9 | 53.5 | 502 | 5.6–12.0 |
| PlayCanvas | room | move 7 | 3/3 | 59.9 | 53.8 | 538 | 6.5–10.0 |

*The figures compare the candidates; they do not measure the reference device. They are medians
of three runs on a shared development Mac (Apple silicon, 60 Hz display) under other people's
load, with a 1-minute load average of 5.3–31.2 across runs (often above 8). Every candidate that
drew held the 60 Hz vsync cap, so fps does not separate them; first-frame times move with load
by up to ±30 % [estimate].*

| Check | Spark | GaussianSplats3D | PlayCanvas |
|---|---|---|---|
| Blending across pieces (three overlapping α = 0.5 pieces, expected centre colour (128, 64, 32)) | correct: (128, 64, 32), still and moving | fails: (86, 0, 44), middle piece missing, clipped diagonally | correct: (128, 64, 32), still and moving |
| Headless draw (SwiftShader) | yes, 3.2 s (load ≈ 21) | partial, 2.8 s, 66 % of frame drawn (load ≈ 21) | yes, 1.8 s (load ≈ 20) |
| Room bundle (600,000 Gaussians) | loads | does not load (`RangeError: offset is out of bounds`) | loads |
| Licence / last release | MIT / 2026-10-20 | MIT / 2025-01-25 | MIT / 2026-10-15 |
| Offline under the ruling-17 CSP | yes (0 external requests, 0 violations) | yes | yes |
| Shares the three.js scene graph | yes | yes | no (own engine) |

**Decision.** The viewer renders with **Spark** (`@sparkjsdev/spark`, pinned exactly at 2.4.0,
with `three` 0.187.0). The viewer reaches it only through `viewer/src/render/backend.ts`
(`loadPiece`, `setPieceMatrix`, `render`, `gaussianCount`), and `viewer/src/render/spark.ts` is the
only file that imports it. One `SparkRenderer` in the scene sorts all pieces together. Pieces are
`SplatMesh` children of the z-up root with `matrixAutoUpdate = false`. Before each draw the adapter
disables `updateProjectionMatrix` on the camera, so the off-centre OpenCV projection set by
`applyOpenCvCamera` is never overwritten. The CSP is unchanged.

**Alternatives.**
- **PlayCanvas** (runner-up): correct and fast to a first frame, but it is a second engine with
  its own scene graph. The camera and projection would need a bridge through a private field
  (`_projMatDirty`), and it renders only on demand.
- **GaussianSplats3D**: rejected. It cannot load the room bundle, fails the blending test across
  pieces and has had no release since January 2025.

**Consequences.**
- `viewer/package.json` pins `@sparkjsdev/spark` 2.4.0 and `@playwright/test` 1.64.1 (dev);
  packages install with `--ignore-scripts`, and `npm audit` reports 0 vulnerabilities.
- The fps comparison is not a performance claim. Any S5 frame-rate criterion is measured separately on
  the reference device.
- Swapping the library means rewriting one adapter file against `RenderBackend` and rerunning
  this bake-off.
- Proposed: the owner may overrule it before v1.0.

> Note 2026-11-17 (S5 final review): two runner-up claims above were not measured in the bake-off and are
> `[verify]`: that PlayCanvas "renders only on demand" and that its camera would need a bridge through
> `_projMatDirty`. The `.ply` criterion of S5 §5.2 is met from the evidence above: every candidate was run on
> the bundle's plain 3DGS `.ply` pieces; Spark and PlayCanvas loaded both bundles, and GaussianSplats3D failed
> on the room (`RangeError`). This note adds no decision; the ADR stays proposed.

> Note 2026-12-12 (the runner-up's two `[verify]` claims): both are measured, and neither holds as written.
> Measured on SimRoom only (the viewer's test workspace: 9 pieces, 4118 splats), with PlayCanvas 2.23.3 (the
> bake-off's pin) in headless Chrome for Testing 153 on two WebGL2 paths, ANGLE on Metal (an Apple M1 Pro GPU) and
> SwiftShader (software), on the tree of `2b3de20`; no Kaggle run, nothing under `viewer/` changed. The harness
> (`harness/run.mjs`), the raw counts and `results/summary.json`, made from them by `harness/summarize.py`, are in the
> git-ignored ledger folder `.superpowers/sdd/2026-12-11-adr-048-rulings/a9-viewer-bench/`. The text above is
> unchanged.
>
> **PlayCanvas renders every frame by default; on demand is opt-in.** `app.autoRender` reads `true` after
> construction, as its docs say. Over 5 s windows (5 reps per condition, the order rotated), on Metal: with the
> default, 300 to 301 renders per window idle and the same while orbiting, one per page frame and one draw call
> each; with `autoRender = false`, 0 renders idle and 0 while the camera moved 300 times; with `autoRender = false`
> and the documented `renderNextFrame` set on each move, 299 to 301. SwiftShader gives the same pattern (one render
> per page frame, or none) at 65 to 90 page frames per window when it renders every frame, against 296 to 301 when it
> does not; these are counts, not a performance result. The engine ticks on every page frame in each mode. So "renders
> only on demand" describes a mode an app chooses, and the bake-off's own harness chose it: it sets
> `autoRender = false` and drives the internal `app.tick` (inferred, from reading its source).
>
> **The camera needs an adapter, and the adapter needs no private field.** The viewer's three.js camera, posed by its
> own contract (`fitCameraToView`, `applyOpenCvCamera`), was copied to a PlayCanvas camera entity on each frame: the
> pose from `matrixWorld` (position and rotation, no axis change), the projection either whole through the public
> `CameraComponent.calculateProjection` or as the public `fov`, `aspectRatio` (manual mode), `projectionOffset`,
> `nearClip` and `farClip`. PlayCanvas rendered a one-Gaussian marker at each box corner, and the marker's centroid
> was compared with the contract's projection under the viewer's corner rule (every corner within 2 px on five
> frames; the `offset-5cm` fault must exceed 2 px). On the 156 corners of SimRoom rollout `r00000` (frames 0, 1, 3, 5
> and 7), centred and with the principal point moved by 20 and −12 canvas px, all three bridges pass with the same
> centroids: largest error 0.0085 px on Metal and 0.0153 px on SwiftShader. The bake-off's bridge, the callback plus
> `_projMatDirty`, gives the same pixels as the callback alone. The `offset-5cm` fault fails at 7.896 px on Metal and
> 7.895 px on SwiftShader (the contract's own projection: 7.895 px; S5-A9 recorded 7.89 px). Dropping the offset
> fails on every corner at 9.33 px on average, the moved 20 and −12 px divided by the fit's scale of 2.5. Apart from
> the first corner of each pass, whose first render drew nothing, the first render after each move was already in
> place, so no frame lags. The adapter file holds four bridges (two of them the faults' controls) in 40 lines of code;
> the callback bridge is 8 statements. Inferred, from the 2.23.3 source: the renderer and the frustum update call
> `calculateProjection` on the camera's own projection matrix at every render, so the private flag only makes the
> engine rebuild a matrix that the callback then overwrites.
>
> Not checked: a full PlayCanvas `RenderBackend` with moving pieces; the viewer's three.js overlays (boxes, names,
> grid), which PlayCanvas does not draw and from which the viewer's e2e corner check reads, so a PlayCanvas viewer
> would need another path for them; the room bundle, WebGPU, a headed browser and the reference device; a canvas
> resize under the callback; Spark's own behaviour on either point. The bake-off ran headed Chromium 156; this check
> ran Chrome 153, because the browser build that Playwright 1.64.1 expects is not installed and none was downloaded.
> The S5 plan names PlayCanvas 2.24.1, the bake-off and this check 2.23.3. The two `[verify]` marks of the note of
> 2026-11-17 are settled by this one. This note adds no decision; the choice of Spark is not touched, and the ADR
> stays proposed.

> Note 2026-12-12 (accepted): the owner accepted this ADR (ADR-049): "accept Spark for ADR-033". The text above is
> unchanged and its heading stays `proposed` as written. "Proposed: the owner may overrule it before v1.0" held
> until this date. The two runner-up claims under Alternatives are read with the note above, which corrects them.
> S5 is not accepted and ADR-032 stays proposed.

## ADR-036 — `main` merged into `int/v1.0` with the v1.0 tree kept; Part H is not carried (proposed, 2026-11-23)

**Context.** Two lines grew from the same base, `9b7b603` (the session log's Part G commit, 2026-11-09):

- `main` (`07bb421`) is 37 commits past the base. 32 of them are "Part H", committed on 2026-11-09 (`362ef3c` …
  `a76ac0d`). Then came the shared capture registry (`97ca03b`, `cb87f21`; PR #1, merge `883003f`, 2026-11-13)
  and `.github/CODEOWNERS` (`38c7e2b`; PR #2, merge `07bb421`, 2026-11-13). Part H reached `main` without a pull
  request: PR #1 lists only the two registry commits.
- `int/v1.0` (`1ffc050`, 2026-11-18) is 120 commits past the base, from `e1f80ee` (2026-11-16) on: the
  validation-first line (S1 audited baseline, then S2, S3 and S5). It never held Part H. `e1f80ee` committed the
  capture registry again; its five files are byte-identical on both lines, and ADR-020 reads the same on both.

`int/v1.0` was pushed on 2026-11-18 and opened as PR #3 against `main`. The PR conflicts with `main` in 21 files
(`CLAUDE.md`, `README.md`, `docs/01`–`docs/04`, `docs/runbooks/kaggle-run.md`, four files under `docs/results/`,
`memory/DECISIONS.md`, `configs/jepa_plan_eval.yaml`, `configs/name_objects.yaml`, six source files and
`tests/test_jepa.py`), so it cannot be merged and its CI run does not start.

Why the v1.0 line began at Part G, as far as the records say: the first session-log entry of 2026-11-09
("Validation-first implementation, preparatory changes") records source changes with "no commits, pushes, GPU
jobs or deployments performed in this session"; the second ("Contributor guide for Codex checkout") names as its
next step "Define the new approach before implementation"; `docs/runbooks/validation-first.md` gives the source
of the prepared clean room experiment as `9b7b603…+worktree.754ab8c5d3ed0519`, the working source on the base
with uncommitted changes. None of the three mentions Part H or says why it was not taken in.

**Decision (proposed).**
- Part H is not carried into the v1.0 line. Merge `f850d03` (parents `1ffc050`, then `07bb421`) keeps the tree
  of `1ffc050` and adds two self-contained records of `main` (below). `main` becomes an ancestor of `int/v1.0`, so
  a merge of PR #3 has no conflicts.
- This is the orchestrating session's ruling of 2026-11-23, taken because the owner's answer could not be
  collected. It takes effect on `main` only if the owner merges PR #3; not merging overturns it.

**What is carried.**
- `.github/CODEOWNERS`, byte for byte as on `main` (PR #2).
- The session-log entry "2026-11-09 (Part H)", word for word, between the second 2026-11-09 entry and the Part G
  entry, with a dated note under its heading that its code, kernels and pages are not in this tree.

**What is not carried.** Main's commits from `git log 9b7b603..07bb421`. The third column names what this tree
holds for the same question, as read in this tree, or `none`; where both lines hold an answer, both exist and this
ADR does not rank them.

| Group | Commits on `main` | Counterpart in this tree |
|---|---|---|
| 1. Plan evaluation over `seeds` with Wilson 95 % intervals and per-seed rows; (protocol, seed) jobs sharded over the GPUs; top-up seeding from a mounted earlier run; stop between goals when the budget is spent; the critic on held-out rollouts; blocked-head diagnostics and the transition metric; their report rows; main's plan-eval defaults (`n_gpus: auto`, `cem.blocked_weight: 0.0`, `blocked_head_rule: false`) | `573daaa`, `0e7f2ea`, `750e2f9` | One `seed` (default 0) with `n_goals: 20` and three `protocol_ablations` (`configs/jepa_plan_eval.yaml`); an ablation is skipped when the budget is spent (`src/world2/stages.py`); the critic scores recorded validation trajectories only (ADR-018); S2's `blocked_motion` evaluation reports goal-cluster bootstrap intervals (ADR-035). Defaults: `blocked_correction: head`, `cem.blocked_weight: 2.0` |
| 2. `jepa_train` names its held-out rollouts in metrics and checkpoint and asserts that the rollout split leaks no training window | `362ef3c` | `split_provenance` (`src/world2/jepa/splits.py`) records `train_rollouts`, `val_rollouts`, `overlap_rollouts` and `data_sha256` in checkpoint and metrics (ADR-016); the plan eval reports `independence_verified` (`src/world2/stages.py`) |
| 3. Naming: size prior (`SIZE_PRIORS`, `size_prior`), minimum real-segment views (`min_views`), crop modes (`mask_only: false \| true \| both`), the garden override `mask_only: both` (`configs/scene/mipnerf360_garden.yaml`), the name_objects rounds | `5342e33`, `36bf92a`, `31af190`, `573daaa`; renders in group 5 | Crops with `background: original \| mean` (ADR-017; `configs/name_objects.yaml`, default `original`); no size prior and no minimum views. The room evidence map reads the Kaggle output `name_objects` v7 (`configs/evidence/mipnerf360_room.yaml`), which the Part H entry of the session log lists as a Part H round ("v7 (committed config)"); `docs/results/mipnerf360_room.md` shows it as "size prior on, min views 2" |
| 4. Main's text inside existing ADRs: ADR-012 garden outcome; ADR-013 verdict and closed-loop reading on the blocked head; ADR-014 outcome over three seeds; ADR-015 naming outcome | `f4afb1b`; `26ae23f`, `b933934`; `0398844`; `7ac8efa` | ADR-012 … ADR-015 read as at the base. On the blocked head, ADR-035 (proposed) records S2's decision by another method: exit `open`, `blocked_correction: head` and `cem.blocked_weight: 2.0` kept; main's ADR-013 verdict takes the head out of the dead-reckoning rule and the CEM cost |
| 5. Kernel renders under `kaggle/kernels/`: new `world2-eval-mipnerf360-garden-final2`, `world2-eval-mipnerf360-room-final2`, `world2-jepa-plan-eval-mipnerf360-garden-v9`, `world2-jepa-plan-eval-mipnerf360-room-v10`, `world2-jepa-plan-eval-mipnerf360-room-v10b`, `world2-jepa-train-mipnerf360-room-v10`, `world2-name-objects-mipnerf360-garden-nomask`, `world2-name-objects-mipnerf360-room-nomask`; changed `world2-name-objects-mipnerf360-garden`, `world2-name-objects-mipnerf360-room`, `world2-refiner-train-mipnerf360-garden`, `world2-refiner-eval-mipnerf360-garden` | `573daaa`, `3e7835e`, `cefa2cf`, `4c3b4b8`, `aaf5623`, `50f458c`, `403d3a6`, `8bd8ffd`, `8fc90e3`, `8d719dc`, `946518f` | None for the eight new directories. The four changed directories stay at their render of the base. The evidence maps of this tree read the eval kernels `world2-eval-mipnerf360-room-clean` (`configs/evidence/mipnerf360_room.yaml`) and `world2-eval-mipnerf360-garden-final` (`configs/evidence/mipnerf360_garden.yaml`). |
| 6. Result pages and json of the `eval -final2` runs for room and garden, the Part H paragraphs of `docs/results/README.md`, the naming v7 sheets and the garden refiner grids (images) | `ef4a72d`, `403d3a6`, `c4dfc40`, `7f781f6`, `a76ac0d` | Room page from `world2-eval-mipnerf360-room-clean` v3 plus the S3 `edit` stage (`configs/evidence/mipnerf360_room.yaml`); garden page from `world2-eval-mipnerf360-garden-final` v1 (`configs/evidence/mipnerf360_garden.yaml`). The two room pages come from different predictor and plan-eval runs (`main`: `jepa_train -v10`, `jepa_plan_eval -v10b`, per the Part H entry; this tree: `jepa_train -clean-20261109`, `jepa_plan_eval -clean-1111`) |
| 7. Garden refiner train + eval (M5 on the second scene): kernels, grids, docs rows and page | `573daaa`, `aaf5623`, `8615b94`, `403d3a6`, `f4afb1b`, `7f781f6`, `c4dfc40` | None. The garden evidence map declares no refiner stage, so `docs/results/mipnerf360_garden.acceptance.json` reads `M5.lpips`, `M5.probe_memory` and `M5.probe_step_time` `not in scope`; the garden refiner kernel directories exist here at their render of the base |
| 8. Part H rows and text in `docs/02`, `docs/03`, `docs/04`, `docs/runbooks/kaggle-run.md` and `README.md`; the Part H tests in `tests/test_jepa.py`, `tests/test_naming.py` and `tests/test_stages_and_kaggle.py` | docs: `84ad8e6`, `8615b94`, `50f458c`, `75cb61f`, `f4afb1b`, `8bd8ffd`, `8fc90e3`, `da892af`, `5c170c1`, `d16c339`, `a76ac0d`; tests: `362ef3c`, `573daaa`, `750e2f9`, `5342e33`, `0e7f2ea` | The same files hold the v1.0 line's own text and tests (S1, S2, S3 and S5; the gate register `configs/gates.yaml` and the acceptance reports in `docs/03` and `README.md`). `CLAUDE.md` and `docs/01` hold no Part H text on `main`: they changed there only in `97ca03b` (registry), whose lines are already in this tree except the `Last updated` date of `docs/01` |

**Candidates for a later port** (each its own task with review; no promise):
- Garden refiner evidence: no code; declare the refiner stages in `configs/evidence/mipnerf360_garden.yaml`, take
  the pulled garden `refiner_train` / `refiner_eval` outputs into a garden report, then regenerate the page, the
  acceptance report and the goldens.
- Seeded plan evaluation with Wilson intervals: port `573daaa`, `0e7f2ea` and `750e2f9` with their tests onto the
  S2 planner (`blocked_correction`, the budget stop), settle the conflicting defaults against ADR-035, and run it
  on a GPU before any number enters an evidence file.
- Naming crop modes and size prior: port `SIZE_PRIORS`, `min_views` and `mask_only` (`5342e33`, `36bf92a`,
  `31af190`, part of `573daaa`) beside ADR-017's `background` option, with tests, configs and the garden
  override; a CPU re-run and a spot check before any evidence changes.

**Consequences.**
- After a merge of PR #3 the tip of `main` no longer holds the Part H code, configs, kernel renders, pages or ADR
  text. They stay in history: `07bb421`, `883003f` and the branch `feat/shared-capture-registry`.
- Kaggle kernels and their outputs are untouched.
- No gate, threshold, default or evidence file of the v1.0 line changes.
- The room evidence already reads one Part H output, `name_objects` v7 (group 3). The naming code that made it
  (size prior, minimum views) is not in this tree, so a re-run of `name_objects` from this tree would not use
  those settings. This ADR does not change that evidence.
- To undo: decline the merge of PR #3, or port a group as its own reviewed task (candidates above).
- For the owner: accept or veto this ADR.

## ADR-037 — ADR-036 is accepted: the owner merged PR #3; v1.0 without S4 is on `main` (accepted, 2026-11-23)

**Context.** The description of PR #3 (`int/v1.0` into `main`) said, under "Before merging": "**ADR-036** is
`proposed`: merging this PR is the owner's acceptance of leaving Part H out of the tree." and "ADR-029 … 033 and
ADR-035 are `proposed`; no spec is accepted by this PR." The owner merged PR #3 on 2026-11-23 at 03:17:56 UTC with
that text in place. The merge commit is `173bfb5`, with parents `07bb421` (the previous `main`) and `b171c28` (the
reviewed head of `int/v1.0`); its tree is identical to the tree of `b171c28` (`git diff --quiet b171c28 173bfb5`
exits 0).

**Decision.** The merge is recorded as the owner's acceptance of ADR-036 and of nothing else. Part H is not in the
tree of `main`; it stays in the history of `main` (`07bb421`, `883003f`, `feat/shared-capture-registry`). The three
port candidates of ADR-036 stay candidates; none is scheduled. ADR-036's own text and heading are not edited: this
ADR is the record of its acceptance.

**Consequences.**
- Not accepted by the merge: ADR-029 … 033 and ADR-035 stay `proposed`, no spec is accepted, and ADR-021 and
  ADR-022 stay `proposed`.
- `main` holds S1, S2, S3 and S5 (the v1.0 line without S4). S4 (phone capture) is not on `main`: its Tasks 5–6
  wait on the owner's drive and clip, in `.worktrees/s4-phone-capture`.
- To undo: port a Part H group as its own reviewed task, as ADR-036 says; a revert of the merge is the owner's
  act.

## ADR-038 — `make check-fast` is the edit loop and carries the 2-minute limit of NFR-2; `make check` stays the full suite (proposed, 2026-11-23)

**Context.** PRD NFR-2 says `make check` runs in under 2 minutes. INT-1 measured it on the merged tree (`1699afc`,
clean, Darwin/arm64, 8 cores, 2026-11-23): five runs, each `986 passed, 1 deselected`, exit 0. `make check` took
1283 s, 745 s and 430 s (median 745 s); pytest inside the five runs took 375.75 s, 529.06 s, 425.49 s, 468.50 s and
404.11 s (median 425 s). The machine was not idle: the load average rose from 3.0 to 104 during the runs because
of other work. No idle-machine figure exists. The best pytest time, 376 s at load 3 to 7, is 3.1 times the limit; a
gap of 3 times is not a matter of machine load. Earlier on record: S3's branch alone, 705 tests, 124 s on an idle
machine (session log, 2026-11-17/18); the suite has grown to 986 tests. Durations of the 404.11 s run: 57 tests take
1 s or more (355.8 s together), the other 929 about 48 s; `tests/test_blocked_motion_stage.py` alone takes 181.2 s
(one fixture setup 116 s). The gate `M0.check_green` reads "`make check` green locally and on CI (3.11 + 3.13)"
(`configs/gates.yaml`); CI runs `make lint`, `make typecheck`, `make test` and `make e2e-cpu`; S2's value goldens
compare on Darwin/arm64 only, so the local full run is the only place they are compared.

**Decision (proposed).** `make check-fast` is `lint`, `typecheck`, `test-fast` (`pytest -m "not gpu and not slow"`)
and `docs-check`. NFR-2's limit of 2 minutes applies to it. `make check`, `make test`, `make check-record` and CI
stay the full CPU suite. A test carries `@pytest.mark.slow` when its call takes 1 s or more, or when it uses a
fixture whose setup takes 1 s or more (every user of such a fixture is marked, because the cost lands on whichever
test runs first); no test body, assertion, fixture, timeout or `addopts` changed. Measured on the tree of commit
`d85f87e` (marks and targets; the docs commit changes no code), 2026-11-23, load average 8 to 16 (not idle): 848
tests in the fast tier, 141 slow, 989 run by `make check` (986 plus 3 new tests; 990 collected with the GPU test);
`make check-fast` took 46 s, 42 s and 43 s wall (pytest 41.71 s, 39.18 s, 39.99 s), and 44 s with `node`, `npm`
and `npx` absent from `PATH`. The command-line `-m` replaces the `-m 'not gpu'` of `addopts`, so the expression
names `gpu` itself; the GPU test stays deselected.

**Alternatives.**
- (a) Make `make check` the fast tier and add `make check-full`. The text of the accepted gate `M0.check_green`,
  `make check-record` and the Makefile tests would change meaning, and the Darwin-only value goldens would leave the
  default check.
- (b) Only speed up the costly fixtures. This cannot close a gap of 3 times; it may still be worth doing for
  `tests/test_blocked_motion_stage.py` (181 s) later.
- (c) Raise the limit of NFR-2 to the measured time. This gives up the fast edit loop.

**Consequences.**
- No gate, threshold, evidence file, register or CI file changes. The tier is a Makefile target and marks on tests.
- S5-A11's time limit is read against `make check-fast` if the owner accepts, and stays pending until then.
- Before a commit that is to be recorded or merged, `make check` (full) is still what counts. The fast tier does not
  run the slow tests, so a red slow test is seen only in `make check` or on CI; the S2 value goldens compare only
  in the local full run on Darwin/arm64 (they are slow-marked and skipped on Linux CI), so for
  them only `make check` on that platform sees red.
- Nothing enforces the 1 s rule or the 2-minute limit. Marks are set by hand from `--durations` runs, a new test is
  unmarked by default, and the fast tier can drift back over 2 minutes; `make check-fast` is to be re-timed when
  a spec is integrated.
- To undo: remove the two targets and the added marks; nothing else depends on them.

**For the owner.** Accept (NFR-2 reads `make check-fast`), choose alternative (a), or keep NFR-2 as written and treat
the suite's time as a defect to fix.

> Note 2026-12-07: accepted with corrections by ADR-040. The text above is unchanged. Two of its statements do
> not stand: alternative (b)'s "This cannot close a gap of 3 times", and the undo clause "nothing else depends
> on them". ADR-040 holds the corrected text and the measurements on the tree with S4 integrated.

## ADR-039 — S4 thresholds as measured on `living_room`, and the contracts S4 changed (proposed, 2026-12-04)

ADR-038 is reserved by the check-tier branch; it is not written here.

**Context.** Spec S4 ran once on the owner's own place, the scene `living_room`: the fourth recording, two
landscape phone clips of 2026-12-03, covered by the owner's statement of that day that nothing sensitive is in
view. The chain ran capture (on the development machine) and recon, proxy, name_objects, rollouts, reloc_real,
jepa_features, jepa_train, jepa_plan_eval and eval on the free T4 (2026-12-03 and 2026-12-04). The acceptance
report `docs/results/living_room.acceptance.json` (2026-12-04) reads `fail`: 16 pass, 1 fail, 6 pending,
1 exception, 9 not in scope. The S4 gates are logged, not binding (`configs/gates.yaml`, "logged until an ADR").
Every number below is read from the acceptance report, the results page `docs/results/living_room.md` or the
pulled stage files under `out/kaggle/living_room/` and `out/capture/living_room/`; the findings in full are in
`docs/runbooks/phone-capture.md` ("The chain on Kaggle") and `docs/03` §4.8.

**Decision (proposed).** One capture does not set a threshold. This ADR records the four S4 thresholds as measured
and recommends; the owner decides. No threshold, gate or default changes with it.

| Gate | Limit `[estimate]` | Measured | Result | Recommendation |
|---|---|---|---|---|
| `S4.registered_frac` | ≥ 0.9 | 0.9262 (565 of 610; 0.9362 and 0.9132 by clip) | pass | Keep logged at 0.9 until a second own place. The three earlier recordings failed it, each for a cause in the recording (runbook findings), so the limit did its job once. |
| `S4.real_reloc_position` | ≤ 0.1 m | 0.2242 m median, 40 held-out frames | **fail** | Keep logged; do not confirm as written. The rendered control, which puts the splat's own render at the reference in place of the photo, reads 0.2316 m and misses the same limit; the no-offset control stays at the reference (median 0 m, 95 % within one search step). So the limit as written measures the search from an offset start of 0.10–0.25 m, not the capture or the photos. The search ends closer to the COLMAP pose than it started in 15 of 40 frames (37.5 %) on the photos and in 13 of 40 (32.5 %) on the rendered control: the median distance is 0.1917 m at the start and 0.2242 m (photos) and 0.2316 m (control) at the end. A gate that reads the real arm against the rendered control, or a search that meets the limit on the control first, are the options; neither is chosen here. |
| `S4.real_reloc_rotation` | ≤ 5° | 3.299° median | pass | Keep logged (the rendered control reads 3.246°). |
| `S4.gpu_hours` | ≤ 6 | 2.254 (`gpu_hours.total`, the report's rule) | pass | Keep logged at 6. Beside it, not inside it: the two failed proxy sessions took 0.2872 h (435.1 s and 598.7 s of session time), and the Kaggle quota read 0.00 h used before the chain and 2.67 h after. |

`S4.scale_error` stays for v1.1 (it needs the stage `scale_check`, §6.6, which no scene has); it reads
`not in scope`.

**`M4.planning` on this place (binding; no threshold change proposed).** The gate fails: `success_rate` 0.0 is a
reading from zero episodes. The evaluation requested 20 goals and skipped all 20 in every arm, so no episode ran.
Measured in a local diagnosis (2026-12-04) on the proxy v3 program with the stage's settings: the coverage mask
blocks 63.6 % of the robot's 0.1 m grid, and at the stage's clearance (inflation 0.35 m) 0.72 m² of free floor is
left, in six pieces, the largest 0.9 by 1.0 m. Ruling of 2026-12-04: a measured result of this place; nothing is
tuned and nothing is re-run. Two open questions for the owner: (a) a proxy that leaves drivable floor in a
cluttered real room; (b) an evaluation that reports "not measurable" when no episode can be sampled, in place of
0.0. The M4 gates that pass on this place (`M4.latent_gain` 0.3798, `M4.pose_error` 0.06706 m,
`M4.critic_auroc` 0.8404, logged `M4.blocked_auroc` 0.9599) were measured on rollouts whose motion is confined to
those small pieces of floor (stopped fraction 0.4555, mean speed 0.137 m/s); they say less than the same gates
on the room.

**`M2.mjcf_settles` caveat.** The gate passes (`sim_sanity` deterministic, penetration 3.733e-05), but object 51
moves 1.489 m and object 25 moves 0.114 m during the settle check (`sim_sanity.moved`). The pass reads the
check's own criteria; a far move of one object is not one of them.

**Rulings of the S4 plan that changed a contract**, recorded here (plan
`docs/superpowers/plans/2026-11-16-s4-phone-capture.md`):
- 24: several clips of one place are one source (`capture.source.paths`), one shared stride, one camera, a
  per-clip registration report, and the warn-only pre-flight check `join`.
- 26: S4 adds its own five gates to the register, logged.
- 28: `private: true` is a top-level scene key; a private scene's page carries numbers only.
- 30: `S4.gpu_hours` is the sum of `metrics.seconds` ÷ 3600 over the manifests of the stages with an accelerator,
  `reloc_real` included; the last session of each stage only, not start-up, not a rerun, not Kaggle's quota.
- 31: the capture travels to Kaggle as its own private dataset (`world2-capture-<scene>`), without the clips.
- 32: `proxy.camera_height_clip` takes the metric scale from one clip's cameras; `living_room` leaves it unset,
  since every loop of the capture of record is at chest height.
- 34: real-photo re-localisation is the T4 stage `reloc_real`, with a finer second pass (0.1 m, 5°) on every arm.
- 39: pre-flight check `soft_run` (the longest soft stretch inside a clip); warns above 2.0 s `[estimate]`; no
  fail level.
- 40: the lens step stops the capture stage when `focal_aspect` (fy ÷ fx) lies more than 0.10 `[estimate]` from 1;
  a stage constant, not a gate. It came from the rehearsal on a registered flat clip, whose fit read fy 4.41
  times fx; the capture of record reads 0.9961.
- 41: pre-flight check `orientation` warns on a portrait clip; no number, no fail level.
- 42: the COLMAP mapper runs with `max_model_overlap` 100000 and `max_num_models` 6 `[estimate]`.

**Proxy contract changes of `docs/01` §6** (made on this branch after two failed proxy sessions):
- The floor fit has a thin-floor path for a floor seen thinly with floaters under it, fitted on the capture's
  sparse points when they exist, and records `diagnostics.floor_fit` (`7f95613`).
- `main_cluster` runs in bounded memory with the same result (`923195e`).
- The overlap rule of `settle_mobility`: a dynamic box that overlaps a neighbour by more than 3 cm on every axis
  is fixed whatever the two sizes; of two dynamic boxes that overlap, both are fixed (`4814eeb`). On a future
  proxy run of `mipnerf360_room`, object 11 becomes static; no stored evidence was re-run.

**Consequences.**
- Nothing is accepted by this ADR. The S4 gates stay logged and their limits stay `[estimate]`; `M4.planning`
  stays binding at ≥ 50 %, and `living_room` reads `fail` until the owner decides otherwise.
- For the owner: confirm, change or keep logged each of the four S4 thresholds; choose for
  `S4.real_reloc_position` between the forms named above or none; answer questions (a) and (b) on planning.
- A second own place (v1.1) is the next measurement of every limit above.
- To undo: reject this ADR; no file other than the documents changes with it.

> Note 2026-12-07: split and superseded. The text above is unchanged and stays `proposed` as written; it is no
> longer the place to decide from. Its observations are the accepted measurement record ADR-041. Its proposed
> decisions (the contracts S4 changed, GPU accounting, the floor fit, the overlap rule, the open threshold
> questions) are ADR-042, proposed. Its question (b) on planning is answered by ADR-043. One reading above does
> not stand: that the re-localisation limit measures the search "not the capture or the photos"; ADR-041 gives
> the corrected reading.

## ADR-040 — ADR-038 accepted with corrections: `make check-fast` carries the 2-minute limit of NFR-2; undo clause and alternative (b) corrected; tier re-profiled with S4 integrated (accepted, 2026-12-07)

**Context.** ADR-038 (proposed, 2026-11-23) made `make check-fast` the edit loop and moved NFR-2's limit of
2 minutes to it. The owner's instruction of 2026-12-07 accepts it with corrections. ADRs are append-only, so
ADR-038's text stays as written, with a note; this ADR is the acceptance, the corrected text and the measurements
on the tree with S4 integrated. That tree is the branch `int/s4-adr-038-039`: `chore/check-fast-tier` (`ee3e568`)
with `s4/phone-capture` (`57decc5`) merged in (`b02aec2`), then the evaluation fixes (`63f7704`, ADR-043). It is not
pushed and not merged into `main`.

**Decision.**
1. Accepted as ADR-038 states it: `make check-fast` is `lint`, `typecheck`, `test-fast`
   (`pytest -m "not gpu and not slow"`) and `docs-check`. It is the edit loop, and NFR-2's limit of 2 minutes
   applies to it.
2. `make check`, `make test`, `make check-record` and CI stay the full CPU suite. S2's value goldens compare on
   Darwin/arm64 only and are slow-marked, so the local `make check` on that platform stays the only place they
   are compared. The gate `M0.check_green` keeps its text and its meaning.
3. The mark rule is unchanged: a test carries `@pytest.mark.slow` when its call takes 1 s or more, or when it uses
   a fixture whose setup takes 1 s or more (every user of such a fixture). No test body, assertion, fixture,
   timeout or `addopts` changes with a mark.
4. When a spec is integrated, the fast tier is profiled (call time per test, setup time per fixture), the rule is
   applied, and `make check-fast` is timed again; the counts and times are recorded with the machine and its load.
5. Correction to alternative (b) of ADR-038. "This cannot close a gap of 3 times" is withdrawn: nothing measured
   supports it. ADR-038's own figures say the time sits in few places (57 of 986 tests took 355.8 s of a 404.11 s
   run; one fixture setup took 116 s), and no fixture was optimised and timed. Whether faster fixtures can bring
   the full suite under 2 minutes is not known. It stays an open option, and it is not ruled out by this ADR.
6. Correction to the undo clause of ADR-038. "Nothing else depends on them" is wrong. To undo the tier, all of
   the following change together:
   - `Makefile`: the targets `test-fast` and `check-fast` and their two names in `.PHONY`.
   - The marks added for the tier, and only those: the 59 `@pytest.mark.slow` lines added by `d85f87e`, and the
     81 added at the S4 integration (below). The marker `slow` and 71 marks are older than ADR-038 and stay.
     `tests/test_main_cluster.py` gained `import pytest` for its mark; the import goes with the mark.
   - The tests that depend on the targets: `test_check_fast_runs_the_fast_tier_and_no_record` in
     `tests/test_check_record.py` and `test_make_check_fast_needs_no_node` in `tests/viewer/test_viewer_make.py`.
   - The documents that name the tier: the `check-fast` lines of `README.md`, `AGENTS.md` and `CLAUDE.md` (the
     status paragraph and the command list), and the Makefile comment.
   - NFR-2 in `docs/05-prd.md` (§7) and the "CPU checks" row of its §9: the limit returns to `make check`, which
     does not meet it (pytest 376 s at best in ADR-038).
   - S5-A11 in `docs/specs/S5-browser-viewer.md` (status line and the row of §6.1): its time limit is read
     against `make check` again, and that half of the criterion reads not met.
   - A superseding ADR records the undo; this ADR and ADR-038 keep their text.

**How the rule was applied at the S4 integration (a reading under load, the orchestrator's, not the owner's).**
The machine was loaded during every profile (Darwin/arm64, 8 cores; 1-minute load average 14 to 18 during the
profiles, because of other work on the machine), and the same test's call time often changed by a factor of 2 or
more between profiles (one test: 0.23 s, 0.51 s and 3.84 s). Load adds time and never removes it, so the lowest time over the profiles is the nearest figure to the test's own cost. A test was
therefore marked when it met the rule in every profile taken while it was in the tier.
- First pass, on the merged tree: 43 marks on six test files that came with S4 (`tests/test_floor_thin.py` 3,
  `test_lens.py` 5, `test_metric_scale.py` 1, `test_multi_clip.py` 11, `test_portrait_frames.py` 1,
  `test_preflight.py` 22). The tests written with the evaluation fixes carry 25 marks by the same rule
  (`tests/test_planning_validity.py` 5, `tests/test_relocalize_real.py` 20; commit `63f7704`).
- Two profiles of the tier after that (1125 tests each; pytest 125.28 s and 123.75 s with the profiling plugin;
  load 14.2 → 16.5 and 14.0 → 17.2): 66 tests met the rule in the first, 26 in the second, 14 in both. The 14
  were marked with 13 marks (one is on a test with two parameter sets): `test_blocked_decision.py` 1,
  `test_blocked_probe.py` 3, `test_edit_cli.py` 1, `test_jepa.py` 2, `test_main_cluster.py` 1,
  `test_open_layout.py` 1 (it uses `capture_dir`, setup 3.36 s and 2.02 s), `test_planning_validity.py` 2 (they
  use `tiny`, setup 1.03 s and 1.16 s), `test_refiner.py` 1, `test_stages_and_kaggle.py` 1.
- A third profile, of the tier without those 14 (1111 tests; pytest 96.45 s with the plugin; load 14.1 → 18.4):
  18 tests met the rule; none of them met it in all three profiles.
- Not marked, and near the limit: 68 tests of the tier met the rule in one profile (54) or in two (14) of the
  three. 26 did so by their own call time (`test_blocked_probe.py` 5, `test_jepa.py` 5, `test_blocked_decision.py`
  4, `test_acceptance_report.py` 2, `test_sim_rollout_render.py` 2, and one each in `test_capture_no_torch.py`,
  `test_capture_registration.py`, `test_dense_alignment.py`, `test_edit_cli.py`, `test_edit_plan.py`,
  `test_edit_stage.py`, `test_floor_thin.py`, `test_open_layout.py`). 42 did so only through a fixture: the 41
  viewer tests that use `viewer_ws` (setup 1.21 s, 0.77 s and 0.36 s in the three profiles) and one user of
  `remote` in `test_blocked_decision.py` (2.01 s, 0.42 s, 0.73 s). A stricter reading (mark what met the rule in
  any profile) would take these 68 out of the edit loop; it was not taken, because one loaded reading of 1.21 s
  would then remove every viewer test from the loop. The owner may choose it.

**Measured (2026-12-07, tree of this commit, Darwin/arm64, 8 cores, machine not idle).**
- Tests: 1340 collected; 1 GPU test deselected; `make check` runs 1339; the fast tier runs 1111; 228 are slow.
  `@pytest.mark.slow` lines: 71 before ADR-038, 130 at `d85f87e` and at the merge `b02aec2`, 211 now.
- `make check-fast`, three runs in a row, each exit 0 and `1111 passed, 229 deselected`: 72 s, 40 s and 40 s wall
  (pytest 67.10 s, 36.83 s, 37.15 s). 1-minute load average before → after each run: 18.6 → 18.7, 18.7 → 13.1,
  13.1 → 10.6. With `node`, `npm` and `npx` absent from `PATH` (`uv` present): exit 0, 40 s wall, pytest 36.84 s,
  load 9.3 → 7.6. The limit of 120 s holds in all four runs. No idle-machine figure exists.
- ADR-038's figures for comparison (tree `d85f87e`, 2026-11-23, load 8 to 16): 848 tests in the tier, 46 s, 42 s
  and 43 s wall. The tier has 263 tests more and takes about the same time when the load is about the same; at a
  load of 18 it took 72 s.

**Alternatives.**
- (a) and (c) of ADR-038 stay rejected for the reasons given there.
- (b) of ADR-038, faster fixtures, is open (decision 5). It would be additional to the tier, not a replacement,
  unless a measurement shows the full suite under 2 minutes.
- Mark by the union of the profiles instead of their intersection: described above; open to the owner.
- Enforce the limit in CI or in a test: not done. A wall-time assertion fails on a loaded machine for reasons that
  are not the code's.

**Consequences.**
- NFR-2 reads `make check-fast` under 2 minutes (`docs/05-prd.md` §7 and §9). No gate, threshold, evidence file,
  register entry or CI file changes.
- S5-A11's time limit is read against `make check-fast`. The times above are from the integration branch, which
  is not on `main`, so the criterion's box stays open until the tier is merged and timed there. S5 is not
  accepted by this ADR.
- The fast tier does not run the slow tests. Before a commit is recorded or merged, `make check` (full) is what
  counts; a red slow test is seen only there or on CI, and the S2 value goldens only in the local full run on
  Darwin/arm64.
- Nothing enforces the 1 s rule or the 2-minute limit. Marks are set by hand from profiles, a new test is
  unmarked by default, and the tier can drift. It is profiled and timed again at each integration (decision 4).
- The times depend on the load of the machine. A run above 120 s on a loaded machine is a reason to profile, not
  yet a breach; a run above 120 s at low load is a breach.
- To undo: decision 6.

## ADR-041 — `living_room` measurement record: what the one S4 run measured (accepted, 2026-12-07)

**Context.** ADR-039 (proposed, 2026-12-04) holds in one text what the S4 run on `living_room` measured and what
was proposed to follow from it. The owner's instruction of 2026-12-07 splits the two: the observations are
accepted as a record (this ADR); the decisions stay proposed, in ADR-042. ADR-039's text and heading are not
edited; a note under it points here. No stage was re-run for this record and no stored file was regenerated.
Every number is read from the stored acceptance report, the results page, the pulled stage files under
`out/kaggle/living_room/` and `out/capture/living_room/`, `docs/03` §4.8 and `docs/runbooks/phone-capture.md`
("The chain on Kaggle"). Two figures are computed for this record from the pulled `real-reloc.json` and are
marked so.

**Decision.** The record below is accepted as what was measured. Accepting it accepts nothing else:
- Spec S4 is not accepted. The S4 gates stay logged and their limits stay `[estimate]`.
- No logged gate becomes binding, no threshold changes and no gate changes.
- The recorded verdict stands: `living_room` reads `fail`.

**Provenance.**
- Capture: four recordings of the place. The first three failed and are in "Failed attempts". The capture of
  record is the fourth, 2026-12-03: two landscape phone clips (`IMG_1820`, `IMG_1821`), 221.2 s, 610 frames kept,
  one COLMAP model, camera model OPENCV, 61,405 points, reprojection error 0.638 px; undistortion moved pixels by
  up to 9.92 px and kept 0.9730 of the area. The owner's statement of 2026-12-03 says nothing sensitive is in view.
  Capture ran on the development machine.
- Upload: the private dataset `world2-capture-living-room` v1, without the clips. Every kernel is private. No
  image of the place is in git.
- Code: recon ran at `world2-src` 65 (`cb0a1fe`); the later stages at 67 (`4814eeb`).
- Kernels (free T4, 2026-12-03 and 2026-12-04): proxy v3, name_objects v2, every other stage v1.
- Stage seconds (the last session of each stage): recon 726.55, proxy 513.87, name_objects 256.48 (CPU),
  rollouts 743.00, reloc_real 1380.61, jepa_features 248.52, jepa_train 4290.96, jepa_plan_eval 210.13,
  eval 12.97 (CPU).
- Acceptance report: `docs/results/living_room.acceptance.json`, made 2026-12-04 from a clean tree at `3f2153a`.
  SHA-256 at the time of this record: acceptance report `044d78b7…7b12a3`, `docs/results/living_room.json`
  `92220c38…23598b`, `docs/results/living_room.md` `36ea65bb…11095d`.

**Failed attempts.**
- Recording 1 (2026-11-24, portrait): `registered_frac` 0.648.
- Recording 2 (2026-12-01, portrait): 0.501; the pre-flight check failed.
- Recording 3 (2026-12-02, landscape): 0.48; the pre-flight check failed. It has no owner statement and was not
  uploaded.
- Proxy v1: killed for memory after 435.1 s (0.1209 GPU-h). Before it died, the floor fit on the Gaussian means
  held 11 inliers and gave scale 0.077 (the capture of record reads 0.9592).
- Proxy v2: the settle check failed after 598.7 s (0.1663 GPU-h): `max_speed` 8.1016 m/s, object 46 moved
  15.79 m. Its manifest read `done`.
- The two failed proxy sessions took 0.2872 GPU-h together. They are not inside `gpu_hours.total`.

**What was measured.** Acceptance: `fail`; binding gates 16 pass, 1 fail, 6 pending, 1 exception; 9 not in scope.

| Gate | Kind | Limit | Measured | Result |
|---|---|---|---|---|
| `S4.registered_frac` | logged | ≥ 0.9 `[estimate]` | 0.9262 (565 of 610; 0.9362 and 0.9132 by clip) | pass |
| `S4.real_reloc_position` | logged | ≤ 0.1 m `[estimate]` | 0.2242 m median, 40 of 71 held-out frames | fail |
| `S4.real_reloc_rotation` | logged | ≤ 5° `[estimate]` | 3.299° median | pass |
| `S4.gpu_hours` | logged | ≤ 6 `[estimate]` | 2.2538 (`gpu_hours.total`) | pass |
| `S4.scale_error` | logged | — | no `scale_check` stage exists | not in scope |
| `M4.planning` | binding | ≥ 0.5 | 0.0 recorded, from zero episodes | fail |
| `M4.latent_gain` | binding | — | 0.3798 | pass |
| `M4.pose_error` | binding | — | 0.06706 m | pass |
| `M4.critic_auroc` | binding | — | 0.8404 (wrong-actions 0.5511) | pass |
| `M4.blocked_auroc` | logged | — | 0.9599 | pass |
| `M2.mjcf_settles` | binding | — | deterministic; penetration 3.733e-05 m | pass, with the caveat below |

Pending: `M0.check_green`, `M1.ply_opens`, `M1.resume_steps`, `M1.resume_psnr`, `M3.silhouette_alignment`,
`M3.throughput`. Exception: `M3.depth_alignment`.

- Proxy v3 (the world of record): 69 objects, 10 dynamic; mobility `on_floor` 22, `supported` 5,
  `fixed_unsupported` 21, `fixed_overlap` 3, `fixed_thin` 6; floor polygon 129.36 m²; mask IoU median 0.511;
  final speed after the settle 0.001819 m/s.
- Rollouts: 300 × 60 frames; stopped 46 %, blocked 11.5 %, mean speed 0.137 m/s.
- GPU-hours by stage (the rule of the report): recon 0.2018, proxy 0.1427, rollouts 0.2064, jepa_features
  0.0690, jepa_train 1.1919, jepa_plan_eval 0.0584, reloc_real 0.3835; total 2.2538. This is stage time inside
  the kernel from each stage's last session. It is not the total spend and not Kaggle's quota: the failed proxy
  sessions (0.2872 h) and kernel start-up are outside it, and Kaggle's quota page read 0.00 h before the chain
  and 2.67 h after.

**Re-localisation: the arms and the controls.** 40 of 71 held-out frames; each search starts 0.10–0.25 m and
5–12° from the COLMAP pose; the fine pass steps 0.1 m and 5°; `gain_offset` is off.

| Arm | What is at the reference | Median | Worst | Within both limits |
|---|---|---|---|---|
| `real` | the photo | 0.2242 m, 3.299° | 0.567 m, 10.89° | 0.175 |
| `control_rendered` | the splat's own render | 0.2316 m, 3.246° | 0.588 m, 7.10° | 0.225 |
| `control_no_offset` | the photo, search started at the reference | 0.000 m, 0.00° | 0.137 m, 0.00° | 0.95 within one step |

- The start is 0.1917 m from the reference at the median. The search ends closer than it started in 15 of 40
  frames on the photos and in 13 of 40 on the rendered control.
- Computed for this record from the per-frame rows: `real` minus `control_rendered` is 0.000 m at the median and
  −0.0007 m on average; 19 of 40 frames end at the same position in both arms, 12 end farther on the photo and
  9 closer; the largest difference on one frame is 0.367 m. Within 0.1 m: 8 of 40 (photos), 9 of 40 (control).

**Reading of the re-localisation result (corrects ADR-039).** ADR-039 says the limit "measures the search from an
offset start of 0.10–0.25 m, not the capture or the photos". The controls do not carry that much.
- What they show: the search misses the limit by about the same amount when the splat's own render stands in
  for the photo. So the error cannot be put on the photos alone; from this start, the search fails on its own
  render.
- What they do not show: that capture quality does not matter. The splat, the cameras and the proxy all come
  from the same capture, so the rendered control is not independent of it; another capture could move both
  arms. And while the search fails on the control, the test cannot see a photo effect smaller than the search
  error.
- The no-offset control shows only that the search holds a pose it is given.

**Planning.** The stage requested 20 goals and completed none in any of the four arms; the stored
`success_rate` 0.0 is a reading from zero episodes, and the stored gate reads `fail`. A local diagnosis of
2026-12-04 on the proxy v3 program with the stage's settings (`out/diagnosis/living_room/plan-eval-free-floor/`):
the coverage mask blocks 63.6 % of the 0.1 m grid; at the stage's inflation of 0.35 m, 0.72 m² of free floor is
left in six pieces; sampler seeds 0, 1 and 2 gave 0, 0 and 1 of 20 goals. The stored verdict was made under the
gate contract of that day and is kept as history; ADR-043 changes how such a run reads from now on.

**`M2.mjcf_settles` caveat.** The gate passes on its own criteria: final rest, penetration and determinism.
During the settle check object 51 moved 1.489 m and object 25 moved 0.114 m (`sim_sanity.moved`). A far move is
not one of the gate's criteria. No displacement limit exists and none is set here; a limit would be its own
proposed decision.

**Limitations.**
- One capture of one place, one seed, one run. No number here sets a threshold.
- The M4 gates that pass were measured on rollouts whose motion is confined to small pieces of floor; they say
  less than the same gates on the room.
- `registered_frac` is the share of the 610 kept frames that COLMAP registered, not of every frame recorded.
- GPU-hours are stage time, as defined above.
- The stored `docs/results/living_room.json` holds 20 `NaN` tokens. It is kept as it is.
- The re-localisation stage ran with a resume key that did not cover the inputs' contents (fixed on
  2026-12-07, ADR-043). The run of record is kernel v1 of `reloc_real`, which had no earlier output of its own
  to resume from, so no stale row is expected in it; a resumed run before the fix would not have this assurance.

**Consequences.**
- `docs/03` §4.8 and the runbook keep the full findings; where they repeat ADR-039's reading of the
  re-localisation result, they are corrected to the reading above.
- The stored reports of `living_room` are unchanged and stay the evidence of this record.
- To undo: supersede this record with a new ADR. The stored files do not depend on it.

## ADR-042 — What S4 changed in the capture, report and proxy contracts, and what stays to decide (proposed, 2026-12-07)

**Context.** ADR-039 proposed, in one text, the readings of the S4 thresholds, eleven plan rulings that changed
a contract, and three proxy changes. The measurements are now the accepted record ADR-041. This ADR holds what
is left to decide. The code for every item is on the branch `s4/phone-capture` and is in no accepted line:
`main` does not hold S4. The census figures below were made on 2026-12-07 by applying the present
`settle_mobility` to the stored programs; no proxy stage was re-run.

**Decision (proposed).** Three groups. The owner may accept the ADR as a whole or group by group.

**Group 1 — changes that keep behaviour (no contract change; nothing for the owner to decide).**
- `main_cluster` runs in bounded memory (`923195e`). Both paths return the same points in the same order;
  `tests/test_main_cluster.py` holds them equal to a copy of the earlier code.
- The floor fit's RANSAC candidate path is unchanged by `7f95613`; `tests/test_floor_thin.py` holds it equal to
  goldens.
They are listed so that they are not mistaken for contract changes.

**Group 2 — contract changes.**

*Capture and report (plan `docs/superpowers/plans/2026-11-16-s4-phone-capture.md`):*
- 24: several clips of one place are one source (`capture.source.paths`): one stride, one camera, a per-clip
  registration report, and the warn-only pre-flight check `join`.
- 26: S4 adds five gates to the register, all logged.
- 28: `private: true` is a top-level scene key; a private scene's page carries numbers only.
- 31: the capture travels to Kaggle as its own private dataset (`world2-capture-<scene>`), without the clips.
- 32: `proxy.camera_height_clip` takes the metric scale from one clip's cameras; unset by default.
- 34: real-photo re-localisation is the T4 stage `reloc_real`, with a finer second pass (0.1 m, 5°) on every arm.
- 39: pre-flight check `soft_run`; warns above 2.0 s `[estimate]`; no fail level.
- 40: the lens step stops the capture stage when `focal_aspect` lies more than 0.10 `[estimate]` from 1; a
  stage constant, not a gate.
- 41: pre-flight check `orientation` warns on a portrait clip.
- 42: the COLMAP mapper runs with `max_model_overlap` 100000 and `max_num_models` 6 `[estimate]`.

*GPU accounting (ruling 30):* `S4.gpu_hours` reads `gpu_hours.total`: the sum of `metrics.seconds` ÷ 3600 over
the manifests of this scene's stages whose `configs/kaggle/<stage>.yaml` names an accelerator, `reloc_real`
included. It is stage time inside the kernel from each stage's last session. It leaves out kernel start-up, an
earlier session of a resumed stage and a failed session, and it is not Kaggle's quota. So it is a lower bound
on what the chain took, not the spend. If the owner wants a limit on spend, that is a different quantity and
would need its own definition; none is proposed here.

*Floor fit (`7f95613`):* when no RANSAC plane holds 5 % of the points, `fit_floor` returns the thin-floor plane
in place of the earlier lowest-decile fallback, fitted on the capture's sparse points when at least 100 are
finite; the proxy manifest records `diagnostics.floor_fit`. A scene whose fit takes a candidate is not changed.
A scene that took the old fallback would get another floor on a re-run. The stored proxy manifests of the room
and the garden were written before `diagnostics.floor_fit` existed, so the path they took is not recorded
`[verify]`.

*Overlap rule (`4814eeb`):* in `settle_mobility`, a dynamic box that overlaps any other box by more than 3 cm
on every axis is fixed, whatever the two sizes and the neighbour's mobility. Before, a neighbour of smaller
volume was skipped. No threshold or default changed.

**The overlap rule changes the physics of future scenes.** It decides which objects the simulator may move, so
it changes what a rollout can contain.
- Census, 2026-12-07 (present rule on stored programs): `mipnerf360_room` proxy v2: 67 objects, dynamic 9 → 8,
  object 11 becomes static. `living_room` proxy v2: 69 objects, dynamic 11 → 10, object 46 becomes static (the
  object that moved 15.79 m). `mipnerf360_garden`: 39 objects, dynamic 5 → 5, no change. SimRoom: 8 objects, no
  change. A census reads a settled, stored program; a proxy re-run may differ in more than this.
- Compatibility: the `scene_program.json` schema stays v1. But a room proxy re-run from this tree gives another
  program: object 11 static, so another program hash. Rollouts are deterministic per seed and program hash, so
  the rollouts, the JEPA features and training, the plan evaluation, the critic and the edit and viewer
  evidence built on the old program do not carry over. The stored room evidence is valid for the program it
  names and for no other.
- No stored evidence was re-run under the rule. The room's and the garden's acceptance reports were made
  before it.
- Validation before any room evidence is regenerated: re-run the room proxy from this tree; read `mobility`,
  the dynamic count and `sim_sanity` (determinism, penetration, `moved`); compare with the stored program;
  then decide on the downstream chain as its own task with its own GPU budget. None of this is done or
  scheduled here.
- Rollback: revert the `4814eeb` change in `src/world2/proxy/objects.py`, `tests/test_settle_mobility.py` and
  `docs/01` §6. After a rollback the `living_room` world of record (proxy v3) cannot be made again from the
  tree: without the rule, proxy v2 failed the settle check. ADR-041 and the stored `living_room` reports would
  then need a note saying so. A re-run of any scene made under the rule would have to be re-made.

**Group 3 — open, not chosen here.**
- The four S4 thresholds: confirm, change or keep logged each. Recommendation, as in ADR-039: keep all logged
  and `[estimate]` until a second own place.
- `S4.real_reloc_position`: a gate that reads the real arm against the rendered control, or a search that
  meets the limit on the rendered control first, or neither. With ADR-041's reading, the present result does
  not separate the search from the capture.
- A proxy that leaves drivable floor in a cluttered real room (ADR-039, question (a)). Question (b), "not
  measurable" in place of 0.0, is answered by ADR-043.
- A displacement criterion for `M2.mjcf_settles` (object 51 moved 1.489 m): none is proposed.

**Alternatives.**
- Accept group 2 as a whole with S4. Then the overlap rule and the thin-floor path become the contract for
  every scene, and the room's next proxy run differs from its evidence of record.
- Scope the overlap rule to new scenes by a config key that keeps the old pass for the room. It keeps the
  room's program reproducible, at the cost of two physics rules in one tree; the old pass is the one that
  launched object 46.
- Reject the overlap rule. See "Rollback".

**Consequences.**
- Nothing is accepted by this ADR. Until the owner decides, the code stays on the S4 branch and on the
  integration branch `int/s4-adr-038-039`, and `main` is unchanged.
- To undo: reject the ADR group by group. Rejecting group 2 means reverting the named commits with their
  tests and their `docs/01` text (for the overlap rule, the steps under "Rollback"); rejecting the capture and
  report rulings means reverting them on the S4 branch, which is S4's own work and has no smaller unit.
  Rejecting only the documents changes no behaviour.
- For the owner: accept or reject group 2 (the overlap rule may be decided apart from the rest), and answer
  group 3.

> Note 2026-12-07: superseded by ADR-044 (proposed). The text above is unchanged and stays `proposed` as
> written; it is no longer the place to decide from. A review on the same day found that its rollback for the
> overlap rule is incomplete and is not a plain revert, that the thin-floor path's new way to stop the proxy
> stage and the reach of rulings 40 and 42 are not stated, that `S4.gpu_hours` can pass on an incomplete sum,
> that it gives no recommendation on group 2, and that the census names no source. Three wordings above do not
> stand as written: ruling 26 against "the four S4 thresholds" (five gates were added; `S4.scale_error` belongs
> to v1.1), "proxy v2 failed the settle check" (its `sim_sanity.ok` is false while its manifest reads `done`),
> and `7f95613` named under both group 1 and group 2 without saying which part of the commit is which. ADR-044
> restates every item.

## ADR-043 — Evaluation validity: a planning run needs 20 completed goals to be judged, real-photo resume is bound to its inputs, and report JSON is strict (accepted, 2026-12-07)

**Context.** The review of ADR-039 and of the `living_room` evaluation (2026-12-06/07) found three defects in
how the evaluation reports, none of them in a measured number.
- `M4.planning` on `living_room` reads `fail` at 0.0 although no episode ran (20 goals requested, 20 skipped
  at sampling, 0 completed). The gate's own text says "on 20 navigation goals", but the register compared the
  rate alone, and the evaluation wrote 0.0 for a rate over zero episodes and NaN for the means.
- The `reloc_real` checkpoint was keyed by scene, renderer kind, frame names and settings. A checkpoint made on
  other images, cameras, splat or scene program with the same names would have been resumed.
- `report.json` held bare `NaN` (20 in the stored `living_room` report), which is not JSON; the page printed
  "nan"; the real-photo section printed the start offsets and the step from constants in the code, not from
  the record; the GPU-hours section listed stages the scene never declares as "not found".
The owner's instruction of 2026-12-07 decides the contract; this ADR records it.

**Decision.**
1. *Planning validity (contract correction).* `M4.planning` is judged only when at least 20 goals completed
   (`configs/gates.yaml`: `count_key: planning.n_goals`, `min_count: 20`). With fewer the gate is `pending`
   with a reason ("insufficient measurement: N of the 20 required goals completed", or "not measurable: 0 of
   the 20 required goals completed" followed by the file's reason), never `pass` or `fail`. The threshold
   (success ≥ 0.5) is unchanged. The gate block carries `count {key, value, required}`.
   Each planning block counts `n_requested_goals`, `n_sampled_goals`, `n_completed_goals`,
   `n_sampling_skipped_goals` and `n_budget_unexecuted_goals`; `n_goals` is the completed count;
   `evaluation_status` is `not_measurable`, `incomplete` or `complete`. With no completed goal every rate and
   mean is `null` and `not_measurable_reason` says why. The stage writes `planning_status`, and is `partial`
   when the budget left a sampled goal unexecuted or skipped an ablation. A run whose goals were all skipped at
   sampling ran to its end, so its manifest stays `done`; `planning_status`, the results page ("done · planning
   not measurable") and the gate's reason say what it measured (`docs/01` §4).
2. *Stored reports are history.* `docs/results/living_room.acceptance.json` keeps its `fail` and its 0.0 as
   recorded on 2026-12-04, and the page and the README scoreboard built from it are unchanged. Nothing was
   regenerated. Checked into a scratch directory on 2026-12-07 with `--no-docs`: on the same evidence
   `world2 acceptance` now reads `M4.planning` `pending` (not measurable, value null) and the scene `pending`
   (16 pass, 0 fail, 7 pending, 1 exception, 9 not in scope); room and garden read `M4.planning` `pass` as
   before, with a count of 20 of 20. Only an explicit `make acceptance SCENE=living_room` writes the new
   reading, and that is the owner's to run.
3. *Real-photo resume.* `real-reloc.progress.json` is `world2.real-reloc-progress/2`. Its key holds the scene,
   the renderer's kind and the settings that change its image, the record's config, the effective settings
   (recon `downscale` and `max_image_side`, `max_frames`, `n_held_out`, `frame_indices`), the frame names, and
   a fingerprint of the inputs: per frame the image and camera, and the SHA-256 of the proxy's `splats.pt` and
   `scene_program.json` (which carries `world_T_recon`). A checkpoint is used only under an equal key; a
   legacy (`/1`), unknown, unreadable or malformed checkpoint is rejected, the reason is logged and written to
   the manifest (`diagnostics.resume.rejected`, field names only), and the frames are run again. The recon
   settings are read from the producing recon run's manifest when it states them, else from the repository
   config with a warning; a difference between the two is recorded.
4. *Strict report JSON.* `write_report`, `world2 report` and `world2 acceptance` write with `allow_nan=False`
   after replacing every NaN or infinite number by `null`; the replaced paths are listed under
   `nonfinite_nulls`. The page prints "—" for such a value. `load_json` still reads the older files.
5. *Report text from the record.* The real-photo section takes the start offsets, the search steps, the seed,
   the arm order and the step of `within_one_step_share` from `real-reloc.json` (`config`, `arm_order`,
   `one_step`, the last two new and outside the resume key) and prints "not recorded in this report" for an
   older record, never the code's defaults. `gpu_hours` keeps `per_stage`, `total`, `rule` and `not_found`
   and adds `chain` (the `stages:` of `configs/evidence/<scene>.yaml`), `chain_source`, `outside_chain` and
   `missing`; the page lists the two groups apart and says the total is a lower bound when a declared stage
   is missing. The definition of the sum is unchanged: the last session's stage seconds of each accelerator
   stage found, which is neither the spend of all attempts nor Kaggle's quota.
6. *Settle move, information only.* The scoreboard gains the row "largest move during the settle" after the M2
   and M3 settle rows (on `living_room`: object 51, 1.489 m), with the words that the gate checks final rest,
   penetration and determinism, not the move. No gate, threshold or register entry changed; a displacement
   criterion would need its own proposed ADR (ADR-042, group 3).

**Alternatives.**
- Read fewer than 20 completed goals as `fail`. A place with no drivable floor would then fail a planner that
  never ran, and a run cut by the budget would fail on its sample size; the instruction of 2026-12-07 chose
  `pending`.
- Mark the empty run `partial`. `partial` means "cut by the budget, resume to go on" in every stage; a run
  that skipped all goals at sampling gives the same result when run again. Changing it is one line in
  `stage_jepa_plan_eval` and one test, if the owner prefers it.
- Regenerate the `living_room` reports. Refused: they are evidence of the run as it was read on 2026-12-04.
- Keep writing NaN and teach readers to accept it. Any strict JSON reader fails on the file.

**Consequences.**
- A scene's `M4.planning` can no longer pass or fail on fewer than 20 completed goals. S2's evaluation (80
  goals) and the room and garden evidence (20 of 20) are unaffected.
- A `reloc_real` checkpoint from before this change is rejected once and its frames run again. No stored
  record is touched.
- A new report of an older run differs from its stored copy in these places only: `null` where NaN stood and
  the `nonfinite_nulls` list, the `gpu_hours` split, the planning wording, the settle-move row and the
  real-photo text. Stored pages are not rewritten; `make docs-check` covers only the generated gate blocks.
- Limits, as built: the headline planning run has no stop check between goals (only the ablations have), so
  today only an ablation makes the stage `partial`, and the headline path is tested by injecting a stop;
  stage `metrics.json` files are still written by `save_json` and may hold NaN (for example
  `blocked_head.auroc` in a SimRoom run), only the reports are strict; the acceptance reason text of a gate
  whose evidence value is NaN still says "got nan" (a string, so the JSON stays strict).
- To undo: (1) remove `count_key` and `min_count` from `M4.planning` and its sentence in `docs/03` §2 (the
  counts in the planning block can stay; they are additive); (3) a `/2` checkpoint is not read by older code,
  which starts again, so reverting needs no migration; (4)–(6) revert the report commits; older readers ignore
  the added keys. Tests: `tests/test_planning_validity.py`, `tests/test_relocalize_real_resume.py`,
  `tests/test_report_correctness.py`.

## ADR-044 — ADR-042 restated: the S4 contract changes with their reach, failure modes, complete rollback and a recommendation each (proposed, 2026-12-07)

**Context.** ADR-042 holds the decisions ADR-039 left open. A review of it on 2026-12-07 found eight gaps:
(1) the rollback of the overlap rule names three files of six and is not a plain revert; (2) the thin-floor
path can stop the proxy stage where the earlier fallback never did, and refines its plane differently;
(3) `S4.gpu_hours` reads the total alone, so it can pass on an incomplete sum, and the stages the sum leaves
out by name are not stated; (4) group 2 carries no recommendation, and `7f95613` stands in two groups;
(5) the room's own evidence on object 11 is missing; (6) rulings 40 and 42 have no reach, compatibility or
rollback; (7) the census names no source, and the garden's is not a proxy artifact; (8) three wordings are
loose. This ADR supersedes ADR-042 as the place to decide from. ADR-042's text is kept, with a note.

The figures marked "local check" were made on 2026-12-07 on this machine, on the CPU, from stored programs
under the main tree's `out/` (not in git) with the code of `int/s4-adr-038-039` at `adf13ce`. They are
indications, not gate evidence. No stage was re-run, no GPU job was started, and nothing under `out/` or
`docs/results/` was written.

**Decision (proposed).** Part A states two facts. Part B holds four decisions, each with what changes, whom it
reaches, how it can fail, how to take it back and a recommendation. Part C holds the questions left open. The
owner may decide B1 to B4 one by one.

**Part A — behaviour that is kept (nothing to decide).**
- `main_cluster` runs in bounded memory (`923195e`). Both paths return the same points in the same order;
  `tests/test_main_cluster.py` holds them equal to a copy of the earlier code.
- `7f95613` has two parts. In `fit_floor` it changed one branch only, the one taken when no RANSAC candidate
  exists. The hypothesis loop, the choice among candidates and the final least-squares fit on the inliers are
  as before, and `tests/test_floor_thin.py` holds the candidate path equal to goldens. That part is the fact
  listed here. The branch it replaced is the contract change B3.

**Part B — contract changes.**

**B1. Capture and report (plan `docs/superpowers/plans/2026-11-16-s4-phone-capture.md`).**
- 24: several clips of one place are one source (`capture.source.paths`): one stride, one camera, a per-clip
  registration report, and the warn-only pre-flight check `join`.
- 26: S4 adds five gates to the register, all logged: `S4.registered_frac`, `S4.real_reloc_position`,
  `S4.real_reloc_rotation`, `S4.gpu_hours` and `S4.scale_error`. The fifth belongs to v1.1 and is not measured
  on `living_room` (its stored reason: "scene declares no scale_check stage"). So four thresholds have a
  measurement and are the ones part C asks about.
- 28: `private: true` is a top-level scene key; a private scene's page carries numbers only.
- 31: the capture travels to Kaggle as its own private dataset (`world2-capture-<scene>`), without the clips.
- 32: `proxy.camera_height_clip` takes the metric scale from one clip's cameras; unset by default.
- 34: real-photo re-localisation is the T4 stage `reloc_real`, with a finer second pass (0.1 m, 5°) on every arm.
- 39: pre-flight check `soft_run`; warns above 2.0 s `[estimate]`; no fail level.
- 40: the lens step stops the capture stage when `focal_aspect` (fy ÷ fx) lies more than 0.10 `[estimate]`
  from 1 (`FOCAL_ASPECT_LIMIT` in `src/world2/capture/lens.py`, `5a785ca`, 2026-11-27).
- 41: pre-flight check `orientation` warns on a portrait clip.
- 42: the COLMAP mapper runs with `max_model_overlap` 100000 and `max_num_models` 6 `[estimate]`
  (`MAPPER_MAX_MODEL_OVERLAP`, `MAPPER_MAX_NUM_MODELS` in `src/world2/capture/colmap.py`, `171881d`,
  2026-12-02). COLMAP's own defaults are 20 and 50.

*Reach of 40 and 42.* Both are constants in the code, not gates and not config keys, so they hold for every
scene that reaches them. The capture stage returns early for a `fetched` and for a `simroom` source, before
either step. The mapper runs only when the stage fits the poses itself (`pose_source: colmap`, the default);
the lens step runs after the mapper, or for a `colmap_dir` source whose camera model has distortion. Of the
scenes in `configs/scene/` that is `living_room` and `rehearsal_flat` (`kind: video`), and every later clip or
photo scene. `mipnerf360_room`, `mipnerf360_garden`, `playroom` and SimRoom are not reached.

*Compatibility.* The `living_room` capture of record was made with both (runbook §10 lists the mapper
options). A capture stage run on a clip before `171881d` may register another set of frames than the same clip
does now, because a model is no longer stopped at 20 frames shared with an earlier one. A lens fit that passed
before `5a785ca` with unequal focal lengths now stops the stage; none is known. The S1 evidence of the room,
the garden and SimRoom (reports of 2026-11-16) predates both commits and is not reached by them.

*Rollback.* 40: remove the check in `lens.py` with its tests in `tests/test_lens.py`, and its sentences in
`docs/01` §6.1, S4 spec §6.3 step 5 and §9, and the runbook; the recorded figure `focal_aspect` may stay, it
only adds a key. 42: set the two constants back to 20 and 50 in `colmap.py`, with `tests/test_colmap_mapper.py`
and the sentences in `docs/01` §6.1, S4 spec §6.4 and the runbook's settings table. Neither is a plain
`git revert`: checked on 2026-12-07, the document hunks of both commits and the `colmap.py` and test hunks of
`171881d` no longer apply in reverse, because later commits changed the same lines. Whether the fourth
recording still registers with COLMAP's defaults was not measured `[verify]`; if it does not, the
`living_room` capture of record cannot be made again after a rollback of 42. The other eight rulings are S4's
own work and have no smaller unit than the S4 branch.

*Recommendation.* Accept B1 as built. Both figures stay `[estimate]`.

**B2. GPU accounting (ruling 30).**
- The definition is unchanged from ADR-042 and ADR-043 item 5. `gpu_hours.total` is the sum of
  `metrics.seconds` ÷ 3600 over the manifests of this scene's stages whose `configs/kaggle/<stage>.yaml` names
  an accelerator. It is stage time inside the kernel from each stage's last session. It leaves out kernel
  start-up, an earlier session of a resumed stage and a failed session, and it is not Kaggle's quota.
- Twelve stages are counted today: `recon`, `proxy`, `rollouts`, `jepa_features`, `jepa_train`,
  `jepa_plan_eval`, `reloc_real`, `refiner_probe`, `refiner_train`, `refiner_eval`, `edit`, `blocked_motion`
  (`accelerator_stages`, local check). `capture`, `name_objects` and `eval` name no accelerator. Four names are
  left out by a constant whatever their config (`NOT_IN_CHAIN` in `src/world2/eval/report.py`): `smoke`,
  `fetch_data`, `fetch_models`, `synthetic_dense_alignment`. Of these, `smoke` and
  `synthetic_dense_alignment` do name a T4; their time is in no scene's sum.
- The gate reads the total alone (`configs/gates.yaml`: `evidence: {source: eval_report, key:
  gpu_hours.total}`, `<=` 6.0, logged). Neither `src/world2/eval/gates.py` nor `acceptance_report.py` reads
  `gpu_hours.missing`. A stage whose manifest is not found is not counted, so the sum can only be short, and
  the gate compares it with an upper limit. A chain with a declared GPU stage whose manifest is not found can
  therefore read `pass`. The results page says the total is a lower bound in that case (ADR-043); the gate
  does not.
- This did not happen on `living_room`. Its stored report (made before the split of ADR-043) lists five stages
  under `not_found`: `refiner_probe`, `refiner_train`, `refiner_eval`, `edit`, `blocked_motion`. Read against
  `configs/evidence/living_room.yaml`, all five lie outside the declared chain, so 2.2538 h is the whole sum of
  the declared chain by the definition. Beside it, the two failed proxy sessions took 0.2872 h (ADR-041) and
  are in no sum.

*Proposed rule, not built.* `S4.gpu_hours` is judged only when `gpu_hours.missing` is an empty list. When it
names a stage the gate is `pending` with the reason "incomplete sum: no manifest for <stages>"; when the scene
declares no chain (`missing` is null) it is `pending` with "no declared chain". The threshold and the
definition of the sum do not change. The register needs a new field for it: `count_key` and `min_count`
(ADR-043) test a least count and do not fit. A report written before ADR-043 has no `missing` key; the
acceptance step holds both `not_found` and the evidence map, so it can make the split itself, and should, so
that a stored report is not turned `pending` by its age alone. It would be its own change with its tests; no
stored report is rewritten by it.

*Recommendation.* Accept the definition as it stands. Build the rule before `S4.gpu_hours` is ever made
binding; while the gate is logged the page's sentence is the guard. A limit on spend is another quantity and
is still not proposed.

**B3. Floor fit: the thin-floor path (`7f95613`, the replaced branch).**
- What changes: when no RANSAC plane holds 5 % of the searched points, `fit_floor` returns the thin-floor plane
  (`fit_thin_floor`) in place of the earlier plane through the lowest tenth of the points. It is fitted on the
  capture's sparse points (`points.npz`) when at least 100 are finite, else on the searched points. The proxy
  manifest records `diagnostics.floor_fit`.
- New way to stop: `fit_thin_floor` raises `ValueError("fit_floor: no floor window lies below every camera")`
  when, for every normal within 15° of the camera-up hint, no height window lies under the lowest camera
  position. The earlier fallback always returned a plane. The proxy stage calls `fit_floor` without catching
  the error (`src/world2/stages.py`, proxy stage), so the stage ends with it and writes no world.
  `tests/test_floor_thin.py` holds the raise. The window search starts six interquartile ranges under the
  median height, so the case needs a camera position far under the cloud, for example a wrongly registered
  frame `[estimate]`. It was not seen in any run.
- Another refinement: the thin path returns before the candidate path's final least-squares fit on every
  point within `tol`. It has its own: at most four least-squares rounds on the fit points inside the window,
  each kept only within 30° of the hint, and none with fewer than 10 points in the window. When the sparse
  points are used, the Gaussian means do not enter the plane at all.
- Reach: every scene whose proxy fits the floor (not `align: none`, and not a scene with a ground-truth
  program under `align: auto`, which is SimRoom) and whose search finds no candidate. `living_room` took it in
  both stored sessions: `path` `thin_floor`, fitted and checked on the sparse points, 3,221 inliers, tilt
  1.5427° (proxy v2 and v3 manifests, `diagnostics.floor_fit`). A scene whose fit takes a candidate is not
  changed.
- The room and the garden: their stored proxy manifests were written before `diagnostics.floor_fit` existed,
  so the path they took is not recorded `[verify]`. It cannot be closed from what is stored locally: the room's
  stored proxy output holds the aligned splats (`metrics.aligned` true), and neither its recon means in the
  capture frame nor its capture cameras are under `out/`. Either of two things closes it: a room proxy re-run
  from this tree, which writes `diagnostics.floor_fit`, or the room's recon and capture outputs pulled from
  Kaggle and `fit_floor` run on them on the CPU. If the path reads `candidate`, B3 does not reach the room. If
  it reads `thin_floor`, the room gets another floor and another alignment on its next proxy run.
- Rollback: put the lowest-tenth fallback back in `fit_floor` (`src/world2/proxy/planes.py`), drop the
  `support` argument at the call in `stages.py`, and revert `tests/test_floor_thin.py` and the text in
  `docs/01` §6.3 and the runbook §10. The two source hunks still apply in reverse; the test and `docs/01` hunks
  do not (`7e88ef4` added slow marks to the test; later commits changed the document). After a rollback the
  `living_room` proxy cannot be made again: the earlier fit found 11 inliers and a metric scale of 0.077, and
  kernel v1 was killed for memory (runbook §10).

*Recommendation.* Accept B3 as built, the stop included. A stage that stops with a named reason is the better
answer when no floor lies under the cameras; the earlier fallback returned a plane there without a warning.
This is a recommendation, not a measured comparison. The room's path stays `[verify]` until one of the two
steps above is done; it is not a condition of accepting.

**B4. The overlap rule (`4814eeb`).**
- What changes: in `settle_mobility`, a dynamic box that overlaps any other box by more than 3 cm
  (`overlap_depth`) on every axis is made static, whatever the two sizes and whether the neighbour is static
  or dynamic; of two dynamic boxes that overlap so, both are fixed. Before, the pass skipped every neighbour
  of smaller volume. No threshold or default changed. `settle_mobility` has one caller, the proxy stage.
- It decides which objects the simulator may move, so it changes what a rollout of a future scene can hold.

*Census, local check.* The present `settle_mobility` applied to each stored program:

| scene | program read (under the main tree's `out/`) | SHA-256 | objects | dynamic | newly static |
|---|---|---|---|---|---|
| `mipnerf360_room` | `s5/room-inputs/proxy-v2/artifacts/proxy/mipnerf360_room/scene_program.json` | `7470506a7ff65dd1…` | 67 | 9 → 8 | 11 |
| `living_room` | `kaggle/living_room/proxy-v2/artifacts/proxy/living_room/scene_program.json` | `f7c7f839e69b0c1e…` | 69 | 11 → 10 | 46 |
| `living_room` | `kaggle/living_room/proxy-v3/artifacts/proxy/living_room/scene_program.json` | `c80fdc45220dc9ab…` | 69 | 10 → 10 | none |
| `mipnerf360_garden` | `reliability/results/naming/artifacts/reliability/naming/mipnerf360_garden/original/artifacts/name_objects/mipnerf360_garden/scene_program.json` | `aa2d0d465f268c4e…` | 39 | 5 → 5 | none |
| SimRoom | `e2e/artifacts/proxy/simroom/scene_program.json` | `0f7a449256cb1590…` | 8 | 2 → 2 | none |

The garden's file is a `name_objects` program, not a proxy artifact; no garden proxy output is stored locally,
so its row assumes that naming left boxes and mobility as the proxy wrote them `[verify]`. A census reads a
stored program, which is already settled. The pass is not idempotent on one: on the room's it also raises
object 43 by 0.1497 m. So a census shows which objects the rule fixes; it does not give the program of a
re-run, which may differ in more than this.

*The room's object 11, local check.* Object 11 (dynamic, 0.968 × 0.278 × 0.138 m, 0.0371 m³) overlaps object 29
(static, 0.901 × 0.279 × 0.142 m, 0.0356 m³) by 0.152, 0.528 and 0.040 m on the three axes. Object 29 is the
smaller of the two, so the earlier pass skipped it and left object 11 dynamic inside a fixed box. This is the
case that launched object 46 of `living_room` (dynamic, inside the smaller static object 27; runbook §10).

Settle check on the stored room program (`sim_sanity`, 2 s):

| program | `ok` | dynamic | max penetration | max speed | moved more than 1 cm |
|---|---|---|---|---|---|
| A: as stored | true | 9 | 0.00011 m | 0.00272 m/s | object 11 0.3844 m, object 52 0.198 m, object 12 0.0187 m |
| B: object 11 static, nothing else | true | 8 | 0.00011 m | 0.00272 m/s | object 52 0.198 m, object 12 0.0187 m |
| C: the present pass over all objects | true | 8 | 0.00011 m | 0.00272 m/s | object 52 0.198 m, object 12 0.0187 m |

Row A is equal to the `sim_sanity` block stored in the room proxy's `metrics.json`, so the check reads the
program the way the stage did. All three rows are deterministic. Under the rule the room still passes, and its
largest move during the settle (object 11, 0.384 m, out of the box it sat in) is gone. Object 52 moves
0.198 m with or without the rule.

*Compatibility.* The `scene_program.json` schema stays v1. A room proxy re-run from this tree gives another
program: object 11 static, so another program hash. Rollouts are deterministic per seed and program hash, so
the rollouts, the JEPA features and training, the plan evaluation, the critic and the edit and viewer evidence
built on the stored program do not carry over to the new one. The stored room evidence stays valid for the
program it names and for no other. No stored evidence was re-run under the rule; the room's and the garden's
acceptance reports were made before it.

*Validation before any room evidence is made again.* Re-run the room proxy from this tree; read `mobility`,
the dynamic count, `diagnostics.floor_fit` (B3) and `sim_sanity` (`ok`, determinism, penetration, `moved`);
compare with the stored program and with rows B and C above; then decide on the downstream chain as its own
task with its own GPU budget. None of this is done or scheduled here.

*Rollback, complete.* It is not `git revert 4814eeb`: checked on 2026-12-07, the commit's hunks in
`src/world2/proxy/objects.py` and `docs/01-architecture.md` no longer apply in reverse (`ee2d23f` reworded the
docstring line the commit added; later commits changed the document). By hand, in one commit:
1. `src/world2/proxy/objects.py`, `settle_mobility`: put the skip of a smaller neighbour back in the overlap
   pass (`or float(np.prod(k.bbox_size())) < float(np.prod(o.bbox_size()))`), restore the comment above the
   pass, and remove the docstring sentence on the rule as `ee2d23f` left it.
2. `tests/test_settle_mobility.py`: remove the tests `4814eeb` added (this hunk still applies in reverse).
3. `docs/01-architecture.md` §6.3: the sentence on the overlap rule, and the entry in the header's "Last
   updated".
4. `docs/runbooks/phone-capture.md` §10: the fix in item 2 of "Proxy: two failed sessions" and the
   `fixed_overlap` sentence under "Proxy v3".
5. `memory/GLOSSARY.md`: the `fixed_overlap` row.
6. `CLAUDE.md`, the S4 bullet of "Current phase", where it names the overlap rule as a fix.
After a rollback the `living_room` world of record (proxy v3) cannot be made again from the tree. Without the
rule, proxy v2 (`923195e`) wrote a world whose `sim_sanity.ok` is false (max speed 8.10 m/s, object 46 moved
15.79 m) while its manifest reads `done`; `M2.mjcf_settles` would read that. ADR-041 and the stored
`living_room` reports would need a note saying so, and any scene made under the rule would have to be made
again.

*Recommendation.* Accept B4 for every scene, with no config key. The earlier pass contradicted its own
docstring and `docs/01` §6, it is the pass that launched object 46, and the local check shows the room passing
the settle check under the rule with one unstable object fewer. The cost is the one under "Compatibility": the
room's next proxy run is a new program, and its evidence of record does not move to it.

**Part C — open, not chosen here (carried over from ADR-042, group 3).**
- The four measured S4 thresholds (`S4.registered_frac`, `S4.real_reloc_position`, `S4.real_reloc_rotation`,
  `S4.gpu_hours`): confirm, change or keep logged each. Recommendation, as in ADR-039: keep all logged and
  `[estimate]` until a second own place. `S4.scale_error` waits for v1.1.
- `S4.real_reloc_position`: a gate that reads the real arm against the rendered control, or a search that
  meets the limit on the rendered control first, or neither. With ADR-041's reading, the present result does
  not separate the search from the capture.
- A proxy that leaves drivable floor in a cluttered real room (ADR-039, question (a)).
- A displacement criterion for `M2.mjcf_settles` (object 51 of `living_room` moved 1.489 m; object 52 of the
  room 0.198 m, local check): none is proposed.

**Alternatives.**
- Keep ADR-042 and correct it with notes. A note cannot carry a rollback list, a new failure mode and four
  recommendations without the ADR having to be read in two layers; the convention is to supersede.
- Scope the overlap rule to new scenes by a config key that keeps the old pass for the room (ADR-042's
  alternative). It keeps the room's program reproducible at the cost of two physics rules in one tree, and
  rows B and C give no reason for it: the room is steadier under the rule.
- Catch the thin-floor error in the proxy stage and fall back to the lowest tenth. That returns the plane the
  thin path was written to replace, and hides the reason.
- Build the `S4.gpu_hours` rule with this ADR. It changes how a gate is read, which is the owner's to decide
  first; the request behind this ADR was the text.

**Consequences.**
- Nothing is accepted by this ADR. Until the owner decides, the code stays on the S4 branch and on the
  integration branch `int/s4-adr-038-039`, and `main` is unchanged. No code, gate, threshold or stored report
  changed with this ADR.
- ADR-042 is superseded. The documents that named it as the open decision name this ADR.
- Two statements of the review of 2026-12-07 are corrected here. It said the thin path has no least-squares
  refinement; it has its own (B3). It said the room's floor path could be closed from stored inputs; the
  inputs are not stored (B3).
- To undo: reject part by part, with the steps under each "Rollback". Rejecting only this document changes no
  behaviour and leaves ADR-042 as the text to decide from.
- For the owner: accept or reject B1, B2, B3 and B4, each on its own; say whether the `S4.gpu_hours` rule of B2
  is to be built; answer part C.

> Note 2026-12-09: the owner accepted B1, B2, B3 and B4 (ADR-045). The text above is unchanged and its heading
> stays `proposed` as written. Part C is not answered and stays open. The rule proposed under B2 is built
> (ADR-045), so "Proposed rule, not built" and "Neither `src/world2/eval/gates.py` nor `acceptance_report.py`
> reads `gpu_hours.missing`" describe the tree up to `14478e2`. "Nothing is accepted by this ADR" held until
> this date.

> Note 2026-12-11: ADR-047 (proposed) writes up part C for the owner's ruling: one row per question (C1a to C1d,
> C2, C3, C4) with the evidence, the options and a recommendation. Part C stays open until the owner answers.

> Note 2026-12-12 (ADR-044's `[verify]` marks): three of the four are settled and one stays open. Checked on the CPU
> against stored evidence, on the tree of `e415524`; no GPU run, nothing built or changed. The text above is
> unchanged.
>
> **The room's floor path is `candidate`.** The stored room proxy log records the fit (`floor plane 124576 inliers,
> tilt 3.9 deg`), and the capture-frame means are not missing: the stored splats are the 600,000 recon means moved by
> the program's `world_T_recon`, whose inverse gives them back. `fit_floor` of the proxy's commit `48c3ef8`, replayed
> on them without cameras and with the hint on a 3.9° cone around the recorded normal, gives 124,576 inliers and the
> recorded normal at each of four azimuths; the lowest-tenth fallback gives 18 to 25 inliers and a normal 3.9° off;
> today's `fit_floor` gives `path` `candidate` and the same plane. Two runs, equal output. So B3 does not reach the
> room, and "It cannot be closed from what is stored locally" above was wrong for the room. The camera filter was not
> replayed (no cameras are stored); it can only remove candidates, and the logged run kept one.
>
> **The garden's census row holds.** `name_objects` at its run's build writes only the naming fields (and mass and
> friction under `apply_priors`, which was off); on the room, from the same build, its output equals its proxy input
> in every other field of all 67 objects. The garden's own proxy program is not stored, so this is a control, not a
> direct check.
>
> **The fourth recording registers under COLMAP's defaults.** Measured: the mapper alone on the archived database of
> the fourth recording (its sha256 equals the archive's), with COLMAP's default options (overlap 20, 50 models;
> pycolmap 4.2.1, the version locked at `171881d`; colours off; unseeded), made one model of 565 of 610 frames in each
> of two runs, the same 565 frames by name as the capture of record, with 61,429 and 61,481 points against 61,405 (371
> and 375 s on the CPU). No later model reached 10 frames. So the registration that the mark asks about holds under
> the two defaults that a rollback of 42 restores, and "if it does not" above did not arise in these runs. This is the
> mapper step only: whether the whole capture of record can be made again after such a rollback is not measured. Not
> checked: feature extraction and matching were not run again (the stored ones were used), poses were not compared
> with the kept model, the lens step and the rest of the capture stage were not run, and no seeded run was made. That
> the kept run used pycolmap 4.2.1 is read from the lock file, not from a run record.
>
> **The garden's floor path stays `[verify]`.** No garden proxy output or log is stored; a pull of its proxy output
> with the same 2 s replay, or a garden proxy re-run, settles it. ADR-045's two restatements of these marks (its
> decision 3 and its list of open marks) follow this note: of the three it lists, none is open, and the garden's floor
> path is the one that remains.

## ADR-045 — ADR-044 B1 to B4 accepted; `S4.gpu_hours` is judged only on a complete sum (accepted, 2026-12-09)

**Context.** ADR-044 (proposed, 2026-12-07) holds four decisions on what S4 changed (B1 to B4), a rule for
`S4.gpu_hours` that it proposed and did not build (under B2), and the open questions (part C). On 2026-12-09
the owner answered: "accept B1–B4 and build the S4.gpu_hours rule". ADRs are append-only, so ADR-044's text
stays as written, with a note; this ADR is the acceptance and the record of the rule as built. Part C was not
answered.

**Decision.**
1. **B1 accepted as built.** Capture and report rulings 24, 26, 28, 31, 32, 34, 39, 40, 41 and 42 stand. The
   two figures of rulings 40 and 42 (`FOCAL_ASPECT_LIMIT` 0.10; `max_model_overlap` 100000 and
   `max_num_models` 6) stay `[estimate]`.
2. **B2 accepted.** The GPU accounting definition stands as ADR-044 B2 and ADR-043 item 5 state it:
   `gpu_hours.total` is the sum of `metrics.seconds` ÷ 3600 over the manifests of this scene's stages whose
   `configs/kaggle/<stage>.yaml` names an accelerator. It is stage time inside the kernel from each stage's
   last session. It leaves out kernel start-up, an earlier session of a resumed stage and a failed session,
   and it is not Kaggle's quota. A limit on spend is another quantity and is still not proposed.
3. **B3 accepted as built, the stop included.** When no RANSAC candidate exists, `fit_floor` returns the
   thin-floor plane, and the proxy stage ends with `ValueError("fit_floor: no floor window lies below every
   camera")` when no height window lies under the lowest camera. The room's own floor path stays `[verify]`;
   it was not a condition of accepting.
4. **B4 accepted for every scene, with no config key.** A dynamic box that overlaps any other box by more
   than 3 cm on every axis is made static, whatever the sizes. The cost stands as ADR-044 states it: the
   room's next proxy run gives another program, and its evidence of record does not move to it.
5. **The `S4.gpu_hours` rule is built.** The gate is judged only when the sum is complete.
   - Register: a gate may carry `missing_key`, the key (in the same evidence source as the value) of the list
     of what the value leaves out. `S4.gpu_hours` carries `missing_key: gpu_hours.missing`. No other gate
     carries one. The field needs a numeric comparator and a key without a wildcard; the register is
     rejected otherwise.
   - Verdict: an empty list, and the value is compared with the threshold as before. A list that names a
     stage is `pending` with "incomplete sum: no manifest with metrics.seconds for <stages> (<where the list
     was read>)". A null list is `pending` with "no declared chain (gpu_hours.missing is null)". A list that
     cannot be read as stage names is `pending` with the reason. `pending` is never pass and never fail.
     The reason adds "with metrics.seconds" to the wording ADR-044 proposed ("no manifest for <stages>"),
     because the report also lists a stage whose manifest exists without a numeric `metrics.seconds`; the
     rule itself is ADR-044's.
   - Exceptions: a gate exception changes the protocol, not this condition. A value read under an exception
     is judged only on an empty list too, read from the exception's own evidence file. No exception is
     registered for `S4.gpu_hours`.
   - Order: a value that is not judged for another reason (no report, no value, a count that is short) keeps
     that reason. The partial sum stays in the report beside the reason; it is not hidden.
   - A report older than the key (before ADR-043, no `gpu_hours.missing`): the acceptance step makes the
     split itself, from the report's `gpu_hours.not_found` and the `stages` of
     `configs/evidence/<scene>.yaml`, and records it (`read_from`: "gpu_hours.not_found, split by the
     declared stages"). A stored report is not turned `pending` by its age alone.
   - What a report shows: the gate's block gains `missing` (`key`, `value`, and `read_from` when a list was
     read). The acceptance page and the generated gate blocks print "on `gpu_hours.missing` empty (…)"
     beside the condition, and the reason in the score cell whenever a value was read and not judged
     (an incomplete sum, no declared chain, a list that cannot be read). A block without `missing` renders
     exactly as before.
   - Unchanged: the comparator `<=`, the threshold 6.0 `[estimate]`, `binding: false`, the gate's text and
     scope, and `gpu_hours` in `src/world2/eval/report.py` (the sum, the chain and the split).
6. **Not decided, not changed.** Part C of ADR-044 stays open: the four measured S4 thresholds, the form of
   `S4.real_reloc_position`, drivable floor in a cluttered room, and a displacement criterion for
   `M2.mjcf_settles` (object 51 of `living_room` moved 1.489 m; the gate checks final rest, penetration and
   determinism, and no threshold is proposed). S4 is not accepted. No threshold is confirmed and every S4
   gate stays logged. ADR-021 and ADR-022 stay proposed.

**Stored evidence.** No stored report or page is rewritten. `docs/results/living_room.acceptance.json` still
reads `S4.gpu_hours` `pass` at 2.2538 and carries no `missing` block; `git status` shows nothing changed
under `docs/results/`. A test reads the stored `docs/results/living_room.json` against the committed
`configs/evidence/living_room.yaml` under the rule: the five stages under `not_found` (`refiner_probe`,
`refiner_train`, `refiner_eval`, `edit`, `blocked_motion`) all lie outside the declared chain, the split is
empty, and the gate reads `pass` at 2.2538. That is a reading of stored evidence on the CPU, not a new
measurement; only the owner's explicit `make acceptance SCENE=living_room` writes a new report.

**Alternatives.**
- Reuse `count_key` and `min_count` (ADR-043). They test a least count of one number; this rule tests that a
  list is empty and has to name what is in it.
- Read `gpu_hours.not_found` directly. It also lists GPU stages the scene never declared (five on
  `living_room`), so every own-place scene without a refiner would read `pending` for ever.
- Have the acceptance step always make the split from its own evidence map and ignore the report's list. It
  would catch a map changed after the report was written, at the cost of two sources for one fact; the
  report's own list is the one made beside the sum. Kept as a limit below.
- Fail an incomplete sum. An incomplete sum is not a measurement of the chain, so it is neither verdict
  (the precedent is ADR-043: fewer than 20 completed goals is `pending`).

**Consequences.**
- From this tree on, a report in which a declared GPU stage has no manifest reads `S4.gpu_hours` `pending`
  where it read `pass` before. The gate is logged, so no scene's status changes by it today.
- Limits, as built: (a) the rule trusts the report's own `gpu_hours.missing`; a map whose `stages` changed
  after the report was written is not detected for such a report, while a report older than the key is split
  by the map as it is at acceptance time. (b) A report collected with no evidence map for the scene has a
  null list and reads `pending` ("no declared chain") even when the acceptance step holds a map; making the
  report again with the map in place closes it. (c) "Complete" means every declared stage with an accelerator
  has a manifest with a numeric `metrics.seconds`. Such a manifest counts whatever its `status`: the sum does
  not read the status, so a stage whose last manifest records an error and its seconds is in the sum. It
  does not make the sum the spend: an earlier session of a resumed stage, a failed session whose manifest a
  later session replaced or that wrote none, and kernel start-up are still outside it (decision 2). (d) The reason wording "incomplete sum: no manifest with metrics.seconds for …"
  fits a value summed from stage manifests; another gate that takes `missing_key` would need its wording
  looked at.
- ADR-044's open marks stand: the room's floor path, the garden's census row and whether the fourth recording
  registers under COLMAP's default mapper options are `[verify]`.
- Tests: `tests/test_gpu_hours_complete.py` (register parsing, verdicts, the exception path, the acceptance
  step on new and older reports, the stored `living_room` evidence, page rendering) and
  `tests/test_s4_report.py::test_gpu_hours_gate_reads_the_eval_report` (no declared chain, complete chain, a
  declared stage whose manifest is removed).
- To undo: 1 to 4, reject part by part with the steps under each "Rollback" of ADR-044. 5, by a superseding
  ADR: remove `missing_key` from `S4.gpu_hours` in `configs/gates.yaml` with its comment lines; the gate then
  reads the total alone again. In the same commit, the tests that assert the rule on the committed register
  must go or be changed, or `make check` fails: `tests/test_gpu_hours_complete.py` (the committed-register
  test, the acceptance-step tests, the stored-evidence test and the page test load `configs/gates.yaml`) and
  `tests/test_s4_report.py::test_gpu_hours_gate_reads_the_eval_report`. The rule's sentences go from every
  document that states it: `docs/03` §2 (the `S4.gpu_hours` row) and §4.8, `docs/01` §6.5,
  `docs/specs/S4-phone-capture.md` (Status, §6.5, S4-A10), `docs/05-prd.md` (roadmap row 4), `README.md`,
  `CLAUDE.md` (the S4 bullet and the reading list) and `memory/GLOSSARY.md`. The field in
  `src/world2/eval/gates.py`, `_read_gaps` in `acceptance_report.py` and the two rendering branches in
  `docs_sync.py` do nothing for a gate without the key; they may stay, with the unit tests that build their
  own gate, or be reverted with them. No stored report needs a migration: none carries a `missing` block.

## ADR-046 — `S4.gpu_hours`: the report's declared chain is checked against the evidence map (proposed, 2026-12-11)

**Context.** ADR-045 judges `S4.gpu_hours` only on an empty `gpu_hours.missing`, the list the eval stage made
beside the sum: the stages of `gpu_hours.not_found` that the `stages:` of `configs/evidence/<scene>.yaml` declares,
as that map stood where the report was made (inside the Kaggle kernel, from the mounted `world2-src` version).
Its limit (a): when the map's `stages` change after the report was written, the acceptance step still reads the
old list, so the gate can be judged on a sum that leaves out a stage the scene now declares, with nothing on the
page to say so. The review of ADR-045's build found it (finding 5, not built; `memory/SESSION_LOG.md`, entry of
2026-12-09). ADR-045 rejected one cure, its third alternative: make the split at acceptance time from the map and
ignore the report's list, at the cost of two sources for one fact. The report already records the chain it split
by, so no report key has to be added first: since ADR-043 (decision 5) `gpu_hours()` in
`src/world2/eval/report.py` writes `gpu_hours.chain` (the map's `stages:`, in the map's order; null when the scene
has no map that loads) and `gpu_hours.chain_source` (`configs/evidence/<scene>.yaml`, null likewise), beside
`outside_chain` and `missing`, and `chain` and `missing` are null together. The stored `docs/results/living_room.json`
(eval kernel of 2026-12-04, before the key) carries neither: its `gpu_hours` holds `per_stage`, `total` 2.2538,
`not_found` (`refiner_probe`, `refiner_train`, `refiner_eval`, `edit`, `blocked_motion`) and `rule`. This ADR
proposes a check for limit (a) and builds nothing.

**Decision (proposed).**
1. **Register.** A gate that carries `missing_key` may also carry `chain_key`: the key, in the same evidence source
   as the value, of the chain the list at `missing_key` was made against. `S4.gpu_hours` would carry
   `chain_key: gpu_hours.chain`; no other gate carries one. The register is rejected when `chain_key` comes
   without `missing_key` or holds a wildcard.
2. **Check.** When the report's file holds a list at `chain_key`, the acceptance step compares it with the `stages`
   of the evidence map it judges with, as sets of stage names (order and repeats are not compared).
   - Equal: the gate is judged by ADR-045's rule on the report's own `gpu_hours.missing`, as today.
   - Not equal: the gate reads `pending` with "declared chain changed since the report: in the map only:
     <stages>; in the report only: <stages> (gpu_hours.chain, from <chain_source>)", an empty side written
     "none", whatever the list at `missing_key` says. The partial sum stays in the report beside the reason.
     `pending` is never pass and never fail.
   - Null at `chain_key`: nothing is compared; the null list at `missing_key` reads "no declared chain" as
     ADR-045 rules.
   - Present and not a list of stage names: `pending` with the reason, as ADR-045 does for a list at
     `missing_key` that cannot be read.
   - Key absent (a report from before ADR-043): nothing is compared; the acceptance step splits
     `gpu_hours.not_found` by the map's `stages`, as ADR-045 rules.
3. **Exceptions and order.** As ADR-045 decision 5: a value read under a gate exception is checked on the
   exception's own evidence file, and a value not judged for another reason (no report, no value, a count that is
   short) keeps that reason. A changed chain goes before the list's own reason: a list made against another chain
   says nothing about this one.
4. **Where it would be built.** The field beside `missing_key` in `src/world2/eval/gates.py`, and the comparison in
   `_read_gaps` of `src/world2/eval/acceptance_report.py`, whose `gaps_reason` already carries a held-back reason
   to the verdict and to the score cell of the pages ADR-045 built; the gate's `missing` block would gain the key
   that was compared. `gpu_hours()` in `report.py`, the comparator `<=`, the threshold 6.0 `[estimate]`,
   `binding: false` and the gate's scope stay as they are.

**Why this is not ADR-045's rejected third alternative.** That alternative makes the list of missing stages from
the map at acceptance time and drops the report's list, so the list would come from a second source with no word
that the two disagree. Here the list stays one fact from one source, the report's `gpu_hours.missing`, made beside
the sum by the same code; the map never makes a list and never replaces one. The map is used only as a check that
the chain the report split by is the chain the scene declares now, and on a mismatch no verdict is given at all,
so no verdict ever rests on a list made from the map. The only fact read from both places is the chain, and the
report's copy is a record of its own input, not a second answer to the same question.

**What stored evidence would read under it.**
- `living_room` (worked out from the files, not regenerated): the stored report has no `gpu_hours.chain`, so
  nothing is compared. The acceptance step splits `not_found` by the ten `stages` of
  `configs/evidence/living_room.yaml` (`capture`, `recon`, `name_objects`, `proxy`, `rollouts`, `jepa_features`,
  `jepa_train`, `jepa_plan_eval`, `reloc_real`, `eval`) as it does now. The five stages under `not_found` all lie
  outside that chain, the split is empty, and `S4.gpu_hours` reads `pass` at 2.2538, as
  `docs/results/living_room.acceptance.json` stores it. A report made again by the eval stage from this tree would
  carry `chain` equal to those ten stages and be judged as under ADR-045.
- A report older than the key: read exactly as under ADR-045, split by the map as it stands at acceptance time.
  No mismatch can be found, because the report does not say what it split by; the split is made against the
  current map, so for such a report limit (a) does not arise.
- `S4.gpu_hours` is in scope on `living_room` only (`requires_stage: capture`); room, garden and simroom carry no
  value for it.

**Alternatives.**
- Make the split again from the map and ignore the report's list (ADR-045's third alternative): rejected there,
  and above.
- Leave limit (a) as it is. A scene's `stages` change rarely and the gate is logged; the cost is a silent verdict
  on a stale list when they do.
- Read the chain from the sibling `chain` of `missing_key`'s parent instead of a register field. Shorter, but it
  hides a key the verdict reads; today every such key is named in the register (`key`, `count_key`,
  `missing_key`).
- Compare in order. The order of `stages` has no bearing on the sum; a reordered map would read `pending` for
  nothing.
- Compare only the stages whose `configs/kaggle/<stage>.yaml` names an accelerator. A change to `capture` or
  `eval` cannot change the split, but this needs the stage configs at acceptance time, which may differ from the
  kernel's: a third source. Kept as a cost below.
- Hash the map into the report and compare hashes. Any edit to the map (a path, a key) would read `pending`; the
  split depends on `stages` alone.
- Fail on a mismatch. A mismatch says the report was made against another chain, not that the sum is over the
  limit, so it is neither verdict (ADR-043, ADR-045).

**Consequences.**
- No stored report, page or verdict changes: the stored `living_room` report has no chain and reads `pass` at
  2.2538 as before. S4 is not accepted, no threshold is confirmed, and `S4.gpu_hours` stays logged.
- Once built, a change to a scene's `stages` turns `S4.gpu_hours` `pending` for every report made before the
  change, until the eval stage writes the report again against the new map. A change to a stage without an
  accelerator does so too: the cost of comparing the whole chain with no second source.
- ADR-045's limit (a) would close for reports that carry `gpu_hours.chain`; limits (b) to (d) are unchanged.
- A limit it keeps: `chain_key` compares stage names only. Which stages count as GPU stages is read from
  `configs/kaggle/<stage>.yaml` (`accelerator_stages()` in `report.py`, an `accelerator` named) inside the kernel
  when the report is made, and is not checked: when a stage of the chain gains or loses an accelerator after the
  report, the sum and the list at `missing_key` cover the old set, the chains still compare equal, and the change
  goes undetected. Checking it would need the stage configs at acceptance time, the third source the alternative
  above declines.
- Building it changes `configs/gates.yaml` (one line on `S4.gpu_hours` and its comment), so it needs the owner's
  acceptance of this ADR first.

**Tests it would need.**
- Register parsing: `chain_key` taken beside `missing_key`; rejected alone and with a wildcard; on the committed
  register `S4.gpu_hours` carries `chain_key: gpu_hours.chain` and no other gate does.
- The acceptance step: an equal chain and an empty list reads `pass` on the value; an equal chain with a named
  stage reads the incomplete-sum reason; a stage only in the map and a stage only in the report each read
  `pending` naming it; a reordered chain is judged; a null chain reads "no declared chain"; a chain that is not a
  list of names reads `pending` with the reason; an absent key is split by the map as now; a changed chain with a
  non-empty list reads the changed-chain reason.
- The exception path: the chain is read and compared on the exception's own evidence file.
- Stored evidence: `test_the_stored_living_room_report_is_still_judged_and_passes`
  (`tests/test_gpu_hours_complete.py`) still passes under the committed register with the field.
- Page rendering: the reason in the score cell; a block without the key renders byte for byte as before.

**To undo.** While proposed, nothing is built: rejecting it leaves this text as history. Once built, by a
superseding ADR: remove `chain_key` from `S4.gpu_hours` in `configs/gates.yaml` with its comment lines and, in the
same commit, the tests that assert it on the committed register, or `make check` fails; remove the sentences that
state the check from the documents that would carry it (`docs/03` §2 row and §4.8, `docs/01` §6.5,
`docs/specs/S4-phone-capture.md` §6.5, `memory/GLOSSARY.md`). The field in `gates.py` and the comparison in
`_read_gaps` do nothing for a gate without the key; they may stay with their unit tests or be reverted with them.
No stored report needs a migration: the check writes no key a stored report carries.

> Note 2026-12-11: the owner accepted this ADR as written on 2026-12-11, and it is built (ADR-048). The text above
> is unchanged and its heading stays `proposed` as written. "While proposed, nothing is built" held until this date.

## ADR-047 — ADR-044 part C written up for the owner's ruling (proposed, 2026-12-11)

**Context.** ADR-045 accepted ADR-044's B1 to B4 and left its part C open. Part C holds four questions on the
own-place gates of S4: the four measured thresholds, the form of `S4.real_reloc_position`, drivable floor in a
cluttered real room, and a displacement criterion for `M2.mjcf_settles`. This ADR writes each question so the owner
can answer it in one line. It decides nothing. Every S4 gate stays logged, no threshold changes, and no file in
`configs/`, `src/`, `tests/`, `viewer/` or `docs/results/` changes with it. Every number was read again on the CPU on
2026-12-11 from `docs/results/` and from the git-ignored evidence root `out/`. A number marked *measured* is read from
a stored file. A number marked *inferred* is worked out from stored numbers and was not run. Local runs that
stored nothing are named as such where they are used.

**Ruling table.** One row per ruling. An answer such as "C1a A, C1b A, C1c A, C1d A, C2 B, C3 E, C4 B" is enough.
Each answer is then carried out under its own ADR.

| Row | Question | Options | Recommended |
|---|---|---|---|
| C1a | `S4.registered_frac`: ≥ 0.9 `[estimate]`, measured 0.9262, pass | A keep logged and `[estimate]`. B confirm 0.9 and make it binding. C change the limit, still logged. | A |
| C1b | `S4.real_reloc_position`: ≤ 0.10 m `[estimate]`, measured 0.2242 m, fail | A keep logged and `[estimate]`. B confirm 0.10 m and make it binding. C change the limit, still logged. | A (what the gate reads is C2) |
| C1c | `S4.real_reloc_rotation`: ≤ 5° `[estimate]`, measured 3.2992°, pass | A keep logged and `[estimate]`. B confirm 5° and make it binding. C change the limit, still logged. | A |
| C1d | `S4.gpu_hours`: ≤ 6 h `[estimate]`, measured 2.2538 h, pass | A keep logged and `[estimate]`. B confirm 6 h and make it binding. C change the limit, still logged. | A |
| C2 | What `S4.real_reloc_position` reads | A the real arm alone, as now. B the real arm, judged only when the rendered control meets the limit, else `pending`. C the real arm, with the rendered control's median as the limit. D a better search in `reloc_real`, then A. | B now; D when this place next gets GPU time |
| C3 | Drivable floor in a cluttered real room | A leave it open. B a coverage setting for this place in `configs/scene/living_room.yaml`. C apply the coverage mask after inflation, for every scene; S2's frozen room profile and `replay-check` then fail on their stored inputs. D record the place again. E C's order behind a stage setting that the three stage configs turn on, so stored runs keep today's order. | E, after a CPU check of C's order on this place; B if that check samples fewer than 20 goals; A until one is built |
| C4 | A displacement criterion for `M2.mjcf_settles` | A none. B a new logged gate `M2.settle_displacement`: the largest `sim_sanity.moved` ≤ 0.05 m `[estimate]`. C the same gate, binding. D the limit inside `sim_sanity.ok`. | B at 0.05 m |

`S4.scale_error` is not a ruling here. It waits for v1.1: it needs the stage `scale_check` (S4 §6.6), which no scene
declares, so it reads `not in scope` everywhere.

### C1. The four measured thresholds

**Evidence.** Only `living_room` carries a value. The four gates are `not in scope` on room, garden and simroom
(`requires_stage: capture` or `reloc_real`).

| Gate | Limit | Value | Source and key | Kind |
|---|---|---|---|---|
| `S4.registered_frac` | ≥ 0.9 | 0.9262 (565 of 610 frames; 0.9362 and 0.9132 by clip) | `out/capture/living_room/manifest.json`, `metrics.registered_frac` and `diagnostics.registration.per_clip` | measured |
| `S4.real_reloc_position` | ≤ 0.10 m | 0.2242 m | `out/kaggle/living_room/reloc_real/artifacts/reloc_real/living_room/real-reloc.json`, `median_position_m` | measured |
| `S4.real_reloc_rotation` | ≤ 5° | 3.2992° | the same file, `median_rotation_deg` | measured |
| `S4.gpu_hours` | ≤ 6 h | 2.2538 h | `out/kaggle/living_room/eval/artifacts/eval/living_room/report.json`, `gpu_hours.total` (the gate's `eval_report` evidence) | measured |

**What each number measures, and what it does not.**
- `S4.registered_frac` repeats the capture stage's own stop at the same value. `min_registered_frac` is 0.9 in
  `configs/capture.yaml` and in `configs/scene/living_room.yaml`, and the stage rejects a capture below it
  (`_reject_capture` in `src/world2/stages.py`). A chain that gets past the capture stage on that setting has met
  the gate already. The three earlier recordings of the place read 0.648, 0.501 and 0.48
  (`docs/runbooks/phone-capture.md` §10, measured). Any limit above 0.648 and at most 0.9262 sorts the four
  recordings the same way (inferred). The number counts registered frames. It does not measure sharpness or how
  much of the room the clips saw.
- `S4.real_reloc_position` and `S4.real_reloc_rotation` are medians over 40 of the 71 held-out frames. Each search
  starts 0.10 to 0.25 m and 5 to 12° from the reference pose (the frame's COLMAP camera in the world frame, not
  ground truth). The median start is 0.1917 m and 10.069° (per-frame `start_position_m` and `start_rotation_deg`,
  measured). So the search cuts the rotation error from 10.069° to 3.2992°, while the median position ends farther
  from the reference than it started. The rendered control misses the position limit too (C2), so the position
  limit as written mostly reads the search.
- `S4.gpu_hours` sums each stage's time inside the kernel in its last session, over the scene's stages whose
  kernel config names an accelerator (ADR-045). It leaves out kernel start-up, earlier sessions of a resumed stage
  and failed sessions, so it is not the spend: the two failed proxy sessions (0.2872 h) are beside it, not in it.
  `jepa_train` is 1.1919 h of it (52.9 %, inferred). `jepa_plan_eval` adds only 0.0584 h because no episode ran.
  On the room, the clean evaluation's `jepa_plan_eval` took 2220.23 s (0.6167 h) for 20 goals
  (`out/validation/clean-room-evaluation/artifacts/jepa_plan_eval/mipnerf360_room/manifest.json`, `metrics.seconds`,
  measured). With that in place of 0.0584 h the sum would be near 2.81 h `[estimate]` (inferred), still under 6.

**Options.** Each applies to one gate, and the owner may answer the four gates differently.
- **A. Keep logged and `[estimate]`.** Files: none. Verdicts: unchanged on every scene; the stored `living_room`
  report reads `fail` and its logged position gate fails. Cost: none; no GPU, no second place, no owner act. Failure
  mode: the limits stay unconfirmed until a second own place, which is in v1.1 (ADR-022). Rollback: nothing to undo.
- **B. Confirm the limit and make the gate binding.** Files: `configs/gates.yaml` (`binding: true`, and the text
  loses "[estimate]" and "logged until an ADR"); `tests/test_s4_report.py` (`test_s4_gates_in_register` pins both);
  `tests/test_gates.py` (`test_committed_register_and_exceptions_load` asserts that no S4 gate binds); `docs/03` §2
  and §4.8; S4 §6.5 and the matching criterion (S4-A7, S4-A9 or S4-A10). Verdicts: C1a, C1c and C1d pass, so no
  status changes. Under C1b the position gate fails as a binding gate. A report made again reads `M4.planning`
  `pending` (ADR-043), so this gate would be the only binding fail on `living_room` (inferred). Room, garden and
  simroom: `not in scope`, unchanged. Cost: an owner act (the ruling, then `make acceptance SCENE=living_room` and
  `make docs-sync`); no GPU, no second place. Failure mode: a limit set on one place binds every later place, and
  v1.0's definition of done (PRD §8, item 2: no fail and no pending) then needs the gate to pass. Under C1b neither
  the photos nor the rendered control pass it today. Rollback: a superseding ADR sets `binding: false` again and
  restores the text and the two tests in one commit, then the report is made again.
- **C. Change the limit, still logged.** Files: as B, less the binding. Under C1a, if the stage's stop is to follow
  the gate, also `configs/capture.yaml`, `configs/scene/living_room.yaml` and the tests that pin 0.9
  (`tests/test_capture_registration.py`, `tests/test_lens.py`). Verdicts on the stored evidence (inferred): C1a fails
  above 0.9262. C1b passes only at 0.2242 m or more, which is above the median start of 0.1917 m, so it would pass a
  search that ends farther from the reference than it began. C1c fails below 3.2992°. C1d fails below 2.2538 h. No
  scene's status changes, since the gate stays logged. Cost: an owner act to choose the number; no GPU, no second
  place. Failure mode: a new number from the same one place has no more support than the `[estimate]` it replaces.
  Rollback: restore the old number in the same files.

**Recommendation.** A for all four. One place does not set a limit (ADR-039), and ADR-041 accepted this run as a
record only. S4-A9 already takes the position miss as a recorded finding, and the other three gates pass, so binding
them now adds nothing to S4's acceptance. Revisit with the second own place in v1.1. For C1b, the open question is
what the gate reads (C2) more than its number.

### C2. What `S4.real_reloc_position` reads

**Evidence.** From `real-reloc.json` (path under C1), `arms.<arm>` with the keys `median_position_m`,
`median_rotation_deg`, `worst_position_m`, `worst_rotation_deg` and the 40 rows under `per_frame`. The medians and
worst values are stored (measured). The counts are worked out from the rows with a scratch script that is not
committed (inferred).

| Arm | Median position (m) | Median rotation (°) | Worst (m / °) | Within 0.1 m | Within 5° | Within both | Ends closer than it started |
|---|---|---|---|---|---|---|---|
| `real` (the photos; the gates read it) | 0.2242 | 3.2992 | 0.5666 / 10.889 | 8 of 40 | 35 of 40 | 7 of 40 | 15 of 40 |
| `control_rendered` (the splat's render at the reference, in place of the photo) | 0.2316 | 3.2456 | 0.5878 / 7.097 | 9 of 40 | 34 of 40 | 9 of 40 | 13 of 40 |
| `control_no_offset` (the photo, started at the reference) | 0.0 | 0.0 | 0.1374 / 0.0 | 38 of 40 | 40 of 40 | 38 of 40 (`within_one_step_share` 0.95) | not applicable |

- Both offset arms start from the same 40 poses (the rows' `start_position_m` and `start_rotation_deg` are equal).
- Real minus control, frame by frame: median 0.0 m, mean −0.0007 m, largest gap 0.3674 m (inferred). The median is
  0.0 because 21 of the 40 frames end with the same position error in both arms (to within 10⁻¹⁵ m), 20 of them
  with the same rotation error too (inferred).
- The real arm meets 0.1 m on 6 of the 9 frames where the control does (real median 0.0515 m there), and on 2 of
  the 31 where the control does not (inferred).
- 31 of the 71 held-out frames were not read (`max_frames: 40`, evenly spaced, `configs/reloc_real.yaml`).

| Start offset | Frames | Within 0.1 m, real / control | Median position (m), real / control |
|---|---|---|---|
| 0.10–0.15 m | 11 | 2 / 2 | 0.2567 / 0.2361 |
| 0.15–0.20 m | 13 | 2 / 3 | 0.2417 / 0.2106 |
| 0.20–0.25 m | 16 | 4 / 4 | 0.2039 / 0.2445 |

**What it measures, and what it does not.**
- The rendered control misses the limit by about as much as the photos do, so most of the position error comes
  from the search from an offset start, not from the photos. This does not show that the capture has no effect:
  the splat, the cameras and the proxy behind the control come from the same capture, and a photo effect smaller
  than the search error cannot be seen in this test (ADR-041).
- The no-offset control stays at the reference, so the search does not drift away from a correct start.
- The error does not grow with the start offset in the bins above. A hypothesis, `[verify]`: the coarse pass
  (`RelocConfig` in `src/world2/eval/relocalize.py`, the run's `config.reloc`: candidates 0.3 m and 15° apart,
  three per axis, then a pass at a third of the step) moves in steps larger than the offsets it has to undo, and
  the fine pass (0.1 m and 5°, which "resolves ≈ 0.033 m / 1.7°" by `configs/reloc_real.yaml`) starts from
  wherever the coarse pass ended. Nothing here tested it.

**Options.**
- **A. The real arm alone, as now.** Files: none. Verdicts: `living_room` fails the logged gate; other scenes are
  `not in scope`. Cost: none. Failure mode: the gate keeps failing for a cause in the search, so a later own place
  fails it however good its capture is, and the reading says little about the capture. Rollback: nothing to undo.
- **B. The real arm, judged only when the rendered control meets the limit.** The register gains a field, for
  example `control_key`: a dotted key in the same evidence source whose value must meet the gate's comparator and
  limit before the gate's own value is judged. `S4.real_reloc_position` would carry
  `control_key: arms.control_rendered.median_position_m`. When the control misses, the gate reads `pending` with a
  reason such as "the search misses on its own render: control 0.2316 m". `S4.real_reloc_rotation` could carry the
  same on `arms.control_rendered.median_rotation_deg`; its control passes (3.2456°), so it would read as now. Files:
  `src/world2/eval/gates.py` (the field and its checks), `src/world2/eval/acceptance_report.py` (the check, beside
  `_read_gaps`), `configs/gates.yaml` and its header, tests for both, `docs/01` §6.5.2, `docs/03` §2 and §4.8,
  S4 §6.5 and §6.7, `memory/GLOSSARY.md`. Verdicts: in a report made again the `living_room` position gate reads
  `pending` (0.2316 > 0.10, inferred); the stored report keeps `fail`. No status changes, since the gate is logged.
  Cost: a CPU build with its review, then an owner act (`make acceptance SCENE=living_room`, `make docs-sync`); no
  GPU, no second place. Failure mode: a capture fault can hide behind a failing search, and every own place reads
  `pending` on this gate until the search is fixed (D). `pending` is not a pass, so B cannot let a bad capture
  through. Rollback: drop the key from the gate with its tests in one commit; the field can stay unused.
- **C. The rendered control's median as the limit.** `threshold_key: arms.control_rendered.median_position_m` in
  place of `threshold: 0.10`. The register already supports `threshold_key`. An evidence-map override can move a key
  but cannot replace a fixed threshold (`src/world2/eval/acceptance_report.py`), so the change is in
  `configs/gates.yaml` itself. No code. Files: `configs/gates.yaml`, `tests/test_s4_report.py` (it pins 0.10),
  `docs/03` §2 and §4.8, S4 §6.7, and S4-A9's "≤ 10 cm" (a spec amendment). Verdict: `living_room` passes,
  0.2242 ≤ 0.2316, by 7.4 mm (inferred). Cost: an owner act and the amendment; no GPU, no second place. Failure
  modes: no absolute limit is left unless 0.10 m stays as a second gate; the 7.4 mm margin is small beside a gap of
  up to 0.3674 m between the arms on one frame, so another seed could flip it; and a worse search makes the gate
  easier to pass. Rollback: restore `threshold: 0.10` and the test.
- **D. A better search in `reloc_real`, then A.** Change `RealRelocConfig` and `record_config` in
  `src/world2/eval/relocalize_real.py` and `configs/reloc_real.yaml`, not the shared `RelocConfig`: the planning
  evaluation's re-localisation in `src/world2/stages.py` uses `RelocConfig` too, and changing it would change room
  and garden. Tune on the rendered control and judge on the 31 unread frames, so no frame the limit is judged on was
  used to tune. Files: those two with their tests, `docs/01` §6.5.2, S4 §6.7, `docs/03` §4.8. Verdicts: unknown
  until it runs. Cost: GPU, one `reloc_real` session per setting tried (0.3835 h last time); an owner act, since it
  runs a stage again on this place (the ruling of 2026-12-04 excluded a re-run with `gain_offset`); no second place.
  Failure mode: a search tuned on one place fits that place, and the 31 unread frames are still the same place.
  Rollback: restore the old settings; the stored run stays the record of the old search.

**Recommendation.** B now, D when this place next gets GPU time. The present numbers cannot tell the search from the
capture (ADR-041), and B makes the gate say so: `pending`, not fail and not pass. C turns a 7.4 mm margin into a pass
and gives up the limit. D is the real fix, but it costs GPU and an owner act. Once the control meets the limit, B
reads the real arm against 0.10 m as written.

### C3. Drivable floor in a cluttered real room

**Evidence.**
- `out/kaggle/living_room/jepa_plan_eval/artifacts/jepa_plan_eval/living_room/metrics.json`, `planning`:
  `n_requested_goals` 20, `n_skipped_goals` 20, `n_goals` 0, `collision_margin_m` 0.1 (measured).
- The local diagnosis of 2026-12-04 on the proxy v3 program, stored as text in
  `out/diagnosis/living_room/plan-eval-free-floor/diag.txt` and `sweep.txt` (measured; not a stage output): robot
  radius 0.3 m, the stage's inflation 0.35 m, 0.1 m cells, a grid of 94 by 165 cells, 69 objects (10 of them
  dynamic), a floor polygon of 129.36 m². The coverage mask (`coverage_min_frac` 0.1) blocks 63.6 % of the grid; the
  cells it keeps cover 56.52 m², of which boxes, walls and cells outside the floor polygon take 23.37 m².

| Grid | Free floor (m²) | Pieces | Largest piece | Episodes sampled, seeds 0, 1, 2 |
|---|---|---|---|---|
| boxes and walls, no inflation, no coverage mask | 92.50 | 3 | 92.45 m², 15.1 × 8.1 m | 20, 20, 20 |
| coverage mask, no inflation | 33.15 | 13 | 19.33 m², 8.4 × 6.8 m | 20, 20, 20 |
| inflation 0.35 m, no coverage mask | 33.16 | 13 | 12.88 m², 7.5 × 4.6 m | 20, 20, 20 |
| the stage: inflation 0.35 m and coverage mask | 0.72 | 6 | 0.43 m², 0.9 × 1.0 m | 0, 0, 1 |

- The rollouts of this place are stopped in 46 % of frames and blocked in 11.5 %, at a mean speed of 0.137 m/s
  (`docs/03` §4.8).

**What it measures, and what it does not.**
- Either mask alone leaves about 33 m² and samples 20 of 20 episodes on every seed. Together they leave 0.72 m².
  The cause is in `occupancy_from_program` (`src/world2/sim/occupancy.py`): the coverage mask is joined to the
  occupied cells before the grid is inflated, so every hole in the coverage grows by the robot's clearance, as a box
  does. That keeps the robot's whole body inside the space the capture saw, at the cost of most of the floor.
- `coverage_grid` blocks a floor cell when the smoothed count of Gaussians in its column (0.2 m cells, heights from
  −0.2 to 3.0 m) is below 0.1 of the 90th percentile. A hypothesis, `[verify]`: in a cluttered room the densest
  columns are on the furniture, so open floor falls under the cut. No splat of this place is on the development
  machine and the diagnosis saved no density array, so neither this nor the effect of B, C or E on the free floor
  was measured.

**Options.**
- **A. Leave it open.** Files: none. Verdicts: the stored `living_room` report keeps `fail`; a report made again
  reads `M4.planning` `pending` (ADR-043). Cost: none. Failure mode: S4's own place cannot be planned in, so v1.0's
  item 1 (PRD §8: a team-captured scene passes M1–M4) is out of reach on it, and the M4 gates that pass here were
  measured on confined motion. Rollback: nothing to undo.
- **B. A coverage setting for this place.** Under `rollouts:` and `jepa_plan_eval:` in
  `configs/scene/living_room.yaml`, set a lower `coverage_min_frac`, or `coverage_mask: false`. `load_stage_config`
  in `src/world2/stages.py` merges the scene file over `configs/<stage>.yaml`. The two stages must stay equal: the
  planning evaluation uses the same mask as the rollouts (`configs/jepa_plan_eval.yaml`). Files: the scene file,
  `docs/03` §4.8, `docs/runbooks/phone-capture.md` §10. No code. First step on the CPU: download the proxy v3 output
  of this place (no GPU; its `splats.pt`, recon's splats moved into the world frame, is what the coverage mask reads)
  and sweep `coverage_min_frac` until 20 of 20 episodes sample. Verdicts: unknown until run;
  other scenes unchanged. Cost: GPU, rollouts through `jepa_train` again (1.4673 h on this place) and
  `jepa_plan_eval` (about 0.62 h, the room's 20 goals), about 2.1 h `[estimate]`; an owner act, since it tunes and
  runs this place again, which the ruling of 2026-12-04 ("nothing tuned, nothing run again") excluded; no second
  place. It also raises a question for the owner: whether a setting in a scene file is "the default configuration"
  of PRD §8 rule 1, or an opt-in setting that rule 3 lists as an exception with an ADR (FR-F1 lets a new place need
  "only a new scene YAML"). Failure modes: the robot drives where the capture saw little, so its frames there are
  blurred and the predictor learns from them; and the setting is tuned to one place. Rollback: delete the keys from
  the scene file; the stored run stays the record.
- **C. Apply the coverage mask after inflation, for every scene.** In `occupancy_from_program`, inflate the boxes and
  walls first and then join the coverage mask, so a coverage hole blocks its own cells and is not grown by the
  clearance. Files: `src/world2/sim/occupancy.py`, one new test that the clearance does not grow a coverage hole,
  `docs/01` §6.4, `docs/03` §4.8 and §4.5.1. `tests/test_open_layout.py` and `tests/test_sim_rollout_render.py` pass
  unchanged under C's order (19 tests; a local run, below). Verdicts: the stored reports of every scene are
  unchanged; the next room and garden runs of rollouts and planning use a new grid, as ADR-044 B4 made the room's
  next proxy a new program. On `living_room` the free floor would lie between 0.72 and 33.15 m² (inferred, not
  measured). C also moves the grid that S2's room record stands on. Local runs that stored nothing, 2026-12-11, with
  C's order applied by a scratch patch:
  - On the room's stored S2 inputs, the planning grid changes in 47 cells (free floor 1.66 m² stored and today, 2.13 m² under C). The tuning
    episodes drawn on it share 0 of 20 (start, goal) pairs with the stored ones (20 of 20 today). So `blocked_motion`
    in `mode: eval` no longer runs on the frozen profile `configs/validation/blocked-motion-eval.yaml`: it stops at
    its check of `tuning_episodes_sha256` (inferred from the pairs, since the hash is bound to the platform, S2 spec
    §6.2).
  - `replay-check` on the clean room evaluation's `jepa_plan_eval` run matches 0 of 20 goals under C (20 of 20
    today).
  - No CPU test sees either: under C's order the fast tier (1189 tests) and the seven test files that build a grid
    with `blocked=` (183 tests) pass.

  Cost: a CPU build with its review; a download of this place's proxy v3 output (no GPU) and a CPU check on it that
  20 goals sample; then GPU, about 2.1 h `[estimate]` for rollouts through `jepa_plan_eval`, and an owner act to run
  this place again (the same 2026-12-04 ruling); no second place. Measuring S2 on the room again would then need a
  new tuning run (0.8217 session wall hours, 1.6433 allocated hours on two T4s), a new `freeze` and frozen profile,
  and an evaluation (1.4228 h, 2.8456 allocated; `docs/03` §4.5.1). ADR-035 makes no further S2 run, and each path
  out of `open` is a new plan and the owner's choice. Failure modes: the robot's body can reach up to its clearance,
  0.35 m, into space the capture did not see, where the splat renders poorly; the rollout cameras can stand up to
  their 0.15 m clearance inside it, since `camera_grid` joins the same mask; the evidence of record of room and
  garden no longer matches what the tree would make; and S2's room record can no longer be evaluated or replayed on
  its pinned inputs. Rollback: restore the order in one function and remove the new test.
- **D. Record the place again.** Files: none; a new capture to the guide (S4 §5). Cost: an owner act (the recording
  and a statement that nothing sensitive is in view, ADR-025), and GPU for the chain on the free T4, about 2.81 h
  `[estimate]` (the sum under C1 with a planning evaluation that runs its episodes); no second place. Verdict:
  likely the same grid, because the furniture stays and the same masks apply (inferred). Failure mode: a recording
  and GPU time spent on a cause that lies in the grid, not in the capture. Rollback: keep the old capture as the
  record.
- **E. C's order behind a stage setting.** A stage key, for example `coverage_after_inflation`, chooses the order in
  `occupancy_from_program`, and its absence keeps today's order. `configs/rollouts.yaml`, `configs/jepa_plan_eval.yaml`
  and `configs/blocked_motion.yaml` turn it on, so every scene's next runs use C's order with no setting per place.
  Stored runs keep today's order (read from the code, inferred, not built):
  - In `mode: eval`, `blocked_motion` takes its whole config from the frozen profile (`src/world2/stages.py`), which
    has no such key, so the room evaluation still draws today's episodes. `check_profile_overrides` passes, since
    the committed and the launched config both carry the key.
  - `replay-check` reads the grid keys from the run's manifest and falls back to `DEFAULTS` in
    `src/world2/eval/blocked_motion.py`. With the key added there at today's order, stored runs replay as they ran.

  Files: the code that builds or passes the grid (`src/world2/sim/occupancy.py`, `src/world2/sim/rollout.py`,
  `src/world2/eval/planning_eval.py`, `src/world2/eval/blocked_motion.py` and the stage call sites in
  `src/world2/stages.py`), the three stage configs, tests of both orders and of the frozen profile's draw, `docs/01`
  §6.4, `docs/03` §4.8. Verdicts: new runs as under C; the stored reports and S2's room record unchanged. Cost: a
  larger CPU build than C's, with its review; the same download, CPU check, GPU (about 2.1 h `[estimate]`) and owner
  act to run this place again; no S2 run; no second place. Failure modes: the robot's body and the rollout cameras
  can reach into unseen space, as under C; two orders stay in the code, one kept only for the stored record; a call
  site that misses the key builds today's grid without a word. Rollback: remove the key from the three configs, and
  every run builds today's grid again.

**Recommendation.** E, after a CPU check of C's order on this place. The diagnosis points at how the two masks
combine, not at either mask: each alone leaves about 33 m² and samples every episode. C and E change that for every
scene without a setting per place, so both stay inside FR-F1 and PRD §8 rule 1. E rather than C: E gives this place
the same grid at the same GPU cost and keeps S2's frozen room profile and `replay-check` working on the stored room
runs, while under C the room's S2 measurement could be made again only by a new S2 plan with its own tuning run. The
check comes first because it needs no build: download the proxy v3 output and draw the 20 goals under C's order with
a scratch patch. If 20 sample, build E; if fewer, B is next. Until one is built, A.

### C4. A displacement criterion for `M2.mjcf_settles`

**Evidence.** The `sim_sanity` block of each scene's proxy metrics (measured). `moved` maps each dynamic object to
the distance its centre moved during the 2 s settle.

| Scene | Source and key | `ok` | Dynamic objects | Largest moves (m), by object id |
|---|---|---|---|---|
| `living_room` | `out/kaggle/living_room/proxy-v3/artifacts/proxy/living_room/metrics.json`, `sim_sanity` | true | 10 | 51: 1.4886; 25: 0.1136; 39: 0.0059; 48: 0.0005; six others about 1.3e-05 |
| room | `docs/results/mipnerf360_room.json`, `stages.proxy.sim_sanity` | true | 9 | 11: 0.3844; 52: 0.1980; 12: 0.0187; 60: 0.0010; the others at most 1.3e-05 |
| garden | `docs/results/mipnerf360_garden.json`, `stages.proxy.sim_sanity` | true | 5 | all at most 1.3e-05 |

A local run that stored nothing (2026-12-11: `World.settle(2.0)` on
`out/kaggle/living_room/proxy-v3/artifacts/proxy/living_room/scene_program.json` and
`out/s5/room-inputs/proxy-v2/artifacts/proxy/mipnerf360_room/scene_program.json`; it reproduces the stored moves)
splits them. `living_room` 51 moved 0.6695 m across and 1.3296 m down, and 25 moved 0.0989 m across and 0.0560 m
down. Room 11 moved 0.2500 m across and 0.2921 m down, and 52 moved 0.0649 m across and 0.1871 m down. Objects 39,
48, 12 and 60 moved across only.

**What it measures, and what it does not.**
- `M2.mjcf_settles` reads `sim_sanity.ok`: at the end of the settle the largest speed is at most 0.05 m/s, the
  deepest penetration at most 0.02 m, and two runs end in the same state. A box that falls 1.3 m and comes to rest
  passes. The gate's text in `docs/03` §2 asks that the settle end "with all dynamic objects at rest", which these
  worlds meet; it says nothing about where they come to rest. `moved` is stored, and no gate reads it.
- Under the overlap rule (ADR-044 B4), the local check recorded there made room object 11 static, and object 52
  still moved 0.198 m. The room's next proxy run is therefore expected to show 52 and not 11.
- No stored move lies between 0.0187 m and 0.1136 m. Each move above 0.1 m includes a drop of more than 5 cm.
  Objects 39, 48, 12 and 60, which moved 0.0187 m or less, moved across only (local run).

**Options.**
- **A. No criterion.** Files: none. Verdicts: unchanged. Failure mode: a proxy whose boxes fall or slide passes M2,
  and the rollouts then run in a world that differs from the splat by up to 1.49 m for one object, with nothing on the
  page but the note in `docs/03` §4.8. Rollback: nothing to undo.
- **B. A new logged gate `M2.settle_displacement`.** Register entry: milestone M2, `scope: scene`,
  `requires_stage: proxy`, `evidence: {source: proxy_metrics, key: sim_sanity.moved.*}`, `reduce: max`,
  comparator `<=`, threshold 0.05 `[estimate]`, `binding: false`. The room and garden evidence maps override the key
  to `stages.proxy.sim_sanity.moved.*`, as they do for `M2.mjcf_settles`. Files: `configs/gates.yaml`,
  `configs/evidence/mipnerf360_room.yaml`, `configs/evidence/mipnerf360_garden.yaml`, `docs/03` §2 (a new row; a test
  keeps §2 and the register equal), `tests/test_gates.py` (it pins the set of logged M gates), `memory/GLOSSARY.md`,
  and the state note of S4-A8. No code. Verdicts in reports made again (inferred): room fails (0.3844), garden passes,
  `living_room` fails (1.4886), simroom `not in scope`. No scene's status changes, since the gate is logged. Cost: an
  owner act (`make acceptance` for the three scenes, then `make docs-sync`); no GPU, no second place. Failure modes: a
  scene with no dynamic object selects no value and reads `pending`; rotation is not read (`moved` is the centre's
  distance), so a box that tips over in place passes; and a short normal drop onto the floor counts the same as a
  slide. Rollback: remove the entry, the docs row, the two overrides and the test line in one commit.
- **C. The same gate, binding.** As B with `binding: true`; the logged set in `tests/test_gates.py` stays as it is.
  Verdicts in reports made again (inferred): the room and `living_room` read `fail` where they would otherwise read
  `pending` (`living_room` because `M4.planning` then reads `pending`, ADR-043), and garden passes. The room's next
  proxy run, under the overlap rule, still fails on object 52 (0.198 m). Cost: as B. Failure mode: it blocks v1.0's
  item 2 (PRD §8) on the room until the proxy stops boxes from falling, on a limit drawn from three scenes.
  Rollback: as B.
- **D. The limit inside `sim_sanity.ok`.** Add a largest move to `sim_sanity` in `src/world2/eval/sim_sanity.py`,
  so `ok` also needs every move at or below the limit. Files: `sim_sanity.py`, its callers in `src/world2/stages.py`
  and their tests, the `M2.mjcf_settles` row of `docs/03` §2, `docs/01` §6.3. Verdicts: the stored reports are
  unchanged (they store `ok`); the next proxy run of room and `living_room` writes `ok` false, and the binding
  `M2.mjcf_settles` fails. Cost: a CPU build with its review; GPU only when a proxy runs again; no second place.
  Failure modes: one key carries two meanings, so a stored `ok` and a new `ok` disagree for the same program; and it
  binds at once, as C does. Rollback: remove the limit and its tests.

**Recommendation.** B at 0.05 m. It puts the number on the page for every scene without changing a verdict that
counts. The stored moves leave a clean gap: none lies between 0.0187 and 0.1136 m, and 0.05 m sits 2.67 times above
the first and 2.27 times below the second (inferred). 0.1 m also separates them but sits 14 mm below `living_room`'s
object 25. 0.5 m would pass the room and fail only object 51.

**Alternatives not offered.**
- One rule for all four C1 gates. They measure different things on different evidence.
- C2 with a margin: the real arm at most the control plus a tolerance. The register has no arithmetic on a key, so it
  needs code beyond B's.
- The coverage mask off in the planning evaluation only. Goals would then lie where the rollouts never went, and the
  evaluation would test the predictor away from its own data.
- A smaller robot. At an inflation of 0.25 m the stage's grid keeps 3.06 m² in 18 pieces, the largest 0.92 m²
  (`sweep.txt`), and the robot is not a property of the place.
- Tighter boxes. Boxes and walls alone leave 92.50 m², so the boxes are not what closes the floor.
- A limit on horizontal moves only. `moved` stores only the distance, so it needs a change in `World.settle`, and
  each move above 0.1 m includes a drop.

**Consequences.**
- Nothing is accepted by this ADR. Every S4 gate stays logged, no threshold changes, and part C stays open until
  the owner answers. No file in `configs/`, `src/`, `tests/`, `viewer/` or `docs/results/` changes, and no stored
  report.
- What each answer starts:
  - C1 A: nothing. C1 B or C: an ADR that names the gate and the number, the files under B or C, and the report
    made again.
  - C2 B: a CPU build with its own review. C2 C: one register line, a test and a spec amendment. C2 D: an ADR for
    the run on this place, then the GPU run.
  - C3 E: a download of the proxy v3 output and the CPU check of C's order on it; if 20 goals sample, a CPU build
    with its review, then the owner's word on running rollouts through `jepa_plan_eval` on this place again. C3 C:
    the same download, check, build and word; S2 on the room is then measured again only by a new S2 plan with its
    own tuning run. C3 B: the same download and the CPU sweep, then the same word. C3 D: a new recording.
  - C4 B or C: one register entry, two evidence-map lines, a test line and the reports made again. C4 D: a code
    change with its review.
- Every GPU option runs on the free T4 (ADR-028).
- A report made again at a later commit reads `M0.check_green` `pending` on room and garden until
  `make check-record` runs at that commit, since a check record counts only while its commit is HEAD.

**To undo.** Rejecting this ADR changes nothing: only `memory/DECISIONS.md` and the documents that point here
changed with it. Each option names its own rollback.

> Note 2026-12-11: the owner ruled on this ADR on 2026-12-11, as recommended: C1a A, C1b A, C1c A, C1d A, C2 B,
> C3 E, C4 B (ADR-048). The text above is unchanged and its heading stays `proposed` as written. C2 B and C4 B are
> built with ADR-048; C1 A builds nothing; C3 E waits on the CPU check of the downloaded proxy v3 output.

## ADR-048 — The owner's rulings on ADR-046 and on ADR-044 part C (ADR-047) (accepted, 2026-12-11)

**Context.** ADR-046 (proposed, 2026-12-11) proposed a check of the report's declared chain for `S4.gpu_hours`
and built nothing. ADR-047 (proposed, 2026-12-11) wrote ADR-044 part C up as one row per question, each with
options and a recommendation. On 2026-12-11 the owner accepted ADR-046 and ruled on ADR-047 as recommended:
"C1a A, C1b A, C1c A, C1d A, C2 B, C3 E, C4 B". ADRs are append-only, so both texts stay as written, each with a
dated note. This ADR records the rulings, what each starts, what is built with it and what still waits. It
accepts no spec and confirms no threshold.

**Decision.**
1. **ADR-046 accepted as written, and built.** `chain_key` sits beside `missing_key` in the register.
   `S4.gpu_hours` carries `chain_key: gpu_hours.chain`, and no other gate carries one. The register is rejected
   when `chain_key` comes without `missing_key` or holds a wildcard. The acceptance step compares the report's
   chain with the `stages` of the evidence map as sets (`_read_gaps` in `src/world2/eval/acceptance_report.py`),
   with ADR-046's reasons: a changed chain reads `pending` with "declared chain changed since the report: in the
   map only: <stages>; in the report only: <stages> (gpu_hours.chain, from <chain_source>)", an empty side
   written "none" and ", from <chain_source>" left out when the report names no source. A null chain and an
   absent key compare nothing. A chain that is not a list of stage names reads `pending` with the reason. When a
   chain was compared, the gate's `missing` block gains `chain` (`key` and the report's list); a block whose
   report holds no chain is as before.
2. **C1a, C1b, C1c and C1d: A.** `S4.registered_frac` (≥ 0.9), `S4.real_reloc_position` (≤ 0.10 m),
   `S4.real_reloc_rotation` (≤ 5°) and `S4.gpu_hours` (≤ 6 h) stay logged, with their limits marked
   `[estimate]`. Nothing is built. The limits wait for a second own place, which is in v1.1 (ADR-022).
3. **C2: B, built.** A gate may carry `control_key`: a dotted key, without a wildcard, in the same evidence
   source as the value. Its value must meet the gate's comparator and limit before the gate's own value is
   judged. It needs a numeric comparator. `S4.real_reloc_position` carries
   `control_key: arms.control_rendered.median_position_m`, the rendered control's median, and no other gate
   carries one.
   - The control meets the limit: the gate is judged on its own value, as before.
   - The control misses: `pending` with "control misses the limit: <key> is <value>, not <comparator>
     <limit>". For the stored `living_room` evidence that reads "control misses the limit:
     arms.control_rendered.median_position_m is 0.2316, not <= 0.1". The code knows no unit, so the reason
     carries none; the gate's text gives it.
   - The control is absent, null or not a number: `pending` with the reason, which names the key.
   - The gate's block gains `control` (`key`, and the value read when it is a number). The pages show the
     condition and, when the control holds the value back, the reason in the score cell.
   - The stored `living_room` acceptance report keeps `fail` at 0.2242. A report made again from the same
     evidence reads `pending` (0.2316 > 0.10).
   - D (a better search in `reloc_real`) waits until this place next gets GPU time. It needs its own ADR.
4. **C3: E, waiting.** The owner approved the Kaggle download of the `living_room` proxy v3 output on 2026-12-11,
   and it was made into the git-ignored evidence root (`out/kaggle/living_room/proxy-v3-full/`). The CPU check of
   C's order, whether 20 goals sample on this place, runs on it now. Its result will be recorded in a dated note
   under this ADR. If 20 goals sample, E is built (a stage setting such as `coverage_after_inflation`, which
   `configs/rollouts.yaml`, `configs/jepa_plan_eval.yaml` and `configs/blocked_motion.yaml` turn on). If fewer,
   B is next. Running rollouts through `jepa_plan_eval` on this place again (about 2.1 h on the free T4
   `[estimate]`) waits for the owner's word. Until one is built, A holds. Nothing is built for C3 here.
5. **C4: B, built.** A new logged gate `M2.settle_displacement`: milestone M2, `scope: scene`,
   `requires_stage: proxy`, evidence `{source: proxy_metrics, key: sim_sanity.moved.*, reduce: max}`, `<=` 0.05
   `[estimate]`, `binding: false`. The room and garden evidence maps override it to
   `{source: proxy_metrics, key: stages.proxy.sim_sanity.moved.*, reduce: max}`; an override replaces the whole
   reference, so it carries `reduce` too. `living_room` reads the top-level key, so its map needs no override.
   simroom is synthetic and reads `not in scope` ("scope scene: measured in real-scene reports"). A scene with
   no dynamic object selects no value and reads `pending`. No code changes. Inferred verdicts in reports made
   again: room fails (0.3844, object 11), garden passes (1.3e-05), `living_room` fails (1.4886, object 51).
6. **`S4.real_reloc_rotation` carries no `control_key`.** C2 rules on what the position gate reads. ADR-047
   names the rotation key as a possibility only. Its control passes (3.2456° ≤ 5°), so the gate would read as
   now. Adding it would be a second ruling the owner did not make.
7. **Order of the reasons that hold a value back.** The first that applies gives the reason:
   1. no evidence file, or a file that cannot be read;
   2. a count that is short or not read (ADR-043), checked once the file is read;
   3. no value, a value that is not a number, or no threshold;
   4. the control (this ADR);
   5. a changed chain, or a chain that cannot be read (ADR-046);
   6. the list at `missing_key` (ADR-045).

   The control goes before the chain and the list because, like the count, it says whether the method could
   measure at all. The chain and the list say whether the value is complete. No gate carries both today.
8. **Exceptions.** A gate exception changes the protocol, not these conditions. A value read under an exception
   has its control and its chain read from the exception's own evidence file. The control is compared with the
   exception's comparator and limit, which the register keeps equal to the gate's. No exception is registered for
   `S4.real_reloc_position` or `S4.gpu_hours`.
9. **Not decided here.** S4 is not accepted. Every S4 gate stays logged and no threshold changes. No binding
   flag changes. No stored report is made again on this branch: `make acceptance SCENE=living_room` is the
   owner's act, and room and garden are made again in a later evaluation task with a check record. A report made
   again at a later commit reads `M0.check_green` `pending` on room and garden until `make check-record` runs at
   that commit. ADR-021 and ADR-022 stay proposed.

**Stored evidence, read on the CPU on 2026-12-11.**
- `S4.real_reloc_position`: the stage's `real-reloc.json` under the evidence root holds a top-level
  `median_position_m` (0.2242) equal to `arms.real.median_position_m`, and
  `arms.control_rendered.median_position_m` 0.2316. `docs/results/living_room.json` holds the same two medians
  under `real_reloc.arms`. `docs/results/living_room.acceptance.json` stores the gate as `fail` at 0.2242, with no
  `control` block.
- `S4.gpu_hours`: the stored `docs/results/living_room.json` has no `gpu_hours.chain`, so nothing is compared. It
  reads `pass` at 2.2538, as stored.
- `M2.settle_displacement`: `docs/results/mipnerf360_room.json` and `docs/results/mipnerf360_garden.json` hold
  `stages.proxy.sim_sanity.moved`; the `living_room` proxy v3 metrics hold `sim_sanity.moved` (ADR-047 C4).

**Alternatives.**
- A control on `S4.real_reloc_rotation` too (decision 6).
- A unit in the control's reason. The register has no unit field, and the gate's text already names one.
- The control after the chain and the list. A value whose method misses on its own render says nothing about
  the capture, whatever the list says; the reason that comes first should say so.
- A `chain` entry in every `missing` block of a gate with `chain_key`. It would change the block of a stored
  report that has no chain, with nothing compared.

**Consequences.**
- No stored report, page or verdict changes on this branch. The stored acceptance reports carry no `control` or
  `chain` entry and no `M2.settle_displacement` row, and their generated blocks render as before.
- In reports made again: `living_room` reads `S4.real_reloc_position` `pending` and `M2.settle_displacement`
  `fail`; room reads `M2.settle_displacement` `fail` and garden `pass`. Both gates are logged, so no scene's
  status changes.
- ADR-045's limit (a) closes for reports that carry `gpu_hours.chain`. The limit ADR-046 keeps stands: a stage
  that gains or loses an accelerator after the report goes undetected.
- The limits of C4 B stand: rotation is not read (`moved` is the centre's distance), so a box that tips over in
  place passes, and a short drop onto the floor counts the same as a slide.
- Tests: `tests/test_gpu_hours_complete.py` (the chain), `tests/test_reloc_control.py` (the control) and
  `tests/test_settle_displacement.py` (the new gate), with the committed-register lines in
  `tests/test_gates.py` and `tests/test_s4_report.py`.

**To undo.** By a superseding ADR, part by part. Each part's field in `src/world2/eval/gates.py` and its reading
in `src/world2/eval/acceptance_report.py` and `docs_sync.py` do nothing for a gate without the key, so it may
stay with its unit tests or be reverted with them. No stored report needs a migration.
- ADR-046's check: as ADR-046's "To undo" states.
- C2 B: drop `control_key` from `S4.real_reloc_position` in `configs/gates.yaml` with its comment and, in the same
  commit, the tests that assert it on the committed register or on the stored evidence. Remove the sentences
  that state it from `docs/01` §6.5.2, `docs/03` §2 and §4.8, `docs/specs/S4-phone-capture.md` §6.5 and §6.7 and
  `memory/GLOSSARY.md`.
- C4 B: remove the entry, its `docs/03` §2 row, the two overrides and the test line in `tests/test_gates.py`, with
  `tests/test_settle_displacement.py`, in one commit. Remove its sentences from `docs/03` §4.8, S4-A8's state note
  and `memory/GLOSSARY.md`.
- C1 A and C3 E as ruled build nothing here, so there is nothing to undo.

> Note 2026-12-12 (decision 4, C3): the CPU check of C's order ran on the downloaded proxy v3 output, on `main` at
> `6e60200`, twice with equal output. With the coverage mask joined after inflation, the stage's seed 0 samples 2
> of 20 goals; seeds 1 and 2 sample 7 and 5; no seed of 0 to 99 reaches 20 (largest 9, mean 4.08). The same harness
> under today's order gives the stored diagnosis of ADR-041 (0.72 m² of free floor; seeds 0, 1 and 2 sample 0, 0
> and 1). Fewer than 20 sample, so E is not built and, by the ruling, B is next.
> A CPU sweep of B's setting followed on the unpatched code, two runs with equal output. `coverage_min_frac` at or
> under 0.006 samples 20 of 20 on seed 0. At 0.005 the planning grid keeps 20.52 m² (largest piece 7.36 m²), seeds
> 0, 1 and 2 sample 20, 18 and 20, 59 of 100 seeds reach 20, and executed A* reaches 20 of 20 on seed 0;
> `coverage_mask: false` keeps 33.16 m² and samples 20, 20 and 20. The price is measured too: at every setting that
> samples 20, 76 to 85 % of the free floor lies under the default cut of 0.1 (at 0.005, 15.81 of 20.52 m²). That
> open floor holds 62 Gaussians per m² below 0.3 m, against 1377 on open floor above the cut, so the mask is right
> that the capture saw it thinly; ADR-047's `[verify]` guess that furniture columns set the cut too high is not
> the cause on this place (a p90 over open floor only still blocks 61.2 % of it, against 64.2 %). Not measured:
> anything on the GPU, the frames the robot's camera gives from that floor, B together with C's order. Nothing is
> built for C3 by this note. B's two keys in `configs/scene/living_room.yaml` (under `rollouts` and
> `jepa_plan_eval`, kept equal), their docs and the GPU run (about 2.1 h `[estimate]`, on the owner's word) come as
> their own change, and whether a scene-file key is "the default configuration" of PRD §8 rule 1 is the owner's
> to say. Until one is built, A holds. The text above is unchanged; "runs on it now" was true when written.

> Note 2026-12-12 (decision 4, C3 B built): B is built on the CPU and not run. `configs/scene/living_room.yaml` sets
> `coverage_min_frac: 0.005` under `rollouts` and under `jepa_plan_eval`; `tests/test_living_room_coverage.py`
> holds, through `load_stage_config`, the two equal and every other committed scene, and `blocked_motion` on every
> scene, on the stage default 0.1. With the committed scene file read through `load_stage_config` and no patch, the
> stage's seed 0 samples 20 of 20 goals on the downloaded proxy v3 output and the planning grid keeps 20.52 m² free,
> twice with equal output (measured). `src/world2/eval/drive_breakdown.py` reads a pulled `jepa_plan_eval` run by
> where the robot drove: it drives each episode's stored actions again with the executor's rule, refuses unless that
> replay gives the run's stored values, and puts every position in floor the default cut keeps (A) or added floor
> (B, C2 and C1, the render check's bands); a block with no completed episode reads not measurable with null rates
> (ADR-043). A run whose metrics hold `replay_inputs` (`world2.replay-inputs/1`: the executor's fps and tubelet and
> the sha256 of the proxy's program and splats) is replayed with those and refused on a differing tubelet or proxy
> file, and reads `verified` true; a run without it is read at fps 12 and tubelet 2 with the proxy matched by commit
> and scene only, and reads `verified` false with `caveats` that say so. `jepa_plan_eval` writes that record, its
> only change; every stored output is unchanged; on the stored `living_room` run all four planning blocks read
> not measurable (20 of 20 skipped), with `verified` false, and the split there is trivial because that run
> predates the key. No GPU run was made and nothing is accepted. Two things stay the owner's: the word for the GPU run
> (rollouts through `jepa_plan_eval`, about 2.1 h on the free T4 `[estimate]`), and whether a key in a scene file is
> "the default configuration" of PRD §8 rule 1, or an opt-in setting under which a passing criterion is an exception
> with an accepted ADR (rule 3). Rollback: delete the two keys, and the breakdown's module and test with them. The
> text above is unchanged.

## ADR-049 — ADR-033 accepted: the browser viewer renders with Spark (accepted, 2026-12-12)

**Context.** ADR-033 (proposed, 2026-11-17) chose Spark as the browser viewer's splat library from a bake-off of
three candidates, and ended "Proposed: the owner may overrule it before v1.0". Two of its statements about the
runner-up PlayCanvas were not measured then. Its note of 2026-12-12 measured both on SimRoom, and neither holds as
written. With that note in hand, on 2026-12-12 the owner answered: "accept Spark for ADR-033". ADRs are
append-only, so ADR-033's text stays as written, with a note; this ADR is the acceptance. It accepts no spec and
confirms no threshold.

**Decision.**
1. **ADR-033's Decision is accepted as built.** The viewer renders with Spark: `@sparkjsdev/spark` pinned exactly
   at 2.4.0, with `three` 0.187.0 (`viewer/package.json`). The viewer reaches the library only through
   `viewer/src/render/backend.ts`, and `viewer/src/render/spark.ts` is the only file that imports it. Nothing is
   built or changed with this ADR: the tree of `f977b87` already is this decision.
2. **What the acceptance rests on.** The measured rows of ADR-033. Spark loads the room bundle (600,000 Gaussians)
   and SimRoom, blends Gaussians of different pieces in one depth order, draws in a headless browser, works offline
   under the ruling-17 CSP, comes under the MIT licence and shares the three.js scene graph. GaussianSplats3D does
   not load the room bundle and fails the blending check. The two reasons ADR-033 gave against PlayCanvas ("it
   renders only on demand", a bridge "through a private field") are not among the grounds: the note of 2026-12-12
   corrects both, and they are read with it. What still separates PlayCanvas is that it is a second engine with its
   own scene graph (ADR-033's table); the viewer's three.js overlays (boxes, names, grid) would need another path
   there, which that note names and did not check.
3. **What is not accepted.** S5 is not accepted. ADR-032 (bundle format) stays proposed. S5-A10 (frame rate on the
   reference device) still waits on the owner's bench: ADR-033's fps table compares candidates and is not a
   performance claim. No threshold tagged `[estimate]` is confirmed.
4. **S5-A12 reads met.** Its one unmet part was that ADR-033 was still proposed
   (`docs/specs/S5-browser-viewer.md` §6.1). The criterion asks that ADRs record the library choice and the bundle
   format; it does not ask that ADR-032 be accepted, and the row counted ADR-032 as met while proposed.

**Alternatives.**
- **Leave ADR-033 proposed until S5 is accepted:** not taken; the owner ruled on it by name.
- **Overrule it for PlayCanvas:** not taken. The note of 2026-12-12 removed two arguments against PlayCanvas. It
  made no case for it: no PlayCanvas `RenderBackend` with moving pieces and overlays was built or measured.

**Consequences.**
- "Proposed: the owner may overrule it before v1.0" in ADR-033 held until this date.
- A change of library from here is a new ADR that supersedes this one. Its cost is as ADR-033 states it: one
  adapter file rewritten against `RenderBackend`, and the bake-off run again.
- Rollback: that superseding ADR. This ADR changes no code, no config, no gate and no stored report.

## ADR-050 — Re-express directional colour in the aligned world frame (2026-12-14, implementation decision)

**Context.** The owner requested a separate colour fix before running a new JEPA chain. At `1f834eb`,
the similarity transform moved Gaussian centres, ellipsoids and cameras together while leaving the
view-dependent colour lobes in the old axes. The CPU renderer normally uses only the constant term.
A Cartesian-basis regression with a non-axis-aligned rotation, a scale and a translation failed on
degrees 1, 2 and 3 despite unchanged projected pixels.

**Decision.** For a change of coordinates x′ = s R x + t, s > 0, transform each real spherical harmonic
band so that evaluating the new coefficients at d′ gives the old colour at Rᵀd′. The direction is
from camera to centre. The constant term is copied exactly. Use double precision on a small, deterministic
spherical quadrature per transform, followed by one batched linear map on the coefficients. No change to
reconstruction training, the renderer, pose conventions, pixel intrinsics, opacity, or segmentation.
Per-object motion and S3 edits keep the existing world-fixed lighting convention. A viewer piece exported
in local coordinates needs the inverse frame change when keeping its directional bands.

**Boundary.** The proxy stage alone bakes the reconstruction into the world frame. Mark its PT output
`sh_frame: world2.world-sh/1` and refuse a second bake. Old proxy assets have no marker and remain
historical, because the absence of a marker cannot prove their frame. Rebuild from the original recon
source. Never patch a pulled proxy or reuse rollouts, features or weights across this change. PLY carries
the baked values, not an extra instruction to rotate them.

**Verification and rollback.** Check camera/colour equivariance, scale, inverse, PT and PLY, a negative
control for object moves and a full-SH CUDA render before using new RGB for learning. Keep historical
reports separate. To undo, revert the frame conversion and rebuild all dependent stages on a new run ID.
This decision changes no acceptance threshold or scene verdict.

## ADR-051 — Viewer device and direct SimRoom silhouette evidence (accepted, 2026-12-14)

**Decision.** The World2 owner chose the Apple M1 Pro MacBookPro18,3 and regular Google Chrome for PRD Q8.
Use the S5-A10 local benchmark and its existing targets. The first measurement is in
[viewer results](../docs/results/viewer.md). This choice does not approve any new numerical target.

The owner kept M3.silhouette_alignment binding. Require the saved `seg.npz` labels and an ID render of
the proxy geometry at the same saved cameras, object poses and robot poses, checked against the recorded
proxy video. Count the union for each visible object, including missed and extra objects. The earlier
comparison with analytic boxes and the M3 depth result answer different questions. An owner attestation
must identify the direct evidence file and hash. No IoU cutoff was chosen. Without a matching attestation
the gate remains pending. The [direct review](../docs/results/simroom.silhouette.json) found disagreements.

**Attestations.** The owner approved the three original recon v1 PLY files after Codex opened each
locally in SuperSplat 3.10.2 and reported the editor counts. `configs/attestations.yaml` records the
operator, approver and SHA-256 of each. Different bytes require their own review.

**Consequences.** Keep one viewer reference and compare only runs with a recorded bundle identity.
The silhouette decision provides no exception. To change either decision, record a new owner decision
and retain the old evidence.

### Implementation note, 2026-12-15 — scope of the C3 B comparison (ADR-048 and ADR-050)

The owner authorised one private free-T4 campaign after preflight, including a separate resume
comparison and the full 1,000 × 64 throughput workload. The owner explicitly permitted the
documented blur warning if registration and the other checks passed. The main model registered
552 of 610 frames against the required 549. All ten other checks passed. This permission applies
to those two clips in this campaign. No threshold or scope changed.

Keep the checked-in 0.005 cut and existing height policy for the fresh primary chain. The one CPU
sweep on proxy v3 produced 20 sampled and 20 reached goals on seed 0 under C3 B. The height filter
at the stage cut of 0.1 sampled 16. At 0.025 with height filtering, 16 of 20 reached the goal, using
less weakly observed floor. Keep this combination as a research comparison. The sweep uses true poses
and cannot supply M4. See the [one-room record](../docs/runbooks/living-room-verification.md).

The comparison keeps the old program, endpoints and predictions fixed, with a separate control for
common valid endpoints. Do not transfer IDs across reconstructions. Treat disagreements as hypotheses
for a physical survey. No acceptance criterion, release default ruling or second-room rollout follows
from this experiment. Preserve the first phone report and audit the new candidate separately.

### Evidence scope, 2026-12-15 — owner follow-up to ADR-051

The owner chose to leave the new living_room reconstruction pending. Codex opened its 600,000
splats in local SuperSplat 3.10.2. The SHA-256 is
`de211d07a8270e044fe4d8acfd539b7776c5b30379108481b23fd7874ffe7ae8`. No attestation is entered
for that file. The three approvals of the original recon v1 files stand.

The owner confirmed no separate physical measurements are available. Keep the first-room findings
simulation-only. The R sheet concerns the original v3 object's ID 20. It has its own key, separate
from the original edit on 64. Wait for an independently measured comparison that distinguishes
the variants before adding a second room or a viewer switch. No further GPU run was authorised.

### 2026-12-15 — Owner preference for heavy compute and local review

Default to [private Kaggle jobs](../docs/runbooks/kaggle-run.md#review-a-completed-run-on-a-busy-mac)
for heavy work. Use the M1 Pro for orchestration and lightweight review. The regular Chrome
reference measurement in ADR-051 stays on the Mac. This choice leaves the existing compute
budget and job approvals unchanged.

## ADR-052 — 360° first for installation, phones for scale (2026-12-16)

**Status.** Owner-directed product priority. The release allocation and acceptance plan below
are proposed. This revises the capture sequence in ADR-022. It leaves the dated decisions and
measurements in ADR-016, ADR-025, ADR-041, ADR-045, ADR-048 and ADR-051 intact.
2026-12-16 — [ADR-053](#adr-053--installation-and-pilot-exits-2026-12-16) proposes revisions to the release criteria.
2026-12-16 — [ADR-054](#adr-054--adr-053-accepted-installation-and-pilot-exits-accepted-2026-12-16) accepts the release allocation as ADR-053 revises it.

**Context.** A trained operator can cover a complex zone in one visit. Requiring every site
worker to carry the same camera would limit participation. The owner wants a managed 360°
baseline first and a phone path for broader adoption. The [four phone recordings](../docs/runbooks/phone-capture.md)
also show why staff need guidance. Only the fourth met the registration target in the initial
trials. Several conditions changed between takes. This is evidence about one room.

**Decision and proposed release mapping.**

- **v1.0, managed 360° installation.** Keep S1–S5, including the original S4 flat phone trial
  as a separate engineering control. Bring S6 and FR-H1–H7 forward from v1.1. A registered,
  stitched 360° video must independently pass the real-scene checks. Add FR-H9 for the metric
  check and the private site record. Use the method of S4 §6.6 on the installation now.
  Direct raw `.insv` reading (FR-H8) and learned operator masking stay optional in v1.1.
- **v1.1, guided phone capture at scale.** Insert [S6b](../docs/specs/S6b-phone-at-scale.md)
  after S6 to keep the existing spec IDs stable. Group K covers phone-only setup of smaller
  sites and targeted contributions against a reviewed revision. Separate calibration per
  device, explicit review, a fallback survey and rollback protect the baseline. FR-F4 still
  checks scale across places, FR-F5 requires a different place and FR-E6 measures planning
  after an edit. A second device at one place cannot satisfy FR-F5.
- **v2.0** retains S7 and S8. Few-view and generated scenes are separate from the evidence
  used to update a measured site. Physical robot execution stays outside every release.

**Consequences.** The current S4 guide and registration checks remain the flat path. Its fresh
phone preference applied to that trial. A flat Insta360 export cannot meet S6. The same place
can supply the two v1.0 comparisons with independent evidence. Keep every existing gate,
threshold, historical result and exception. Product checks in the [PRD](../docs/05-prd.md)
and [evaluation plan](../docs/03-eval-plan.md) add no binding entries to `configs/gates.yaml`.
The change authorizes documentation only. Private data, the independent survey on original v3
object 20, the hold on a second room and viewer variants, and GPU permissions remain as recorded.
No release, customer capture, contributor access, public hosting or spend was approved.

## ADR-053 — Installation and pilot exits (2026-12-16)

**Status.** proposed. No owner ruling yet.

**Context.** ADR-052 sets the capture order. The second-room hold limits the first trial,
the phone comparison missed binding checks, and the pilot could find no savings.

**Proposed changes and owner rulings requested** ([PRD Q10](../docs/05-prd.md#11-open-questions))

- **D1.** Set the independent survey of original v3 object 20 (date: owner to set).
  Keep the second room and viewer variants on hold pending a result that distinguishes the methods.
- **D2.** Confirm v1.0 as an internal installation of one measured zone in the existing living
  room, with the project owner as site owner. Treat C3 B as opt-in. Credit that depends on it
  requires a separately accepted exception under PRD §8. ADR-023 and ADR-024 already
  account for both exceptions under the §9 target of ≤ 2 `[estimate]`. C3 B would be the
  third. If granting it, would the owner accept missing that target or change it by ADR?
  Commercial work waits for a paid contract and model and dataset licence checks under ADR-027/028.
- **D3.** Allow a complete, protocol-compliant pilot with a recorded negative decision to
  satisfy FR-K8. Missing evidence leaves exit open. Confirm the Q17 restart rule after
  a safety failure. Keep the failed pilot on record and ineligible for exit. Require a
  recorded cause, verified fix and owner authorization before a new pilot. Judge it on
  its own evidence without pooling results. Expand only at the agreed quality, completion
  and timing, with fewer visits per assignment and lower cost per verified outcome.
- **D4.** Require a report of A* before and after an edit on identical pairs in v1.0
  (FR-E8, S3-R13/A13). Keep latent comparison with the frozen predictor in v1.1 (FR-E6).
- **D5.** Should S4 remain a v1.0 requirement? Recommend keeping it. [f1214](../docs/runbooks/living-room-verification.md#10-acceptance-and-next-decisions)
  cannot close S4. It failed `M1.resume_psnr` (0.33380 dB) and `M2.mask_iou` (0.49436).
  Diagnose and fix both before requesting another complete flat phone-chain run. That run
  must pass M1–M4 on unchanged code. The prior 3.0707 h across seven GPU stages is a
  cost guide only. No run is authorized.
- **D6.** How should v1.0 handle P0 FR-E3? The worst view reached 37.81 dB against
  40 dB `[estimate]`. The logged locality miss leaves the requirement open.
  - **Fix.** Correct the edit and show the worst view meets the target on remeasurement.
  - **Exception.** Accept a scoped exception by ADR with the measured miss, rationale and
    residual risk. Keep the failed result visible.
  - **Defer.** Name a later release by ADR and revise the v1.0 exit and locality claim.
- **D7.** How should v1.0 handle P0 FR-C5? The S2 exit is `open` (ADR-035). For any
  option, settle the 4.0 h ceiling’s unit and record the outcome. The run used 2.2444
  session wall hours (within budget) or 4.4889 allocated GPU-hours (over budget).
  - **Fix.** Seek approval for a new plan and budget, correct the head and demonstrate
    the S2 §6.6 keep criteria on untouched episodes.
  - **Exit decision.** Record retirement and re-localisation by ADR with paired evidence
    meeting §6.6, or accept a documented exception by ADR specifying the shortfall and risk.
    Current evidence falls short because `nohead` reached one fewer goal.
  - **Defer.** Name a later release by ADR, revise the v1.0 exit and document the
    blocked-motion limit inherited by S4.

**Consequences.** Review the proposed zone definitions and opening tolerance under Q11 and
the pilot protocol under Q17. Revisit the provisional S6 compute target after rehearsal.
An increase needs an ADR. A negative pilot keeps managed installation in place.

**Unchanged.** Separate S4 and S6 evidence, all other release requirements, existing gates,
thresholds, results, exceptions and permissions stand. No survey, capture, transfer, compute,
spending, field expansion or release is authorized here.

> Note 2026-12-16 (accepted): the owner accepted the recommendation on each of D1–D7 (ADR-054):
> "accept as recommended, yes to a third exception, then commit". The text above is unchanged and
> its status line stays as written. D1 still needs its date. ADR-054 also records two points this
> ADR left out: the link between D5 and C3 B, and two further ADR-035 routes for D7.

## ADR-054 — ADR-053 accepted: installation and pilot exits (accepted, 2026-12-16)

**Context.** ADR-053 asked the owner to rule on D1–D7. The review of its second draft gave one
recommendation per item and asked for a date for D1 and a yes or no on a third exception. On
2026-12-16 the owner answered: "accept as recommended, yes to a third exception, then commit".
No date came with the answer. ADRs are append-only, so ADR-053 keeps its text and gains a note.

**Decision.**

1. **D1, object 20 survey.** Accepted, with the date still to be set by the owner. The second
   room and the viewer variants stay on hold until the survey of original v3 object 20
   distinguishes the methods and the owner lifts the hold.
2. **D2, v1.0 installation.** v1.0 is an internal installation of one measured zone, the existing
   living room, with the project owner as site owner. C3 B (`coverage_min_frac` 0.005 for
   `living_room`) counts as opt-in under PRD §8. **The owner accepts it as a third exception.**
   - v1.0 results on the living room may be credited while depending on C3 B, for the S4 flat
     control and for S6. Each report that does so names the setting and this ADR.
   - It excepts the configuration only. `M4.planning` keeps its threshold and its 20 completed
     goals, and every other gate applies unchanged. No other scene or release is covered.
   - It goes past the PRD §9 target of ≤ 2 ADR exceptions `[estimate]`. The owner accepts that
     miss. The target keeps its value and is reported as missed once a credited result uses C3 B.
   - Nothing is credited today. f1214 used C3 B and still fails two binding gates.
     `configs/gate_exceptions.yaml` gets no entry: it binds a gate to another protocol, and no
     gate's protocol changes here.
3. **D3, pilot exit and restart (Q17).** A complete, protocol-compliant pilot with a recorded
   negative decision can close FR-K8. Missing evidence leaves exit open. A pilot with a safety
   failure stays on record and never closes FR-K8. A new pilot needs a recorded cause, a verified
   fix and owner authorization, and is judged on its own evidence without pooling. The rest of Q17
   stays open.
4. **D4, edit reports.** The paired A* report (FR-E8, S3-R13/A13) belongs to v1.0, without a
   threshold or gate. The latent comparison with the frozen predictor (FR-E6) belongs to v1.1.
   Before the FR-E8 report is relied on, a small CPU study measures how grid resolution and
   inflation affect door-width passages. Changing the planner remains a separate code decision.
5. **D5, S4 stays in v1.0.** Diagnose the f1214 misses, `M1.resume_psnr` (0.33380 dB against 0.10)
   and `M2.mask_iou` (0.49436 against 0.50), before anyone requests another run.
6. **D6, FR-E3.** Inspect the worst view of the room demo first (37.81 dB against 40 dB
   `[estimate]`). If that finds a cheap fix, fix it and measure again. If it does not, a documented
   exception is accepted for that demo, effective when a dated note here records the finding and
   the remaining risk. FR-E3 stays open until then, and the failed value stays visible.
7. **D7, FR-C5.** A documented exception is accepted for v1.0. Detection misses the keep limits
   (pooled recall 0.2741, precision 0.0851, reverse recall 0.0) and the head is not retired either.
   The default stays: `blocked_correction: head`, `cem.blocked_weight: 2.0`. The remaining risk is
   that the planner's position estimate can count motion the world refused, and S4 inherits it.
   The S2 ceiling of 4.0 h is counted in session wall hours, as its plan did. S2 used 2.2444 h, so
   S2-A9 is met.
8. **Q11, opening tolerance.** The ≤ 2 cm limit stays an unproven `[estimate]` until rehearsal.
   Q11's export, walk, camera height and reference questions stay open.

This answers PRD Q10. The release allocation of ADR-052, as ADR-053 revises it, is accepted with it.

**Two points ADR-053 left out.**

- **Keeping S4 probably means using the C3 B exception.** On f1214's reconstruction the default
  0.1 cut leaves 0.15 m² of free floor after inflation and C3 B leaves 14.16 m². All 896 recorded
  positions of its primary planning run lie outside the floor the default keeps
  ([verification record](../docs/runbooks/living-room-verification.md#8-learning-planning-and-re-localisation-on-the-candidate)).
  Another run on the same recording would probably need C3 B too. D5 and D2 are therefore linked.
- **D7 had two more routes.** ADR-035 ("Paths out of `open`") also names a larger evaluation set
  to resolve the one-goal difference, and a retire condition based on a paired interval instead of
  "not worse". The measured difference `nohead` − `head` is −1 goal of 80, with a 95 % interval of
  −4 to 2, so the data do not separate the arms.

**What is not accepted.** No spec (S2, S3, S4, S6 and S6b stay unaccepted), no `[estimate]`
threshold, and no ADR that was proposed before, ADR-035 included: only its ceiling unit is settled.
No survey, capture, transfer, GPU run, spending, field expansion or release is authorized. S4 and S6
keep separate evidence, and commercial work still waits for a paid contract and licence checks
(ADR-027/028).

**Alternatives.**

- **Refuse the third exception and keep the target of ≤ 2:** not taken. With S4 kept, the flat
  control would probably have no creditable planning result on the existing recording.
- **Move S4 to a later release:** not taken. The flat control tests the pipeline separately from S6.
- **Plan more S2 work, through either route above or a retrained head:** not taken for v1.0. Each
  needs a new plan and GPU budget. Both stay available.

**Consequences.**

- v1.0 still needs the object 20 date, the D5 diagnoses, the D6 inspection, the door-width study,
  the FR-E8 report and an S6 run with its own authorization.
- Rollback: an ADR that supersedes this one. This ADR changes no code, no config, no gate and no
  stored report.

## ADR-055 — Repository visibility is not a release (accepted, 2026-12-17)

**Context.** ADR-026 says "the repository stays private". On 2026-12-16 a check before a push found
`shengvic/world2` public on GitHub, and the push was held. Asked, the owner said on 2026-12-17: "I
made the repo originally private but changed to public occasionally due to limit free minutes of
github private". CI runs the full suite on two Python versions plus the viewer job, on every pull
request and on every push to `main`. The owner was given three options: correct the record, make
the repository private before the push, or push with no record. The owner chose the first. ADRs are
append-only, so ADR-026 keeps its text and gains a note.

**Decision.**

1. **Visibility is the owner's setting.** The repository may be public or private on GitHub, and
   the owner may switch it for CI minutes. This supersedes one clause of ADR-026, "the repository
   stays private", and nothing else in it.
2. **Visibility is not a release.** No release is public and no licence is chosen. A public release
   still needs what ADR-026 lists: an ADR, a licence, a sanitising pass over history and docs, a
   licence check on every model and dataset shipped or shown, and no own-place data.
3. **No image or raw data of the owner's place goes in git.** This is ADR-025 unchanged: no frame,
   splat, render or thumbnail, and results pages for the place carry numbers only. Every commit is
   written as if anyone can read it, because at times anyone can.

**Evidence (read on 2026-12-17).**

- GitHub reports the repository as public, created 2026-11-02, with 0 forks and 0 stars. The events
  feed shows one public event, at creation. It keeps a limited window, so it does not record when
  the visibility was switched.
- Already on `main`: the numeric living-room results (`docs/results/living_room.md`, `.json` and
  `.acceptance.json`), the scene and evidence configs, the phone-capture documents and eight
  living-room kernel folders.
- A scan of the 462 commits behind the two branches about to be pushed found no token or key
  pattern, no credential file, and no image, video, splat or weights file except 28 PNG files of
  the two Mip-NeRF 360 benchmark scenes under `docs/results/`.
- Five commits of 2026-11-16 to 2026-11-18 hold a home-directory path with a local user name. The
  tree no longer has it, and `tests/test_repo_hygiene.py` keeps it out. Commit metadata carries the
  authors' names and email addresses, as in any git history.
- Not done: the sanitising pass over history and docs, and the licence check on models and
  datasets. ADR-026 asks for both before a release, and no release is made here.

**Consequences.**

- Anyone may have copied the repository while it was public. Setting it private later does not
  recall a copy.
- With no licence, nobody is granted the right to reuse the code. GitHub's terms still let other
  users view and fork a public repository on GitHub `[verify]`.
- PRD Q14 keeps its default: research-only model licences are acceptable while no release is
  public. The repository holds no model weights. This is the orchestrator's reading, and the owner
  has not ruled on it.
- The benchmark PNG files are shown to anyone while the repository is public. The licence of the
  Mip-NeRF 360 dataset has not been checked for that `[verify]`.
- `CLAUDE.md` and PRD Q9 now say this. Other documents say "no release is public", which stays
  true. `README.md` and `CLAUDE.md` still call world2 open-source: that remains the aim.
- Rollback: the owner sets the repository private, and an ADR supersedes this one. This ADR
  changes no code, no config, no gate and no stored report.

**What is not accepted.** No release, no licence, no public hosting of any world (ADR-025, S5-R12),
and no spec.

**Alternatives.**

- **Make the repository private and cut CI minutes** (for example `make check-fast` on pull
  requests and the full suite on `main`): not taken. It stays available.
- **Push with no record:** not taken. The documents would say private while the repository is
  public.

## ADR-056 — Phone repairs and room edit evidence (2026-12-17)

**Status.** Engineering record of the requested work under ADR-054 D4–D6. This records
the finding required by D6. It conveys no new owner approval, release, threshold, run
authorization or change to a stored verdict.

**D5, the two phone failures.** The [17 December checks](../docs/results/living_room.repair.md)
use the f1214 solve. The old chain remains closed. Enable two options for `living_room` only.

- **Restart.** The saved logs first differ at step 2,200. They lack the intermediate
  checkpoint and gradients. In a private T4 replay with the original code, the first measured
  difference occurred in the input gradient of the SSIM image-product convolution at step
  2,001. Its incoming gradient matched. Repeated identical inputs also exposed unordered
  gsplat pixel and direction gradients and occasional differences in CUDA multinomial draws.
  Restoring more checkpoint fields alone would leave those differences. With
  `recon.ordered_gradients`, use deterministic cuDNN, separate contributions before
  reduction and sample refinement indices from the restored CPU generator. The three
  shared-prefix gaps and independent interrupted gap were all 0.00000 dB at step 7,000,
  within 0.10 dB. The original maximum was 0.33380 dB. The extra tile storage and training
  time are costs. Repeatability was measured on this T4 stack only.
- **Boxes.** The f1214 fitted median was 0.49436 before support moved five boxes and
  dropped the exported median to 0.47215. Preserving the old fit alone misses 0.50.
  With `proxy.mask_guided_support`, use bounded fitting with a variable bottom for elevated
  boxes and check support proposals against the member masks before applying them. Resolve
  equal-sized lift groups by ascending root ID. The fitted and exported medians both reached
  0.55904 on the same 79 objects and 0.53420 on the 84 objects from the new reconstruction.
  With no support check, the latter export ended above the rest speed limit. Checking
  proposals can fix a formerly movable box in place. Object IDs stay local to a reconstruction.
  Recheck downstream geometry, naming, motion and planning. C3 B remains an exception.
- **Scope and reversal.** Disable both options in a separate workspace for the old methods.
  A mode change needs a fresh reconstruction. The stable lift order applies to all scenes.
  Reproduce historical runs with their original sources. The new PLY has no attestation.
  Evidence through proxy cannot close S4 or replace either earlier phone report.

**D6, dated finding and remaining risk, 17 December 2026.** The FR-E3 exception in
ADR-054 D6 takes effect for the original `mipnerf360_room` demo `-s3demo-v2` only
(move 26 and remove 18). [The T4 replay](../docs/results/mipnerf360_room.edit-comparison.md#worst-view-fr-e3)
matched all 24 views. **View 8 fails at 37.81034 dB against 40 dB** `[estimate]`.
Views 0 and 2 also miss. Foreground proxy 10 covers all 446 projected pixels of 26
in view 8. The rendered edited proxy mask is empty before and after, although the
real splat of 26 is visible. Moving 26 alone reproduces the loss. Removing 18 alone
scores 71.34 dB with the same exclusions.

No inexpensive correction survived the controls. Clamping RGB did nothing.
Refitting all 67 boxes improved mask agreement but left view 8 at 37.81042 dB and
reduced the minimum to 33.88563 dB. Excluding a view, enlarging the scored exclusion
to follow the splat, or leaving assigned Gaussians behind would change the experiment
or the edit contract. Retain the demo, the failed logged gate and the 40 dB target.
The remaining risk is visible tearing, misplaced appearance and residual geometry
when ownership and occlusion disagree. The residue ratio is 0.894. Future edits need
their own checks. Better foreground geometry and separation remain open.

**D4, paired A* report.** The [CPU door study](../docs/results/door-width.md) came first.
For an 82 cm opening the production 10 cm grid admitted 0 of 40 placements. At 5 cm
with the same margin it admitted 40 of 40. Keep the planner unchanged. A refusal does
not establish physical impassability. The [paired report](../docs/results/mipnerf360_room.edit-comparison.md)
uses the same 20 frozen requests on both settled layouts. The robot reached 15 then
16 goals. Two initial plans changed, none were refused and only request 6 changed
reach status. Removing object 18 alone reproduced all after-drive records. FR-E8 has
no new gate or minimum. The frozen-predictor comparison remains separate (FR-E6).

## ADR-057 — Check the living-room floor before metric scaling (2026-12-18)

**Status.** Engineering change for the owner's floor repair. The gate definitions,
the planning draw and the opt-in scope of ADR-054 D2 stay fixed. The owner left the
r1217 PLY review pending.

**Evidence.** In [r1217](../docs/results/living_room.r1217.md) one RANSAC candidate
cleared the Gaussian support threshold. It left 22.17% of sparse points below the
floor and placed 67 of 88 preliminary boxes outside the room. The old code emitted
a warning and used the plane anyway. The [paired replay](../docs/results/living_room.floor.md)
compares the same reconstruction, cameras and masks. The corrected estimate puts
0.89% of tracks below the floor. Five held-out folds gave 0.86% in aggregate.

**Decision.** Enable `proxy.verify_floor_candidate` for `living_room` only. A
`points_below_floor` warning on usable sparse tracks triggers a comparison before
alignment. Require the sparse fit to clear the warning, retain camera clearance and
identify a separate lower surface. Check the width of the central tracks in both
in-plane directions. Confirm the height peak on tracks held out of a second fit.
The [peak criterion](../docs/01-architecture.md#63-proxy) is a heuristic for rejecting
diffuse clutter. Preserve both diagnostics and the decision, including rejected
alternatives. Retain the existing fallback when no candidate qualifies. To roll back,
remove the scene flag and rebuild from recon.

**Consequences.** The camera-height prior still sets scale. The corrected proxy
changes the coordinate frame, room, boxes, IDs and planning grid. Regenerate downstream
evidence for that proxy before crediting it. The private CPU worker measured median
IoU 0.55996 at fit and export and 13/82 CLIP labels. Duplicate crops limit the meaning
of that count. The [sampling audit](../experiments/goal_sampling.py) explains both
18/20 draws under C3 B (0.005). The two original sparse skips used 93 of 100 attempts
on pairs over 3 m apart. No seed, attempt budget, distance or completion criterion
changed. ADR-043 still requires 20 completed drives.

## ADR-058 — Complete the living-room goal draw before planning (2026-12-18)

**Scope.** The owner requested 20 sampled goals and a new full S4 run. This
engineering change applies to `living_room` only. The previous campaigns and
the [floor comparison](../docs/results/living_room.floor.md) retain their original draws.

**Evidence.** The two corrected r1217 grids have 170,628 and 166,864 eligible
ordered pairs with C3 B (0.005, ADR-054 D2). Both seed-0 draws filled 18/20
slots. The 50-attempt limit can exhaust a request even with abundant eligible
pairs. Changing the seed or the floor cut would make the comparison less useful.

**Decision.** Enable `jepa_plan_eval.fill_missing_goals` on the living room.
Run the whole original draw first. Keep the first occurrence of each ordered
pair at its original index with its heading, yaw and path. Fill skips and
later duplicates in index order, uniformly without replacement from remaining
eligible ordered pairs. Continue the seeded generator. Select pairs before
drawing the new yaw offsets. Check A* paths on the same inflated grid.
The headline and all ablations receive one shared panel before any drive.
No controller, learned score, A* drive outcome or coverage strength beyond
the configured cut influences selection.

**Consequences.** Distinct pairs can share endpoints. The new draw differs
from sampling with replacement when a pair repeats. A shortage leaves real
skips. The 1–3 m inclusive band, seed 0, ±0.8 rad yaw, 0.5 m success radius,
20 completed episodes and 50% success threshold remain in force (ADR-043).
The 0.1 coverage control still has zero qualifying pairs on both corrected
grids. The frozen S2 evaluation, fixed pairs and rollout sampling retain their
protocols. Remove the scene flag to restore the old draw. The owner left
review of the new PLY pending.

**Verification, 2026-12-18.** Both corrected r1217 seed-0 draws now supply
20 distinct pairs. [The fresh T4 run](../docs/results/living_room.r1218.md)
had 20 pairs in its original draw and reached 17 of them. Across 100 seeds
on each of the three grids, comparison with the archived sampler found
5,751 unchanged episodes and 249 filled slots. Each grid gave 100 complete
sets. The 0.1 cut still admitted no pair. The optional offline check matches
the saved proxy hashes, counts and full-precision route inputs to the draw.
No score enters the sampling decision.

## ADR-059 — Depth-assisted planar localization for real photos (2026-12-18)

**Request.** Diagnose the three r1218 navigation misses, fix real-photo
localization and keep the new PLY review pending. The scope is one component
on the same private capture. Preserve the full campaign and its score.

**Evidence.** The paired T4 trace reproduced all 40 rendered grid outcomes.
The first 0.30 m and 15° pass increased position error for 31 starts. For
12 the remaining grid could no longer reach the 0.10 m tolerance. By the
third pass that count reached 31. The old search could trade translation
against yaw to reduce pixel error even on its own renders.

**Decision.** Enable `reloc_real.search: sift_depth` on `living_room` only.
Use the rendered controls to choose the method as proposed in ADR-047 C2.
Keep the owner's ADR-048 C2 B rule. The real median is judged against
0.10 m only if the rendered control meets that limit. Yaw remains a
separate logged 5° test. A correct start should stay within both bounds.
The real-photo stage and navigation continue to have separate searches.

Use mutual SIFT matches and map depth to fit a bounded planar correction.
Verify each proposal against the observation by rendering it. Keep the last
verified pose if support runs out. Count every start, including abstentions.
The solver never receives the scoring pose, start offset or reference colour
fit. Include the method version and parameters in the record and resume key.
Removing the scene override restores the grid.

**Evaluation plan fixed before photo results.** Use the r1218 source plus
the six files identified by `reloc.48030318fbd77777`. Compare against the
same 40 views with the same start offsets. For the separate judgment exclude
those 40 indices from the 71 reconstruction validation views. Use the remaining
31, seed 0, the same offset distribution, all three arms and fresh workspaces.
Keep the two panels separate. They cover one place and use COLMAP poses as
references. Neither measures absolute localization in a surveyed room.

**Navigation scope.** Check the original four arms by replaying their
recorded actions. Additional steering and clearance trials are diagnostic.
Keep the sampled pairs, planner, occupancy grid, prior reports, thresholds
and attestations unchanged. The PLY and shared silhouette reviews remain open.

**Verification, 2026-12-18.** The frozen solver passed 160 rendered trials
on the original 40 cameras. The [private T4 measurement](../docs/results/living_room.localization.md)
then gave median position and yaw errors of 1.64 mm and 0.017° on those
40 photos and 1.50 mm and 0.010° on the remaining 31. Every photo and
both controls met both limits. Separate evidence maps passed the logged
checks and verified against their sources. The arithmetic uses local
agreement with COLMAP. The six-file solver snapshot, all seven jobs and
their 15 verified outputs are recorded in the [numeric comparison](../docs/results/living_room.localization.json).
The original planner and true-pose control both reached 17/20. Turning
before moving reached 20/20 in an isolated A* trial. Removing the extra
planner clearance recovered goal 18 but raised blocked moves from 29 to
83 across the six affected routes. Neither intervention changed production.

**Additional checks, 2026-12-18.** A second paired navigation job kept the
clearance and shortened only obstructed intermediate targets. Its six control
drives agreed with the earlier control in every recorded field except time.
Blocked moves fell from 29 to one. The same three misses remained. Keep the
margin and the existing navigation score. A separate private CPU job
reproduced all 71 T4 photo and camera hashes. Together these checks bring
the record to eight T4 jobs, one CPU job and 17 verified outputs.

## ADR-060 — Constrain the first CEM action at room bends (2026-12-18)

**Request.** Reach 20/20 with the planner, run full S4 on Kaggle T4 and
keep the new PLY review pending. Leave the original records in place.

**Evidence.** On r1218, goals 3, 4 and 18 failed even with the true pose.
Removing the planner's extra clearance increased blocked moves. Shortening
obstructed intermediate targets cut blocks but left all three misses.
The [steering control](../docs/results/living_room.localization.md)
showed that each bend could be driven within 80 frames if the robot first
turned far enough. The controller could reverse repeatedly while trying to
follow a target beyond the bend.

**Decision.** Enable `jepa_plan_eval.route_guidance` for `living_room` only.
Use the known start, heading, map and issued commands to constrain the first
action of each CEM sample before prediction and scoring. The guide checks
clearance throughout a segment against the existing inflated drive grid.
Keep each intermediate frame in that corridor and reserve time for turns and
straight legs to a point inside the goal radius. Prefer the path on the
extra-margin grid. Check snapped endpoints and try clear shortcuts on the
drive grid if that path is unsafe or too long. If the forward route exceeds
the budget, allow reverse travel along it only when that fits. Keep every
episode, including over-budget routes. A refusal retires the nominal track
and leaves the existing recovery logic in control.

The command track assumes the differential drive executes its commands. It
receives no simulator position updates. The model still ranks the resulting
sequences using the latent, pose, heading, collision, blocked and action
costs. Execute its winning first command unchanged. The scoring estimate
still uses the pose head, commanded yaw and rendered corrections every five
decisions for the headline. The three ablations change only their existing
settings. All four share the same route constraint. Removing the scene key
restores unguided CEM. The separately executed A* baseline stays unchanged.

**Evaluation.** Compare the fixed r1218 checkpoint and all 20 original
pairs first. Separately run the chain on a fresh reconstruction at seed 0
with ADR-058 sampling, ADR-059 real-photo localization and C3 B. Keep the
original 0.50 m radius, 40 decisions of two frames each at 12 Hz, 0.10 m
extra margin for scoring, coverage mask, and binding and logged checks.
Replay the commands independently and count actual choices. Run the direct
turn-and-advance command alone as a geometric control. A result shared by
that control demonstrates route feasibility. It cannot establish a gain
from learning alone or certify physical clearance.

**Paired check.** The private T4 comparison on r1218 improved 17/20 to
20/20. Goals 3, 4 and 18 reached 0.3977, 0.4054 and 0.4610 m. No success
regressed. A* still reached 17/20. Independent replay recovered all 490
guided commands, with 448 decisions offering alternatives and 382 choices
different from the direct command. There were no blocked frames. Choosing
the direct command on every step also reached 20/20 in 346 decisions.
The route constraint suffices on this panel. The model chose more steps.
This is a result for the hybrid planner. The original closed-loop
measurements and new results remain separately attributable.

**Numerical follow-up.** On t1218 seed 22, goal 13, a submicrometre
residual grew across consecutive short, straight legs. One of ten synthetic
rankings spent a full decision correcting it and missed. Centre the final
short advance by steering through twice the bearing error when the lateral
error is already within tolerance and the turn fits. Midpoint integration
then points the average displacement at the waypoint. This uses the same
command and time limits. A synthetic regression reproduced the extra turn
at one, two and three frames per decision.

For seeds 0–29 the correction brought the t1218 kinematic stress result
from 5,999 to 6,000 successes in 6,000 drives. On r1218 the count stayed
at 5,922. Eight of 600 routes had estimated continuations longer than the
budget. Keep those cases in the totals. These tests used direct, speed,
steering and random rankings without the predictor. The correction came
after the full run started. Preserve its source digest and check the
changed guide separately against the same checkpoint and commands.

**Full comparison.** The [t1218 run](../docs/results/living_room.t1218.md)
registered 551/610 frames. All four variants reached 20/20 on the same
draw with zero blocked frames. C3 B provided 18.36 m². The default cut
allowed no pair. Direct kinematic commands reached 20/20 in 382 decisions
against 491 for the headline. Goal 15 ended at 0.49999999965033604 m with
17 decisions left. Use the measured strict result, disclose its sensitivity
and count no extra commands. The full run has 21 binding passes, no failures,
two pending reviews and the existing SimRoom depth exception. The new PLY
stays pending. Keep all earlier evidence intact.

**Checks after submission.** The short-leg correction never triggered on
the 100 saved drives. Both Python versions reproduced them. A separate
T4 job compared the frozen and corrected projectors on all 196,608 first
commands of a fresh 20-goal evaluation. None differed. All 20 drives
succeeded again, though the predictor selected different sequences on
16. ADR-062 records the mode difference uncovered by that comparison.

## ADR-061 — Compare ambiguous first depth fits with nearby views (2026-12-18)

**Evidence.** On t1218 the ADR-059 solver passed the photo medians but
missed one real photo and a different rendered control at the per-view
limits. A T4 diagnostic reproduced both. On photo 42 only 7/25 matches
agreed with a move to an axis bound. It improved the RGB score but
increased the position error from 19.23 cm to 52.42 cm. On rendered
view 35, 421/458 agreed on a correction that barely translated the
camera. Position error stayed at 10.15 cm.

**Decision.** In depth search version 2 retain the four axial probes
for a failed first fit with some matches. Also try them for a verified
improvement with remaining image error when fewer than half the matches
agree or translation is under 10% of the search half-width or reaches
that half-width. Keep the best verified fit, including the original,
by RGB error. Preserve the offset distribution, minimum six inliers,
search bounds, score, pose isolation and logged thresholds. Include
version and settings in the resume key. Navigation keeps its own search.

**Verification.** The [private T4 checks](../docs/results/living_room.t1218.md#real-photos)
recovered both cases. Treat the paired 40 views as development data.
On the other 29 t1218 views 27 met both limits, with 1.38 mm and 0.0109°
medians. One view supplied zero matches. The other had at most five
inliers with all retries. Both kept the starting pose and count as misses.
The two controls passed all 29. On r1218 the same version kept all 40
paired and all 31 remaining views inside both limits. The maps use the
same capture. Keep t1218's original report on version 1 separate.

## ADR-062 — Preserve predictor mode through validation (2026-12-18)

**Problem.** A T4 repeat with the same checkpoint, map, headings and
planner settings reached all 20 goals but took 512 commands. The full run
took 491. Its first blocked-motion probability differed on every route
even though all 20 initial commands were the same. The first call to
`horizon_curve` entered with an evaluation model and returned a training
model. The pose and blocked-head checks used the same unconditional reset.
The predictor had zero dropout. Training mode selected unfused attention.

**Isolation.** With identical input projections the first transformer layer
differed by up to 0.000942. On all 20 starts, training mode reproduced the
full stage's first probabilities and evaluation mode reproduced the direct
checkpoint repeat. Disabling optimized attention in evaluation mode matched
training mode on all 27 paired comparisons. On goal 0 the best six-command
plan changed on decision three. The executed command changed on decision
four. The exact candidate comparison and repeated neural inference answer
different questions.

**Decision.** Restore the incoming training flag in a `finally` block
around each metric calculation. Use the loaded model in evaluation mode
for planning. Keep the original unguided stage's unfused attention for
the critic and planner only. Restore the prior PyTorch setting even on
failure. An initial fix without that compatibility change moved the S2
wrong-action critic energy by 0.000000060. Preserving just the critic
still shifted mean drift by 0.000000008. Both original numeric regression
tests passed when both calls used the historic calculation. No reference,
tolerance or gate changed. The training checkpoint is saved before these
curves run.

**Control on the original routes.** Use a new unguided run for the paired
comparison. The control and the guided trial both loaded the same r1218
checkpoint directly into evaluation mode. All 20 routes, headings, budgets,
CEM settings and executed A* results matched. Only guidance differed.
The new control reached 17/20 with 362 commands and 30 blocked frames,
again missing 3, 4 and 18. It took different actions from the archived
stage on 17 routes. Both Python versions independently replayed the
control and the guided result. The archived results remain unchanged.

**Verification, 2026-12-19 local time.** A private T4 job repeated
`jepa_plan_eval`, `reloc_real` and `eval` with the t1218 upstream stages
and the corrected code. All four planning variants entered and left in
evaluation mode. Each reached 20/20 with zero blocked frames. All 512
headline commands and the prediction traces matched the independent
evaluation-mode run. Excluding timings, all 20 episode records agreed.
The repeat used 2,053 commands across 80 drives. Six finishes were within
a micrometre of the threshold. High-precision integration of the logged
commands confirmed all 80 successes, including goal 2 after 39 commands.
A fresh photo cache reproduced all 120 version 2 rows. Independent
acceptance retained 21 passes, no failures, both pending reviews and the
depth exception. The PLY review remains pending. Preserve the original
full run separately from this repeat. The latter reuses reconstruction
and training. The subsequent unguided S2 compatibility change leaves the
verified guided branch unchanged.

## ADR-063 — Fit SimRoom box surfaces before assigning Gaussians (2026-12-19)

**Scope.** This is an implementation decision for the synthetic scene. ADR-051 still
requires an owner decision on the exact direct review. The PLY review stays pending.

**Problem.** At 20 cm spacing, the coarse masks include the edges of broad splats.
Optimising the projected outline expanded the cabinet and the desk lift included
chair samples. Removing structural points before lifting also dropped furniture
samples along floor and wall planes. Changing ownership alone left 10 missing masks
on the original 64 poses.

**Decision.** Enable `proxy.fit_surface_boxes` only for SimRoom. The sampler puts local
+Z along the outward surface normal. Recover each supported floor-standing box from
a connected top, side normals and opposing planes. Require support on all six faces,
observations in several views and a majority of the group's seeds. Resolve competing
groups by support and retry residual groups once. Merge a second group only when
every seed lies on that fit and its cameras are disjoint. Preserve surviving IDs.
Leave incomplete fits to the bounded geometric refiner. Real reconstructions lack
the signed normal convention.

Reassign samples using signed plane distance and both tangential limits, retaining
ownership of fallback objects. This distinguishes a box bottom from the floor at
the same height. The fit uses neither reference dimensions nor reference labels.
Only the ownership tensor changes in the reconstructed Gaussians. Where opposite
face counts corroborate a grid boundary, avoid a spurious extra sample row from
small plane errors. Size a newly added synthetic primitive's footprint by its own
grid pitch in both renders.

Cache SimRoom rollouts against program, tensor contents including IDs, metadata and
configuration. Carry the identity through features and prediction checkpoints.
Archive incompatible local outputs under the workspace cache. A changed proxy can
otherwise leave an apparently complete rollout from older geometry or ownership.

**Evidence.** The [comparison](../docs/results/simroom.md) separates the new direct
run from replays with the original poses and from additional cameras. On the original
poses the two corrections together cut mask errors from 18,176 to 692. The projected
hull metric on the coarse capture masks fell from 0.781 to 0.683. Keep reporting both
measures. The original acceptance record remains available. No threshold changed.

### Diagnostic follow-up, 2026-12-19

The [paired diagnosis](../docs/results/simroom.diagnosis.md) supports retaining
both measurements under ADR-063. The exact reference boxes score 0.68306
against the capture masks. Of 4,500 lost overlaps, 4,494 pixel-centre rays
miss the physical object. Rendering the fitted boxes with the capture sampler
gives 0.99771. On the original poses the single extra appearance first occurs
at the scale update in CPU training step 112. The control renders and training
variants are diagnostic only. Keep the direct review, scoring rules and
pending owner decisions unchanged.

## Garden evidence under ADR-023 and ADR-051 — 2026-12-19

The [Garden verification](../docs/results/mipnerf360_garden.verification.md) uses the
scene's normal reconstruction settings and the original capture v1. The independent
gap was 0.05946 dB. The largest of the three shared-checkpoint gaps was 0.03992 dB.
Both meet the 0.10 dB limit, so the register records a direct pass. The limit compares
eight-view means. Individual views varied by up to 0.30342 dB.

Use the separate 1,000 × 64 job on Garden proxy v2 for throughput only. Its 1.40491
GPU-hours include both T4s through export inspection. The historical proxy predates
ADR-050. Keep its original learning data separate. The new measurements leave
thresholds, the original recon v1 approval and all pending reviews unchanged.

## ADR-064 — Resolve video projection before flat ingest (2026-12-19)

S4 quality checks can run in report mode or be skipped with supplied poses. Neither
case supplies evidence that a file is flat. Under [S6 §6.2](../docs/specs/S6-360-footage.md#62-projection)
every video entry point now checks projection first. OpenCV provides the decoded
dimensions. FFmpeg provides container tags and spherical side data. A 2:1 aspect
within 2 % is only a candidate. The projection declaration cannot override conflicting
signals. A 2:1 flat input needs both an explicit pinhole declaration and documented
provenance matching the bytes. Raw dual-fisheye video needs a stitched export.

A confirmed sphere may be identified before spherical pose solving exists.
`capture-check` warns and the capture stage stops. Neither route certifies spherical
quality. The old S4 path for ordinary videos still supports report mode. A registered
clip that cannot be decoded keeps a failed zero-frame record, including with supplied
poses. The stage now raises a rejection in that case. Existing flat camera, mask and
scene-program contracts and all acceptance thresholds are unchanged.

### Implementation note, 2026-12-19 — SimRoom recovery evidence under ADR-063

The full SimRoom map now reads M2 recovery from the checked-in surface comparison,
which binds the exported program to the direct review by its SHA-256. The proxy stage
and the CPU acceptance calculation both call `match_objects`. Recomputing the scores
from each pair of programs gave the same eight matches. Keep the archived 7/8
measurement, the independent 52-camera pose control, the dense depth exception and
the original gate register unchanged. Recovery does not decide ADR-051.

## ADR-065 — Preserve source identity in private panorama exports (2026-12-19)

Use a separate `world2 cut-views` command until pose solving and the training split support
shared camera centres. Preserve the existing stage and the pose contract. The private
`world2.views/1` sidecar carries the source record, settings, sample order, calibrated
directions, file digests and every reason for filtering. A sample number addresses the
ordered source table. Only the export digest plus original decoder index identifies a
parent across crops. Keep a deleted or blurred sample in the table.

The original source digest comes from the operator's record. Check the stitched export
locally and replay its crops in memory on verification. A changed decoder, substituted
frame, shifted sampling order or missing mask requires a new export. Treat geometric
masks as validity data. The original pixels remain private. These choices implement S6
§§6.1–6.3 and leave all release thresholds, real-data permissions and owner reviews intact.

### Implementation notes for ADR-064 and ADR-065 (2026-12-19)

- Apply the 2:1 candidate check on both sides of automatic quarter-turn rotation and
  treat FFmpeg's `GSpherical:ProjectionType` as projection evidence. A local failed
  capture takes precedence over earlier files and mounted copies. Leave those files
  available for diagnosis.
- For S6, take the first index in each of `min(n, target_frames)` equal intervals,
  rounded down, before filtering. Reusing S4's fixed stride selected seven parents
  for a target of four. This changes the S6 index on nondivisible clips. Recut any
  such synthetic exports. Keep the S4 sampling protocol unchanged.
- For ADR-054 D2 and ADR-060 through ADR-062, use the evaluated planning configuration
  to disclose route guidance, goal replacement, coverage and the living-room exception.
  Preserve archived metrics and stop on conflicting protocol records.

## ADR-066 — Hold out entire sampled panoramas (2026-12-20)

A direction cut from a panorama shares its source position with the other directions.
An image-index split put all 120 sources in both sets in the synthetic control.
For S6, assign sample 0 and every Nth sampled panorama to validation. Use the stitched
export SHA-256 and original decoder frame index as the identity. Assign before filtering
and registration. Keep dropped sources in the sample count. Require nonempty,
disjoint registered sets and unique camera stems that match retained views. The flat
camera-order protocol stays unchanged.

Store the ordered names, sample counts and split digest in the private reconstruction
manifest. Include the complete normalized index in the digest. Bind it, the registered
poses and image scale to the checkpoint and fitted model. Refuse a changed or missing
identity on restart or evaluation. A fresh fit can cost more than reusing a checkpoint,
but reusing it could put trained views in a reported held-out score. Only synthetic inputs
with supplied cameras exercise this path before shared poses and field verification.

## ADR-067 — Exclude unsupported image samples in S6 (2026-12-20)

**Context.** On the small supplied-pose fixture, changing only excluded pixels
moved the old held-out PSNR from 5.95 to 3.26 dB. COLMAP kept 1,098 of 2,573
keypoints inside the exclusion. Masking only the final scalar loss cannot keep
those pixels out of feature descriptors, resizing, SSIM or box fitting.

**Decision.** Bind `world2.spherical-support/1`, the registered cameras, scale
and ADR-066 split to reconstruction inputs. Require the checked 0/255 PNG for
every retained crop and recheck bytes when loading. Start with a 35° cone.
Drop a fully excluded view or a fraction strictly over 0.50 by default. These
settings remain estimates. Require explicit `yaw_stable: true` for a yaw sector.
Reject a declared layout or mask that differs from the checked export.

- Clear invalid decoded pixels before interpolation, SIFT, segmentation and naming.
  COLMAP uses temporary lossless copies, with `.png` appended to each complete filename
  for the feature mask. Reject any destination footprint touching an excluded sample.
- Fit and name spherical objects using only training views. Recompute segmentation
  instead of trusting legacy caches. Encode excluded labels as −2 on disk, distinct
  from observed background at −1. Ignore exclusions in visibility, votes and box IoU.
- L1 and PSNR use valid RGB samples. SSIM averages centres with no excluded pixel
  in the in-image part of the 11 × 11 window, preserving the flat boundary padding.
  Reject empty required support. Record both pixel counts and average per-view
  metrics equally. Leave LPIPS unavailable until a masked protocol is verified.
- Apply the same support to all three localization arms. Fit gain and offset only
  on valid pixels, discard partial pooling blocks, mask SIFT and bind support to
  restart identity.

**Consequences.** Boundary support shrinks and old spherical checkpoints must be
refit. The guarantee begins with the decoded crop. JPEG encoding and stitching can
mix pixels before this point. The original media and crop files remain private
and unredacted. Inspect the actual export and retake if the operator is visible.
Synthetic fixtures with supplied poses establish no field result.

## ADR-068 — Register translated source panoramas in one model (2026-12-20)

**Context.** Twelve cuts can all come from one stationary exposure. A model with
more images can cover fewer camera positions. The S4 image count remains appropriate
for flat input.

**Decision.** Use fixed PINHOLE calibration, the explicit pair schedule in
[S6 §6.4](../docs/specs/S6-360-footage.md#64-poses) and zero-offset rig sensors.
Preserve the original image keys and the camera interchange format. In automatic
mode retry an unavailable or unsupported rig solve on the untouched matched database.
Record the chosen mode and fallback reason.

Count only the largest connected set of translated source IDs in one model. Two
views belonging to different sources need eight distinct observed 3D tracks with
positive depth, reprojection error ≤ 4 px and ray angles strictly between 1.5° and
178.5° each `[estimate]`. Rank models by this count, breaking ties by COLMAP index.
Use every scheduled source as the denominator. Show retained, posed and supported
directions separately, together with per-view and per-yaw reprojection errors.

Measure the diameter of each group with at least two posed views. Keep unscaled
values in reconstruction units. The median spread diagnostic needs measured
scale and two or more supported multi-view groups. The fallback limit remains
2 cm `[estimate]`. No acceptance gate changes here.

**Consequences.** Weak tracks can undercount real motion. Restricting pitch and
yaw pairs saves work but can miss a strong turn. Test the field layout, translation,
sufficient multi-view coverage and scale under Q11 before making installation claims.

## ADR-069 — Check motion and withhold the taped reference (2026-12-20)

**Context.** On synthetic video every neighbouring pair linked on both a walk and
a stationary pan. Image displacement alone gives the wrong answer on a turn.
The S4 proxy also has a 1.5 m default height. That prior cannot count as a measurement
of a new walk. A deliberately wrong tape value must stay visible as a miss.

**Decision for synthetic verification.** Apply [S6 §6.7](../docs/specs/S6-360-footage.md#67-pre-flight-for-360-footage)
before mapping. Use the same sample schedule as extraction. Measure resolution from
the panorama and angular field, masked fraction over every requested cut and image
quality on supported level pixels. Compare thresholds before rounding. At least 30
geometrically verified SIFT correspondences from at least two level directions must
link a pair. Fit a common rotation of their unit bearings. The median angular residual
must reach 1.5° to count a translated pair. Prefer the same yaw, then adjacent cuts.
Apply the S4 turn-share limits to pairs without demonstrated translation. Missing
motion, resolution and mask failures block spherical capture even in report mode.
Record the actual support after sparse mapping under ADR-068.

Use the S4 floor transform and the ratio of an explicit measured height to median
recovered height. Bind scale evidence to the capture manifest and produced program.
In evaluation, read full-resolution pixel marks from registered panorama IDs,
reject masked marks and triangulate each endpoint independently. Require distinct
centres over 2 cm apart, rays separated from parallel or antiparallel by at least
1.5°, positive depths and reprojection within 2 px for every observation. Compare
the length in world coordinates with the independent tape. Missing height, units,
positive tape value or valid triangulation leaves the result pending. Retain a
relative error over 10% as a miss.

For each opening require a passing scale comparison, verified poses, visibility
of both edges, grid and route evidence, and width error at most 2 cm. The smaller
of the model and tape widths less uncertainty must strictly exceed the effective
width required at that grid alignment. An unverified independent fallback cannot
support an opening. Report simulation evidence only.

**Consequences.** These are engineering estimates. Very slow motion and short
baselines can leave a good walk unresolved. A 2 cm baseline could itself be
explained by the proposed fallback spread. The tests cannot settle field accuracy,
certify physical passage, amend flat gates or replace owner authorization.


## ADR-070 — Isolate the S6 capture rehearsal (2026-12-20)

**Context.** The ordinary capture stage accepts local paths or registry IDs,
records its configuration before execution and can consume an existing dataset.
The private worker has no shared drive. The owner approved synthetic CPU fixtures.

**Decision.** Verify a dedicated one-file mount against a separate export record
before decode. Recheck a temporary copy under a neutral filename to protect native
decoder diagnostics and detect replacement. Save the original and export digests
and sanitized configuration in the private capture manifest on every stage outcome.
Use a dedicated CPU script with a single pinned source dataset, generate the fixture
on the worker and invoke capture alone. Use the same stage and geometry gates as a
local capture. Publish only aggregate synthetic results.

**Consequences.** The copy costs one export's worth of scratch space and an extra
digest pass. Synthetic results can verify plumbing and geometry. Q11, an inspected
registered export for S6-A9 and field measurements still require owner action.


## ADR-071 — Check rotation, retained panoramas and the source of metric scale (2026-12-20)

**Context.** In a synthetic room with the same texture on all walls, a stationary
90° turn produced a 5.53° residual. The fallback solver then credited both positions.
Another fixture passed motion on five blurred panoramas that extraction discarded.
The flat camera-height default and a replaced sparse cloud could each support an
incorrect scale result.

**Decision.** Match across the level ring and compare the local rotation fit with
the best supported cyclic shift. A valid rotation on either assignment vetoes
translation. Use the same full-resolution sharpness and mask decisions as the
extractor. Preserve gaps between samples. Stop if the retained count cannot meet
the configured registration fraction or supply two positions.

Verify the view index, cameras and sparse cloud against the solved capture manifest
before consuming that geometry. Require an explicit height for a spherical fit and
record its provenance. Older proxies without this evidence need a fresh fit.
Clear the previous scale result at evaluation start and write the private check
only for a spherical capture. A rejected registered sphere leaves its evidence in
the local workspace. Preserve S4 product ingest records under ADR-020.

**Consequences.** The second fit checks additional view pairs and can reject small
steps in ambiguous rooms. It recovered a 0.019° residual on the 90° turn. The added
digest check reads the sparse file before use. Neither the synthetic tests nor the
field estimates change the scope of the pending owner reviews.


## ADR-072 — Trace a 360° installation report to its inputs (2026-12-21)

**Context.** A path and code revision can identify two runs that consumed different
inputs. A copied score can disagree with a correctly hashed file. Counting all
validation panoramas as scored also overstates support when reconstruction renders
only the first few held-out views.

**Decision.** For the [S6 chain](../docs/specs/S6-360-footage.md#68-the-run-and-its-gates),
record upstream manifest hashes, the capture manifest identity and the digest of
each stage's metrics. Compare the recorded scalars and per-view scores with their
files. Rebuild the source split and verify the actual pixel and SSIM support for
each scored view. Check the measured height, reference, source groups and camera
spread independently. A missing input leaves the relevant result pending. Preserve
measured misses. Write the final completion manifest after the two aggregate files.

Keep the detailed evidence private. Generate the public candidate from a fixed
set of numbers, statuses and protocol labels. Keep the original acceptance
register, owner reviews and S4 reports separate.

Apply ADR-043 to the new spherical manifests. An undefined auxiliary score
can be present in the raw metrics. Retain the original file hash and write
null with its path in the manifest. Show the requested, sampled and completed
planning counts to distinguish a short rehearsal from a gate measurement.
Leave GPU-hours unset on CPU rehearsals. Preserve the timing boundary test
on explicitly planted fixture durations.

Require consistent private scene declarations on all nine stages. Missing
or conflicting synthetic and CPU flags leave timing unverified. Tag every
spherical metrics file with its projection. Refuse raw manifests and
partial spherical inputs in the general report writer before it writes
either file. Check the eval metrics against the original measurements
and the stage list during handoff.

**Consequences.** Older stage receipts without these identities need fresh
evidence. Rechecking a score reads its image and mask again. The synthetic
fixture uses supplied poses and test scores. It cannot confirm provisional
limits, real openings, actual device use or site acceptance.

## ADR-073 — Check a private installation without activating it (2026-12-21)

**Context.** A smaller review boundary can conceal a missing sector. An S5
inventory with fresh hashes can still point to another rollout, change object
names or assign the wrong object piece. A length check cannot establish a
route through an unmeasured opening.

**Decision.** Keep the requested metric cells and survey annotations in a
separate private file pinned by eval. Review a subset of supported observed
cells, explicitly retain all omissions and recheck each simulated clearance
claim from the private measurement inputs. Bind the dated decision to the
candidate digest, including rights, retention and retry costs. Verify the
program's file digest and normalized identity, nine manifests, generated
aggregates, labels, S5 inventory and viewer files. Rebuild each track from
its rollout. Reproduce each geometry file from the pinned proxy splats with
the same cap, colour bands and local frames as S5. Validate on read without
changing any active reference.

Hash the rollout files at production and the trusted viewer build before
eval. A new export inventory alone cannot detect a changed simulation or
replaced entry script. Check the capture role against the declared permission
and the type of capture. Reject malformed private evidence with a short
diagnostic that omits raw values and paths.

**Consequences.** Verification needs the retained capture, metrics, calibration,
programs and replay sources. It reads the private masks, splats and rollout
files again. Geometry must reproduce byte for byte. Investigate differences
in the export environment if verification fails after a transfer. The
record cannot establish a person's identity, permissions or the
state of an unseen area by itself. Confirm them independently. A verified
fixture is never a field approval. Preserve the S5 bundle format, program
v1, PRD Q11, pending owner reviews and S6b's separate promotion protocol.


## ADR-074 — Isolate local experiments on stitched exports (2026-12-23)

**Context.** A reviewed stitched MP4 can have a trustworthy file identity
and embedded spherical projection even when its camera recording is unavailable.
The export digest alone cannot establish the original recording's identity.

**Decision.** Add a dedicated local CPU command for a single approved export.
Use ADR-070's verified neutral copy and the existing preflight, masks and
translated-support gate. Record the missing original as null in a separate
experimental schema and mark the result ineligible for field acceptance.
Count the sampled panoramas before filtering. Keep both original and export
digests mandatory in standard capture, `cut-views` and the reviewed rehearsal.

**Consequences.** The experiment can diagnose sampling, pose recovery and
stitching issues. Pipeline discovery and local dataset promotion exclude its
artifacts. Keep the media, measurements, private paths and hashes out of Git.
S6-A9 and Q11 stay open. A formal run needs its own reviewed inputs.

## ADR-075 — What a kernel, a rollouts folder, a latent and a run record vouch for (proposed, 2026-12-28)

**Context.** A review of `main` at `1f834eb` on 2026-12-13 found that several
stages could finish and read `done` on inputs they did not have:

1. a kernel's git fallback put `GH_TOKEN` in the clone URL and printed the
   command;
2. a failed fetch or checkout did not stop the kernel, and the stage recorded
   the commit it was asked for, whatever source ran;
3. a rollouts run resumed or seeded from rollouts made with another coverage
   cut or another proxy, and cached latents followed;
4. `jepa_plan_eval` did not ask its time budget between goals;
5. the drive breakdown read an earlier run's `metrics.json` beside the manifest
   of a failed rerun.

It also found that one C3 B run (`coverage_min_frac` 0.005, ADR-054 D2) cannot
compare well-captured floor with thinly captured floor. All of this was
reproduced on the CPU.

The fixes are on `main`, merged on the owner's word of 2026-12-28 in PRs
[#31](https://github.com/shengvic/world2/pull/31) to
[#37](https://github.com/shengvic/world2/pull/37). The merge did not accept
the contracts they introduce. This ADR writes those down for a ruling. The fix
for finding 4 (#32) and the whole-file video writes (#34) need none. The proposal
was first drafted as ADR-052 on the branch `fix/review-1f834eb`. That number
belongs to an accepted decision, so this text replaces the draft.

**Decision (proposed).** Keep parts A, B and C as built. Do not build part D
now. The full contracts are in [docs/01](../docs/01-architecture.md) §6 and
§6.4 to §6.6 and in [docs/02](../docs/02-kaggle-orchestration.md) §2 and §4.

**Part A — Source of a kernel and the GitHub token (#31).**

- Every file of `world2-src.tgz` must name the commit in `COMMIT`. `git archive`
  writes that name. Otherwise the kernel exits 2 before unpacking. A dataset that
  Kaggle has already unpacked is taken on its `COMMIT` file alone.
- Two mounted sources that name different commits stop the kernel. So does any
  source with no valid `COMMIT`.
- Each run unpacks or clones into a new folder of its own. The git path stops
  unless `HEAD` is the rendered commit. The stage records the commit it ran.
- The token is read only on the git path. It reaches git through a credential
  helper for that host, over https only, and is masked in the log.

These checks catch a stale `COMMIT` or a tarball made by hand. They do not
prove what a dataset holds.

**Part B — Reuse of rollouts and latents (#36, and #35 for critic pairs).**

- `rollouts/generation.json` records the proxy by content, the renderer and
  every setting that changes a rollout. A resume, a top-up or a seed copy needs
  the same record. The number of rollouts, the sharding and the time limit are
  not part of it.
- A rollout gets its name in one rename, with a hash of every file. Nothing
  under a rollout's name is overwritten or deleted.
- Each latent carries the hashes of the rollout files, the encoder and the clip
  length it was made from. `jepa_features` reuses it only when all match.
- Training, planning and blocked motion report `latents_verified`. Planning and
  blocked motion also report `rollouts_proxy_verified`, and stop on rollouts of
  another proxy.
- **Older folders.** Rollouts and latents with no record are still read and
  reported as unverified. A rollouts folder with no record is never extended
  and never seeds a run. `jepa_features` does not reuse a latent with no record.
- **Failed input.** A rollouts input whose manifest reads `failed` is refused.
  `accept_failed_rollouts: true` reads its finished rollouts and is recorded.
  Blocked motion in `eval` mode never takes it. Seeding goes by the generation
  record, so a failed run of the same generation can still seed.
- **Shard children.** On two GPUs a child gets the working time its parent has
  left. Before, it could start a rollout after the parent had stopped. Its clock
  starts after its imports, so it can still run past the parent by that start-up
  time.
- The edit critic reuses a saved pair only when its settings, model hashes and
  files match. It sets a replaced pair aside instead of deleting it. The splat
  content and the renderer are not compared.

**Part C — Run records (#33).**

- A finished manifest carries the hash of its `metrics.json`. `read_run_record`
  refuses a pair that does not match and a run that is not `done` or `partial`.
- A record from before the hash is tied by the scalars its manifest copied. That
  does not prove its nested records belong to the same run, and the drive
  breakdown says so in its output.
- A rerun first moves the earlier record to `_history/<NNNN>/`. Nothing there is
  overwritten. A promotion leaves it out.
- One run writes a stage folder at a time, held by a lock. Where the filesystem
  takes no lock, the run warns and goes on.
- Not every reader uses this yet. `docs/01` §6 lists the ones that do not, the
  results page and the acceptance evidence map among them.

**Part D — A density diagnostic for `living_room` (not built).** The draft
proposed 50 drives on well-captured floor against 50 on thin floor, matched on
route length, outside every gate, at 1.5 to 3.0 GPU-hours `[estimate]`. It
advised reading the C3 B drive breakdown first. Four later runs have one. Default
floor is the floor that the default cut of 0.1 would also have admitted:

| Run | Planner reached | Drives wholly on default floor | Mean share of positions on default floor |
|---|---:|---:|---:|
| [f1214](../docs/results/living_room.campaign.json) | 14/20 | 0 | 0 |
| [r1217](../docs/results/living_room.r1217.json) | 20/20 | 0 | 10.6 % |
| [r1218](../docs/results/living_room.r1218.json) | 17/20 | 0 | 1.6 % |
| [t1218](../docs/results/living_room.t1218.json) | 20/20 | 0 | 0.06 % |

The rows are the primary planner on four different proxies, so they do not rank
one another. No drive stayed on default floor, so none of them can compare the
two kinds of floor. The last proxy also leaves no failures to explain. The
draft's own CPU pilot found that dense and thin routes differ in clearance,
which would blur the answer. The independent survey of object 20 (ADR-054 D1) is
the better source on whether the thin floor is really there.

**What the owner rules.**

| # | Question | Recommended |
|---|---|---|
| 1 | Part A: stop a kernel whose source does not name one commit throughout, and use a new source folder per run? | Yes |
| 2 | Part B, older folders: read them as unverified, never extend them, and encode latents with no record again? | Yes |
| 3 | Part B, failed input: refuse it unless `accept_failed_rollouts: true`? | Yes |
| 4 | Part B, shard children: limit a child to the time its parent has left? | Yes, and read the first two-GPU log for it |
| 5 | Part C: the run-record rules, `_history` and one run per folder? | Yes |
| 6 | Part D: build the density diagnostic? | Not now |
| 7 | The first C3 B rollouts, `world2-rollouts-living-room-c3b-v1` of 2026-12-12: build on them? | No |

On 7, the draft advised running those rollouts again from the fixed source. They
belong to the original proxy (v3), and f1214, r1217, r1218 and t1218 have since
run the C3 B chain on newer ones. Neither continuing nor repeating them now
answers an open question. The output was not downloaded. That it ran source
`1f834eb` is inferred from its dataset pin. Keep it as history.

A "no" on 1 to 5 needs a follow-up change, because the code is already on
`main`.

**Alternatives.**

- **Fix only the token.** Findings 2, 3 and 5 would still let a run read `done`
  on inputs it did not have.
- **Delete or remake whatever does not match.** A refusal names the files and
  changes nothing, so a wrong refusal costs time and no data.
- **Compare the whole stage config.** The number of rollouts, the sharding and
  the time limit would then block every resume.
- **Defend against a second writer.** This cannot be done on a filesystem
  without locks. The checks stop stale reuse from one run to the next.

**Consequences.**

- Every rollouts folder and latent stored before #36 has no record. Extending
  one means a new folder and a new run.
- Every critic pair stored before #35 is made again on its next run.
- The kernel template acts when a kernel is rendered and pushed again. The stage
  changes need a new `world2-src` version and its pin. A kernel already on
  Kaggle keeps its old behaviour.
- Checking a rollout hashes its files: 0.021 s for one of 64 frames at 256×192
  on an M1 Pro, about 21 s per 1,000 `[estimate]`.
- No gate, threshold, stored artifact or report changes. This ADR accepts no
  spec.

**Not verified.** No GPU or two-GPU run has used this code. On Kaggle: folder
locks, renames, hard links and `/kaggle/tmp` `[verify]`, a git of 2.32 or newer
`[verify]`, and GitHub accepting the user name `x-access-token` with a personal
access token `[verify]`. Library versions and encoder weights are in no record.
A reader that opens one rollout by name does not check its state.

**Rollback.** Revert the merge commits with `git revert -m 1`, latest first: #37,
#36, #35, #33, #34, #32, #31. Folders written meanwhile keep their extra files,
which the older code is expected to ignore (inferred, not run).

> Note 2026-12-28 (accepted): the owner accepted the recommendation on each of the seven questions
> (ADR-076): "go with your recommendations and merge #38". The text above is unchanged and its
> title stays as written.

## ADR-076 — ADR-075 accepted: what kernels, rollouts, latents and run records vouch for (accepted, 2026-12-28)

**Context.** ADR-075 asked the owner for seven rulings. The code for the first five was
already on `main` through PR #31 to #37, merged without accepting the contracts. On
2026-12-28 the owner answered: "go with your recommendations and merge #38". ADRs are
append-only, so ADR-075 keeps its text and gains a note.

**Decision.**

| # | Question of ADR-075 | Ruling | What follows |
|---|---|---|---|
| 1 | Part A: one commit throughout a kernel's source, and a new source folder per run | Yes | Stays as built (#31) |
| 2 | Part B, older folders: read as unverified, never extended, latents with no record encoded again | Yes | Stays as built (#36) |
| 3 | Part B, failed input: refused unless `accept_failed_rollouts: true` | Yes | Stays as built (#36) |
| 4 | Part B, shard children: limited to the time the parent has left | Yes | Stays as built (#36). Read the log of the first two-GPU run for it |
| 5 | Part C: run-record rules, `_history` and one run per folder | Yes | Stays as built (#33) |
| 6 | Part D: the density diagnostic | Not now | Nothing is built |
| 7 | Build on `world2-rollouts-living-room-c3b-v1` of 2026-12-12 | No | Neither continued nor run again. Kept as history |

The contracts in [docs/01](../docs/01-architecture.md) §6 and §6.4 to §6.6 and in
[docs/02](../docs/02-kaggle-orchestration.md) §2 and §4 now stand as accepted.

**What is not accepted.** No spec, threshold, gate, exception or stored report changes.
No GPU run, capture or release is authorized. Everything ADR-075 lists under "Not
verified" is still unverified, the Kaggle and two-GPU behaviour included.

**Alternatives.** ADR-075 gives them. A "no" on any of 1 to 5 would have needed a change
to code already on `main`.

**Consequences.**

- The next two-GPU rollouts run is the first real check of ruling 4. A child's clock
  starts after its imports, so read in the log whether it ran past its parent.
- Extending a rollouts folder made before #36 needs a new folder and a new run.
- The diagnostic of ruling 6 can be proposed again. It would need its own GPU budget.

**Rollback.** As in ADR-075. A later ADR would then replace this one.
