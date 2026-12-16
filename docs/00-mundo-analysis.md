# 00 — Mundo analysis: what it is, what we borrow, what we change

- **Status:** draft research memo of 2026-11-02 with a publication check in §§2 and 7
- **Last updated:** 2026-12-16 (publication check), 2026-11-02 (original analysis)
- **Related:** `docs/01-architecture.md`, `memory/DECISIONS.md` (ADR-001..003), `docs/04-roadmap-and-risks.md`

## TL;DR

Mundo ("Customized World Model", MMLab@NTU + ACE Robotics, project page and blog 2026-10-23) builds
an interactive world from a handful of photos of **one specific place**. It is not a pixel world
model. It is three explicit parts glued together:

1. a **3D proxy** of the place (axis-aligned boxes per object plus floor/wall/ceiling polygons),
   produced by a 3D detector and refined by a VLM agent in an analysis-by-synthesis loop;
2. a **scene program**: code that stores objects, poses, sizes, physical properties and the rules
   that change them, executed by MuJoCo; and
3. a **video diffusion renderer** that turns flat-colour "proxy video" plus the context photos
   into photoreal video.

Everything that looks like a world model (navigation, manipulation, physics, "4D" camera moves) is
simulation inside the proxy, rendered afterwards. That split is the right one, and it is what
`world2` keeps. Where we disagree is the renderer and the planner: the photos already contain the
appearance, so a Gaussian splat of the place should render it (diffusion only where nothing was
observed), and a planner should live in a learned latent space (JEPA) fed by the simulator's free
rollouts, not in pixels. The rest of this memo records what we could verify, what we could not, and
the design consequences. Facts we could not confirm are tagged `[verify]`.

Scope note: the HF blog, arXiv and the project-page host were not reachable from our environment;
everything below comes from the project page **source** on GitHub (HTML, JS and JSON data files),
the GitHub README, and search-engine summaries of the blog. See Sources.

## 1. What Mundo is

### 1.1 Inputs

| Example | Context images | Image size | Notes |
|---|---|---|---|
| Hotel room ("story") | 24 photos (even indices 0–46 of a capture) | 640×360 | 220 k point cloud, 16 object boxes |
| Office ("play", "navigate") | 9 photos (`ctx-01..09` per view) | — | code panel says `# 9 photos`, `# MuJoCo` |
| Spatial exploration | 1–12 context images, or a single image | — | single-image worlds are generated, not reconstructed |

Cameras are stored as OpenCV camera-to-world 4×4 matrices (`c2w`) and 3×3 intrinsics (`K`). For
the hotel room the principal point is (320.1, 180.1) with fx ≈ 345–350, fy ≈ 335–339; rendered
paths use 640×480 with fx ≈ 463, fy ≈ 449.

### 1.2 Step 1 — build the proxy world

From multi-view images or a video Mundo reconstructs the scene and converts it into an explicit
proxy. The project page's technical section says a **3D detector first proposes a bounding box per
main object**, then a **VLM agent refines the proxy world through an analysis-by-synthesis loop**:
edit the scene program → render the proxy from each input viewpoint → compare with the photograph →
decide what to correct. Which detector and which VLM are used is not stated `[verify]`.

The proxy representation, read directly from `story/boxer.json` and `story/geometry.json`:

- **Objects** are axis-aligned boxes: 8 vertices, 12 triangles. Fields: `name` (`<id>/box`),
  `object_id`, `part_id` (`box`), `label`, `category`, `semantic_id`, `semantic_label`,
  `parent_id` (null), `layer` (`objects`), `visible`, `vertices`, `faces`, `color` (RGB floats,
  the object colour is a flat off-white 0.933), `opacity` (1.0). No centre/size/rotation fields:
  size is implied by the vertices, orientation is axis-aligned (yaw-free).
- **Architecture** uses the same record shape with `part_id = surface` and `layer` in
  `{floor, wall, ceiling}`: the floor is a polygon extruded 0.12 m downward (z = 0 to −0.12),
  ceilings sit at z ≈ 2.66–3.17 depending on the room, walls are triangulated polygons with
  openings cut out. Doors, windows and glass doors are boxes in the `objects` layer distinguished
  only by `category`.
- **Hotel room contents (16 boxes):** 4 curtains, desk (0.89×1.54×0.89 m), bed (2.35×2.17×1.02),
  television, armchair, trash bin, toilet, shower, mirror, side table, bedside table, electric
  kettle, clothes hanger. Units are metres `[verify]` (consistent with ceiling heights).

Proxy palette (`world.js`), used to draw proxy frames and the in-page viewer:

| Layer / category | Colour |
|---|---|
| object (default) | `#eeeeee` |
| new_object | `#f39442` |
| floor | `#707070` |
| wall | `#a9b6c6` |
| ceiling | `#bba2dc` |
| window | `#56c8d8` |
| door | `#ad7756` |
| unknown | `#30343b` |

Per-category box colours: bed `#a591ef`; desk `#ef936d`; chair/armchair `#e98bac`;
bedside_table/side_table/cabinet/vanity `#e6bd65`; curtain `#85aedf`; window/glass_door/mirror
`#72cbb0`; door `#d79a6b`; television/picture `#58b9ee`; toilet/shower/trash_bin/electric_kettle
`#aec976`; fallback `#b7b3a8`. Aliases: nightstand→bedside_table, painting→picture,
tv→television, sofa→armchair, shoe/washing/bathroom_cabinet→cabinet, shower_room→shower.

### 1.3 Step 2 — run the world as code

The scene program stores the objects, their poses, their physical properties (mass, friction) and
the rules that govern them; running it simulates the world and tracks its interactions and changes.
MuJoCo is the engine (credited on the page, `# MuJoCo` in the code panel). The simplified program
shown on the page (the page itself notes "the actual program is more involved"):

```python
# paraphrased from the project page, section 2.1
world = build("office", photos=9)
drawer = world.add("drawer", on="pedestal")
apple = world.add("apple", inside=drawer, mass=0.20)
monitor = world["monitor"]  # 4.2 kg
at(0.60).open(drawer, 0.28)
at(1.90).float(apple, in_front_of=monitor)
at(3.20).playback(0.2)  # display only
at(3.45).throw(apple, at=monitor.top, speed=13.5)
at(5.00).freeze(7.5)  # bullet time
at(15.4).playback(1.0)
world.simulate(engine="mujoco", hz=960)
world.render(camera="dolly", steps=50)
```

Navigation is exposed as a precomputed route (`navigate/route.json`): `fps: 24`, `size:
[640, 480]`, `ground_z`, and per robot (`humanoid`, `dog`) `root_xy` and `yaw` per frame, per-frame
third-person and first-person camera orientations (axis–angle), and intrinsics `[fx, fy, cx, cy]`.
The page credits A* for route planning. The humanoid is a Unitree G1 whose 49 rigid parts (plus a
4-part bag) carry one pose per frame (`story/g1-anim.bin`); the robot dog is a quadruped
`[verify model]`. Manipulation clips show scene and robot cameras; "4D" clips freeze simulation time
and move the camera.

The **interactive playground** (`play.js`) does not simulate in the browser: it replays precomputed
MuJoCo trajectories (`play/traj/<id>.json`) for a fixed menu of actions (push the blue bin, the
monitor or the chair in a few directions and two strengths; pull the top drawer; tap or pound the
desk) and shows the matching precomputed `proxy.mp4` / `output.mp4` per camera view. The HUD
exposes "monitor tilt", "CoM over base / CoM outside base → tipping", slow motion ×0.2 and bullet
time. "Physics from one photo" (`physics.js`) overlays simulation diagnostics (centre-of-mass
trails, velocity arrows, contact rings with peak force in N, restitution `e`, a gravity gauge) on
Mundo's rendering of real and AI-generated photos.

### 1.4 Step 3 — render

From the simulated world Mundo renders **proxy frames in flat category colours** along the camera
path. A **video diffusion model** turns them into video, using the context views as visual
context. Long camera paths are rendered in chunks with overlapping temporal windows. According to
the blog (via search summaries) the renderer is trained on pairs of videos: a real or rendered video
and the proxy video of the same scene, so unobserved regions are inferred rather than captured.
The base video model, resolution, frame count and training data are not disclosed `[verify]`.

Pipeline labels on the page: **Input Views → Proxy World → Scene Program → Proxy Video → Rendered
Video.**

### 1.5 Applications shown

| Section | What is demonstrated |
|---|---|
| 01 Spatial exploration | real places from 1–12 context images; worlds from a single image; adding 1/3/9 context views; long camera paths through large scenes (chunked rendering) |
| 02 Physical interaction | editing the world in code (scene program, scripted actions, MuJoCo); interactive playground; interactions across environments |
| 03 Dynamic simulation | navigation in a given scene (A*, humanoid and robot-dog views); manipulation (scene + robot cameras); simulation in 4D (freeze time, move the camera) |
| 04 Robotics application | one hotel floor: (a) lobby → room navigation, (b) exploring a laundry room, (c) opening a washer door; a two-arm sequence filmed with four cameras around a table |

## 2. What is not known (as of 2026-11-02)

| Item | Status |
|---|---|
| Paper / arXiv id | not published; the project page BibTeX is a `@misc` with the project URL `[verify]` |
| Venue | ICML 2026 per the first author's publication page `[verify]` |
| Code and weights | README TODO says "end of November" (2026) `[verify]` |
| Base video diffusion model, resolution, fps, chunk length | undisclosed `[verify]` |
| 3D detector and VLM used in Step 1 | undisclosed `[verify]` |
| Renderer training data (how many scenes, real vs rendered pairs) | undisclosed `[verify]` |
| Quantitative benchmarks (NVS quality, physics fidelity, task success) | none published `[verify]` |
| Inference cost | "we have not yet accelerated video model inference" (blog) |

**Publication check, 2026-12-16.** The table above records the November 2 snapshot.
The authors posted the [paper on arXiv](https://arxiv.org/abs/2611.37932) on November 27
and announced [inference code](https://github.com/Luo-Yihang/Mundo) and
[renderer weights](https://huggingface.co/Luo-Yihang/Mundo/tree/main) on November 30.
The published file is the Mundo LoRA. The [setup instructions](https://github.com/Luo-Yihang/Mundo)
list the separate base model and other dependencies.

## 3. Limitations (stated or observed)

- Video inference is not accelerated (blog); every new action costs a diffusion run.
- Interactions on the page are precomputed: the playground replays stored trajectories and clips.
- A third-party summary reports hallucinations around small-object interactions `[verify]`.
- The proxy is coarse: axis-aligned boxes without yaw, no articulated objects in the data files we
  read (the drawer in the office example suggests articulation exists in the real program `[verify]`).
- No quantitative evaluation protocol, so "physical plausibility" is judged by eye.

## 4. Relatives

| Work | Idea | Relation to Mundo / world2 |
|---|---|---|
| Code World Model: Coding Agent as World Brain (Yiwen Chen, Guosheng Lin, Chi Zhang; arXiv 2608.25927) | a coding agent keeps world state in executable code; a proxy video (depth + semantics) conditions a LoRA-tuned video model (MiniMax-H3) | same state/renderer split; Mundo adds reconstruction of a real place |
| open-code-world-model (github.com/guangyliu) | proxy generator: scripted worlds compiled to depth + semantic conditions | reference for proxy-video formats |
| Programmable World Model (arXiv 2609.10540) | engine state incl. non-visual facts compiled into video controls | same family |
| Matrix-Game 4.0 (arXiv 2610.27999) | engine owns state, causal video model renders from low-poly proxies in real time | real-time renderer target |
| BoxWorld (arXiv 2610.36371) | coding agent builds a box-world engine; state renderer makes interactive video | closest to Mundo's box proxy |
| EdenLive (VAST) / Magpie (arXiv 2608.27168) | generative renderers over whitebox state | renderer alternatives |
| DR-WM (arXiv 2610.17630) | physics simulation guides a video world model | physics-as-prior |
| GASE (arXiv 2606.17520) | 3DGS → simulator environments; objects extracted in 2D with inpainting; COLMAP kept over VGGT/DA3/Pi3 for quality | our recon→sim path; supports ADR-006 |
| SplatSim (arXiv 2409.10161) | Gaussian splats as the render layer over PyBullet for sim2real | our Tier A renderer idea |
| Splatting Physical Scenes (arXiv 2506.04120) | MuJoCo MJX + differentiable rendering jointly refine geometry, appearance, physics | future refinement step |
| SuGaR / OMEGAS / MEGA | object meshes from 3DGS | optional mesh colliders |
| Gaussian Grouping | SAM masks lifted to Gaussians | our proxy segmentation |
| V-JEPA 2 / 2-AC (Meta, 2025-06-25, MIT licence); V-JEPA 2.1 (2026-03-16, arXiv 2603.14482) | self-supervised video encoder; action-conditioned latent predictor; CEM planning | our JEPA layer |
| World Labs Marble / RTFM `[verify]` | generative persistent 3D worlds exported as splats; real-time frame model | the "world as an asset" framing |

## 5. Critique

### 5.1 World Labs lens (spatial intelligence)

- The valuable thing Mundo builds is the **explicit, persistent, editable 3D state**. That is the
  memory of the world model, and it is what makes long camera paths, re-rendering and editing
  cheap. Everything downstream (navigation, manipulation, physics) consumes the state, not pixels.
- The proxy is **too coarse** to be the only state: axis-aligned boxes lose orientation, shape and
  surface detail; the diffusion renderer has to hallucinate all of that back on every frame. A
  Gaussian splat of the same photos already holds the appearance and fine geometry. A generative
  renderer is only needed where nothing was observed (behind the bed, inside the drawer, a new
  object) and for inserted assets.
- Rendering from the splat is exact in camera control and real time on a T4; the diffusion
  renderer is neither. For a "customized" world of a real place, exactness is the point.

### 5.2 AMI Labs / JEPA lens (prediction in representation space)

- Mundo plans with A* on the proxy and never learns dynamics; the video model is a decoder, not a
  predictor. A world model that is useful for agents should **predict in a learned representation
  space** and plan by minimising an energy there, not by generating pixels.
- The simulator is a **free, unlimited source of rollouts** of this specific place. That is exactly
  the data an action-conditioned latent predictor needs, and it sidesteps the data bottleneck that
  V-JEPA 2-AC faces with real robot trajectories.
- A latent predictor also gives a **critic**: the prediction energy of a rendered video (diffusion
  output included) is a cheap plausibility score, which addresses the hallucination problem from
  the outside instead of hoping the renderer behaves.

## 6. What world2 keeps and changes

Kept: the three-part split (explicit state + scene program · simulator as rule engine · renderer),
box proxies with categories and a palette, MuJoCo, OpenCV camera conventions, flat-colour proxy
video as the interface between simulation and rendering. We keep the proxy format compatible
(exported as Mundo-style `geometry.json`) for comparisons on matched inputs.

Changed (ADR-001..003):

1. **Renderer.** The Gaussian splat is the renderer: background Gaussians stay static, each
   object's Gaussians move rigidly with the simulator, robot links are sampled into Gaussians, and
   one `gsplat` call per frame yields RGB, depth, flat proxy colours and semantic ids. Diffusion
   becomes an optional *refiner* for unobserved regions, gated by a T4 feasibility probe.
2. **Refinement.** Analysis-by-synthesis is quantitative: box pose and size are optimised to
   maximise per-view mask IoU between proxy renders and 2D segmentation masks. A VLM hook remains
   for semantic fixes (missing objects, wrong categories) but is optional.
3. **Planner.** A frozen V-JEPA 2 encoder plus a small action-conditioned latent predictor trained
   on self-generated rollouts gives CEM planning for navigation goals and a prediction-energy
   critic for any video.

Compute consequence: everything above trains on a single T4 (≈ 35 GPU-hours for M0–M6, see
`docs/04-roadmap-and-risks.md`); Mundo's renderer alone would not.

## 7. Questions for review of the Mundo release

**2026-12-16.** The [paper](https://arxiv.org/abs/2611.37932),
[inference code](https://github.com/Luo-Yihang/Mundo) and
[renderer weights](https://huggingface.co/Luo-Yihang/Mundo) are available.
The original questions below remain a checklist for a technical review. This check
verified publication only.

1. Which 3D detector proposes the initial boxes, and does it run on images, point clouds or the
   splat?
2. Which VLM drives the analysis-by-synthesis loop, what does it compare (renders vs photos, masks,
   depth?) and how many iterations does it run?
3. Does the real scene program store yaw or full rotations, articulations (the drawer) and
   per-object mobility, or only what `boxer.json` shows?
4. Which video diffusion model is the renderer, at what resolution/fps/chunk length, and how is the
   proxy video injected (channel concat, ControlNet-style adapter, latent concat)?
5. How were the training pairs made: real captures with fitted proxies, rendered scenes, or both?
   How many scenes?
6. How are context views conditioned (reference frames, image embeddings, retrieval by pose)?
7. How are the robots controlled (kinematic replay along the A* route vs. physics-controlled)?
8. How is the camera for the first-person robot view defined relative to the proxy?
9. What does the physics-from-one-photo pipeline estimate (scale, gravity direction, restitution)?
10. Is there any evaluation (NVS metrics, task success, user study) in the released paper?

## 8. Sources

- Project page: https://mundo-world-model.github.io/ (host blocked in our environment)
- Project page source (read directly): https://github.com/mundo-world-model/mundo-world-model.github.io
  — `index.html`, `world.js`, `story/boxer.json`, `story/geometry.json`, `story/story.json`,
  `navigate/route.json`, `play.js`, `physics.js`, `navigate.js`, `story.js`, `details.js`
- Repository and README: https://github.com/Luo-Yihang/Mundo
- Blog (blocked; summarised via search): https://huggingface.co/blog/Luo-Yihang/mundo-world-model
- Code World Model: https://arxiv.org/abs/2608.25927
- Awesome Code World Model list: https://github.com/MichaelCao0/Awesome-Code-World-Model
- V-JEPA 2: https://github.com/facebookresearch/vjepa2
- gsplat: https://github.com/nerfstudio-project/gsplat
- Kaggle CLI: https://github.com/Kaggle/kaggle-cli

Authors of Mundo as listed on the page: Yihang Luo, Zunnan Xu, Shangchen Zhou, Yushi Lan, Kang
Liao, Zerui Gong, Xiaoming Wu, Qingyi Tao, Zhonghua Wu, Bixuan Jin, Fei Wang, Zhi Hou, Xiaogang
Wang, Xingang Pan, Chen Change Loy (MMLab@NTU, Nanyang Technological University; ACE Robotics).
