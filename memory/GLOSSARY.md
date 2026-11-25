# Glossary

- **Status:** living document
- **Last updated:** 2026-11-18
- **Related:** `docs/00-mundo-analysis.md`, `docs/01-architecture.md`, `docs/05-prd.md`, `docs/specs/`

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
| **Gate / target** | A gate is a binding threshold in `docs/03` §2, changed only by ADR. A target is a PRD number tagged `[estimate]`: logged, not binding, until an ADR confirms it (ADR-021). |
| **Definition of done** | PRD §8: when a change, a roadmap step and each release (v1.0, v1.1, v2.0) count as finished, and what never counts. |
| **Gate register** | `configs/gates.yaml`: every gate of `docs/03` §2 as data (ID, scope, comparator, threshold, evidence source and key, binding or logged). `tests/test_gates.py` keeps it equal to the ID column of `docs/03` §2. Built in S1 (2026-11-16). |
| **Acceptance report** | Output of `world2 acceptance` (`world2.acceptance/1`): one status per gate, `pass`, `fail`, `pending` (no inspected evidence yet) or `exception`, with the evidence file's SHA-256; exit 0 / 1 / 2 / 3 (pass, fail, pending, configuration error). Full report in `out/acceptance/<scene>.json`; the docs copy without local paths in `docs/results/<scene>.acceptance.json`. Built in S1 (2026-11-16). |
| **Gate exception** | A gate that passes only under an opt-in setting or a changed protocol. Valid only with its own accepted ADR; shown as `exception`, never as `pass`. Registered in `configs/gate_exceptions.yaml` with the ADR and a protocol name (`shared-prefix`, ADR-023; `dense-profile`, ADR-024); the report keeps the default-protocol value beside it. An exception citing a missing or unaccepted ADR is a configuration error (exit 3). |
| **Evidence map** | `configs/evidence/<scene>.yaml`: for each evidence source the register names, the file (relative to `repo` or the evidence root), the kernel that produced it and, for learned-model sources, the training `split`. A source missing from the map makes its gates `pending`. |
| **Attestation** | An owner's recorded check of a gate that has no number (for example `M1.ply_opens`, "opens in SuperSplat"): an entry in `configs/attestations.yaml` with who, when and the hash of the file checked. Without it the gate is `pending`. The file is empty as of 2026-11-16. |
| **Legacy split** | Label for learned-model evidence trained on the 2026-11-09 window-level split, in which held-out windows can share rollouts with training. The report prints `legacy` (an evidence map `split: window`); `rollout` means rollout-disjoint. Garden's M4 gates are `legacy`. |
| **Counterfactual probe** | S2's test of the blocked-motion head: at each visited state, score a fixed panel of actions and label each with what the simulator does. Built in S2 (`world2.eval.blocked_motion`); measured on the room 2026-11-18 (ADR-035). |
| **Edit file** | JSON in schema `world2.edits/1`: ordered move / remove / duplicate / add / set operations (`set` changes name, class, mobility, mass or colour of one object and touches no Gaussian) against a named program hash. Written by hand or by the viewer, applied by `world2 edit`. Format and `apply_edits` built in `src/world2/proxy/edit.py` (ADR-029). |
| **Locality PSNR** | PSNR between the before and after orbit renders of an edit outside the edited objects' dilated proxy masks (3 % of the diagonal), per view, capped at 100 dB; gate `S3.locality_psnr` reads the minimum over views (≥ 40 dB `[estimate]`, logged). `docs/03` §3. |
| **Hole fraction** | The share of an edited object's before mask whose after alpha is below 0.5: how much of the old place shows nothing after a move or remove (`None` for an add only). |
| **Residue ratio** | The opacity mass left strictly inside an old box shrunk by 10 %, after ÷ before, per ID; `null` (not measurable) when nothing was inside. Above 0.1 it warns; it is not a gate. |
| **Placement report** | `placement_report(program, ids)`: per edited object, overlaps (15-axis box SAT with objects and walls), inside the floor polygon, below the ceiling, support (floor or a level top within 2 cm) and `possible`. |
| **Possible / impossible edit** | An edit whose every edited object passes the placement report is *possible* (it is settled and the settle gate applies); otherwise it is *impossible*. The critic pairs an impossible clip with a possible one of the same object. |
| **Ghost edit** | An impossible critic class (S3 §5.6): the picture shows the object at its new place while the simulator keeps it at the old one, so the robot drives through what the camera sees. The other classes are `floating` (raised 0.3–0.6 m, held) and `embedded` (pushed halfway into a wall or another object, held). |
| **Transient ID** | An object ID created and removed within the same edit file; listed in `meta.edit.transient` and never materialised as Gaussians. |
| **Edit index** | The edit stage's `metrics.json` (`world2.edit-index/1`), merged across runs: one entry per edit name, plus a top-level copy of the last edit's `gates` (`gates_of` names that edit; `last_run` names the last run, `edit:<name>` or `scan`). The S3 gates of the register read `edits.demo.gates` (source `edit_metrics`), never the top-level copy. |
| **Order check** | A diagnostic: PSNR between a render and one with an object's rows moved last. Below 100 dB means the composite depends on row order among depth ties, not that the depth sort is unstable. |
| **Pre-flight check** | `world2 capture-check --scene <name>`: CPU checks on a video or photo capture (format, projection, frame count, sharpness, exposure, overlap, parallax, loop) before GPU time is spent; writes `preflight.json` (`world2.preflight/1`). The capture stage runs the same checks before COLMAP. Built in S4 (docs/01 §6.1). |
| **Registered fraction** | Frames in the largest COLMAP model ÷ frames ingested. Proposed in S4 as the capture stage's pass condition for own captures. |
| **Viewer bundle** | Static folder from `world2 viewer export` (`world2.viewer-bundle/1`, ADR-032): the program, one splat piece per object in its own frame plus the background, rollout tracks, optional label overlay and media, and the built viewer unless `--data-only`. Built in S5: the exporter and the viewer that opens it (`docs/runbooks/viewer.md`). |
| **Bundle hash** | `sha256` of a bundle's `bundle.json`, which lists every file with its hash and holds no timestamp or absolute path; it identifies a bundle (ADR-032). |
| **Legacy hash form** | A named historical way a scene program was hashed, with the object defaults that must hold for it to apply (today `pre-adr015`: without `cls_source` / `cls_confidence`). A rollout attaches to a program only through `current` or such a form (ADR-032). |
| **Label overlay** | The object names of the name_objects program applied to a viewer bundle, only when that program differs from the proxy program in `name`, `cls`, `cls_source`, `cls_confidence` alone (ADR-032). |
| **Reference device** | The one named machine on which viewer speed is judged (PRD §11 Q8). |
| **Release** | A named set of roadmap steps with its own definition of done (PRD §4, §8; ADR-022). v1.0 = steps 1–5, v1.1 = step 6 and carried items, v2.0 = steps 7–8. Each includes the one before and never weakens its gates. |
| **Spinoff** | Work recorded in the PRD (§6) that is no release, has no step and no gate, and sits outside every definition of done. Today: real-robot execution. No requirement may be justified by the spinoff alone. |
| **Equirectangular / panorama frame** | A 360 image stored as a 2:1 rectangle (longitude × latitude). One sampled frame of 360 footage is a panorama frame (S6). |
| **Cut view** | An ideal pinhole image cut from a panorama frame, with exactly known intrinsics and no distortion (S6 §6.3). Cut views are what the rest of the pipeline reads. |
| **`views.json`** | Sidecar to `cameras.json` (`world2.views/1`) that records which cut views come from which panorama, their direction and masked fraction (S6). `cameras.json` is unchanged. |
| **Rig** | A set of cameras with a fixed relative pose. The cut views of one panorama form a rig with a shared centre (S6 §6.4). |
| **Geometry backend** | A feed-forward model that returns cameras and depth from a few images in one pass, behind the `GeometryBackend` protocol with a CPU stand-in (S7 §6.2). |
| **Few-view world** | A world built from about 2–12 photos `[estimate]` rather than a dense capture (S7). |
| **View-count ladder** | The same scene rebuilt from 3 / 6 / 12 / 24 views `[estimate]` withheld from a dense capture, to show how quality falls with fewer views (S7 §6.7). |
| **Observed fraction / coverage map** | How much of a world was seen by at least `min_views` cameras, per Gaussian and per floor cell (S7 §6.5). |
| **Unknown floor** | Floor cells below the coverage threshold. Blocked for planning, goals and rollouts until completion gives them geometry (S7 §6.6). |
| **False-free rate** | Share of cells the few-view or completed world calls free that the dense reference calls occupied. The unsafe direction of a free-space error (S7, S8). |
| **Completion** | Generating geometry and appearance the camera never saw. Three modes: `fill` (the area an edit exposes), `extend` (unobserved regions of a few-view world), `single` (a world from one photo) (S8). |
| **Provenance** | Per-Gaussian and per-object record of whether content is `observed` or `generated`; it travels through artifacts, reports, renders and the viewer (S8 §6.2, NFR-8). |
| **Generate once, then freeze** | Generation runs once with a seed and yields a hashed artifact; nothing is generated at render or rollout time, so rollouts stay deterministic (S8 §6.1). |
| **`plane_patch`** | The model-free completer: it extends fitted planes over missing areas. It is the CPU stand-in and the baseline any generative completer must beat (S8 §6.3). |
| **Shared-prefix protocol** | How the M1 resume gate is measured: continue one run, and restart twice from a byte-identical step-2,000 checkpoint with optimizer, schedule, strategy and random-number state restored exactly. Every pairwise PSNR difference must be ≤ 0.1 dB. The difference between two independent runs is reported beside it as the noise floor (ADR-023). |
| **Dense profile** | The committed file `configs/validation/synthetic-dense.yaml`: 0.03 m proxy spacing, `renderer_eps2d: 0.05`, the 20 recorded SimRoom views. The M3 depth gate is measured from it, with no command-line override. Renderer defaults for real scenes are not changed by it (ADR-024). |
| **Retrospective (RT)** | The list in PRD §6 of tuning that refines the results of a release after it ships. Items are numbered from RT-1. They are outside every definition of done and enter a release only by ADR. RT-1 is per-asset smoothing. |
| **Paid compute option** | A paid GPU on RunPod running the same stage commands and gates as the free Kaggle T4. Not development work: no release, no build slice, no spend. It may be taken up only when the specs or performance of the T4 cannot satisfy a GPU need of the product (by its own ADR, with a cost cap), or in production under a paid contract. The free T4 stays the default and the reference for every published number. Called "private compute option" until 2026-11-16 (ADR-027, which supersedes that part of ADR-025, and ADR-028; NFR-10, S4 §6.8). |
| **Production** | A commercial project that applies the product, under a paid contract (ADR-028). It is a condition under which a paid GPU may be used, not a release and not a phase of the development plan. A licence check on every model and dataset the project uses comes first. |
| **Second-option clip** | The registered Insta360 clip, in flat (single-lens) form, used for step 4 only when no fresh phone clip is available or the fresh clip and its spare both fail (ADR-025, S4 §6.5). |
| **Bench mode** | The viewer's `?bench=1` run: a fixed 10 s orbit at 1280 x 720 CSS px (pixel ratio 1) that ends in a `world2.viewer-bench/1` record (median and 1 % low frame rate, time to first frame, Gaussian count, bundle hash, browser, WebGL renderer). Recorded into `docs/results/viewer.json` by `world2 viewer bench-record` (S5-R7, S5-A10). |
| **Test hook** | `window.__world2` in the viewer, present only with `?test=1`: `state()`, `ready`, `seek(frame)` and friends for the Playwright smoke test. Absent in a normal session. |
| **`first_frame_s`** | The bench record's time to first frame: seconds from the start of navigation (the page's `performance` time origin) to the first frame the viewer draws, so it includes fetching and parsing the bundle. S5-A10 asks at most 10 s `[estimate]` from a local server. |
| **Piece** | One `.ply` splat file of a viewer bundle (`pieces/obj_<id>.ply` in the object's own frame, or `pieces/background.ply` in the world frame with id −1), listed in `bundle.json` with its id and Gaussian count; the viewer draws each as one splat object, and an object's box and handle are drawn beside it. |
