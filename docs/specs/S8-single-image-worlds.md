# S8 — Single-image worlds and completion (roadmap step 8)

- **Status:** proposed 2026-11-14 (ADR-022); release v2.0; not started. Thresholds tagged `[estimate]` await the owner
- **Last updated:** 2026-12-16 (boundary with measured site updates)
- **Related:** `docs/05-prd.md` (FR-J1 … FR-J9, FR-E3, NFR-1, NFR-5, NFR-8, NFR-9), `docs/04-roadmap-and-risks.md` (§4), `docs/specs/S3-object-edit.md` (hole measurement), `docs/specs/S5-browser-viewer.md` (bundle), `docs/specs/S7-few-view-worlds.md` (coverage, unknown floor), `memory/DECISIONS.md` (ADR-011, ADR-012, ADR-022)

## 1. Intent

S7 gives a world that stops where the photos stop. This step fills what no photo saw: the patch
behind a moved object, the far side of a room, and, at the limit, everything outside one photo.
**One photo goes in and a world comes out, with every generated part marked, generated once, and
never shown as observed.**

A generated surface cannot count as observation, alignment evidence or proof of change in
[S6](S6-360-footage.md) or [S6b](S6b-phone-at-scale.md). A single panoramic still remains
an S8 option. A measured installation requires a translated walk.

## 2. Where things stand

| Piece | What exists | Gap |
|---|---|---|
| Provenance | `GaussianSet` holds `means, quats, scales_log, opacities_logit, sh0, shN, object_ids, meta`. `SceneObject` has `confidence`, `source`, `cls_source` | Nothing says whether a Gaussian or an object was observed or generated |
| Holes after an edit | S3 measures `hole_fraction` and shows the hole (proposed, not built) | Nothing fills it |
| Unobserved regions | S7 marks and blocks them (proposed, not built) | Nothing completes them |
| Generative model | The optional Wan2.1 LoRA refiner repaints proxy video (M5, ADR-011, ADR-012) | It is not an inpainter or a 3D completer, and it runs at render time, which this step does not allow for completion |
| Backend and probe pattern | `refiner/backends.py` (`RefinerBackend`, `TinyBackend`, `get_backend`), `refiner/probe.py` | To be reused |
| One photo as input | — | No path |
| Viewer | S5 shows the splat with boxes and names (proposed, not built) | No way to see what was generated |

## 3. Goals, non-goals, anti-goals

**Goals**

- A provenance mark on every Gaussian and every object, kept through every stage.
- Fill the area an edit exposes.
- Complete the unobserved regions of a few-view world.
- Build a world from one photo.
- Generate once, then freeze: the completed splat is an artifact like any other.
- Report honestly: what was generated, how much, and how it compares with the real place.

**Non-goals**

- Generating anything at render time. The splat stays the renderer.
- A world from text alone, with no photo.
- An endless world. Completion stops at a stated distance from what was observed.
- Training a generative model from scratch.
- Photoreal views far outside the input photo as a gate.
- Generated worlds as a basis for real-robot motion (PRD §6, spinoff rule).

**Anti-goals**

- Do not present generated content as observed, in any render, report, page or viewer.
- Do not quote a number from a generated region without saying so.
- Do not regenerate silently. The same scene must not look different on the next run.
- Do not alter observed Gaussians while completing.
- Do not use generated content to raise a headline number of a dense scene.

## 4. Requirements

All rows belong to release v2.0 (PRD §7).

| ID | Requirement | Pri | PRD |
|---|---|---|---|
| S8-R1 | A per-Gaussian provenance field in the splat artifact (`.pt` and `.ply`): observed or generated. Absent means observed. | P0 | FR-J1 |
| S8-R2 | `scene_program.json` v2: an observed fraction per object, a generated fraction for the world, and a `completion` block. v1 files load as fully observed. Schema, tests and docs change together. | P0 | FR-J1, NFR-5 |
| S8-R3 | A `Completer` protocol with a CPU stand-in. Candidates compared in a bake-off; go or no-go on a T4 by ADR, with the licence. | P0 | FR-J8, NFR-9 |
| S8-R4 | A `complete` stage: seeded and resumable; it writes the completed splat, its hash, the provenance and the updated program. | P0 | FR-J5 |
| S8-R5 | Mode `fill`: fill the area an edit exposes (was S3-R12). | P0 | FR-J2 |
| S8-R6 | Mode `extend`: complete the unobserved regions of a few-view world; lift the unknown-floor block only where generated floor and obstacles exist. | P0 | FR-J3 |
| S8-R7 | Mode `single`: one photo and one scale number to a full world. | P0 | FR-J4 |
| S8-R8 | The one-call render gains a provenance channel beside rgb, depth and segmentation. | P0 | FR-J6 |
| S8-R9 | Reports give the generated fraction, split metrics into observed and generated, and flag every plan that crosses a generated region. Results pages label such worlds. | P0 | FR-J6, FR-J7 |
| S8-R10 | Evaluation by withholding on a benchmark scene. | P0 | FR-J7 |
| S8-R11 | The viewer bundle carries provenance and the viewer can show it. | P0 | FR-J6 |
| S8-R12 | Determinism: rollouts on the frozen artifact are byte-identical per seed and program hash; a second generation with the same seed is compared and reported. | P0 | FR-J5 |
| S8-R13 | Targets for the metrics on generated regions are proposed after the first measurement and settled by ADR. | P0 | FR-J7 |
| S8-R14 | One 360 photo as input, through the S6 view cutter. | P1 | FR-J9 |
| S8-R15 | Several alternative completions of one scene, to choose from. | P2 | — |

## 5. One-photo guide

- Use the main (1×) lens, held level, at eye height.
- Stand in a corner or a doorway, so the photo shows the floor and at least two walls.
- Keep the lights on and steady.
- Write down the height of the phone above the floor. Without it the world has no scale.

| Mistake | Result |
|---|---|
| No floor in the photo | No ground plane; the capture stage fails and says so |
| A close-up of one object | Almost everything is generated; the report will say so |
| No height written down | The world is labelled unscaled |

## 6. Design

### 6.1 Principles

1. **Generate once, then freeze.** Generation is a build step. Its output is baked into the splat,
   hashed and named in the manifest. Rendering, simulation and planning never call a generative
   model.
2. **Provenance travels.** Every Gaussian and every object knows whether it was observed. Every
   stage keeps the mark; none may drop it.
3. **Observed content is not touched.** Completion adds Gaussians. It does not move, recolour or
   remove observed ones.
4. **One declared number gives scale.** Camera height or a known length. Without it the world is
   labelled unscaled.
5. **Numbers come with their labels.** A metric on a generated region is reported, not gated, until
   an ADR sets a target.

### 6.2 Provenance contract

- **Splat.** `GaussianSet` gains `provenance`, one byte per Gaussian: 0 observed, 1 generated. In
  `splats.ply` it is an extra property; viewers that do not know it should ignore it `[verify]`
  (NFR-6). A file without the field is fully observed.
- **Rules.** A Gaussian fitted to photo pixels is observed. A Gaussian created by a completer is
  generated and stays generated. An edit (S3) keeps the mark of whatever it moves or copies.
- **Scene program v2.** Each object gains `observed_frac`: the opacity-weighted share of its
  Gaussians that are observed. An object below 0.5 `[estimate]` has `source: generated`. The program
  gains `generated_frac` for the world and a `completion` block: backend, version, licence, seed,
  mode, and the hash of the completed splat.
- **Compatibility.** A v1 program loads as v2 with every object fully observed and no `completion`
  block. Worlds from dense captures stay 100 % observed. The schema, its tests and `docs/01` change
  in one commit (NFR-5).
- **Floor.** The occupancy grid of S7 gains one more distinction: a known cell is either observed
  or generated. Unknown stays unknown.

### 6.3 The completer

```python
class Completer(Protocol):
    name: str
    licence: str

    def complete(self, splat: GaussianSet, cameras: Cameras, region: CompletionRegion, seed: int) -> GaussianSet: ...
```

- It returns only new Gaussians, all marked generated. A test checks that the observed Gaussians
  are byte-identical before and after.
- **The stand-in is useful by itself.** `plane_patch` extends the supporting plane (floor or wall)
  into the region and takes its colour from the neighbouring Gaussians. It needs no model, runs on
  a CPU, and is the baseline every generative candidate must beat.
- **Candidates**, all `[verify]` for T4 fit, licence and quality:
  1. render, inpaint, lift: render colour and depth from cameras that look at the region, inpaint
     the colour with an image model, estimate depth and align it to the depth around the hole,
     lift to Gaussians, then optimise only the new Gaussians for a few steps;
  2. a camera-controlled video model that produces extra views, which then go through the S7 path
     as generated views;
  3. a feed-forward image-to-splat model.
- **Bake-off.** Each candidate that passes the licence check is probed on a T4 and run on mode
  `fill`. The choice and the go or no-go go into an ADR.

### 6.4 Mode `fill`: the area an edit exposes

- **Region.** The hole that S3 measures: pixels in the affected views that show nothing after the
  object moved, lifted to a 3D region on the supporting plane.
- **Method.** `plane_patch` first. A generative completer where the patch is not enough.
- **Checks.** Outside the hole, the filled render matches the unfilled one at ≥ 40 dB PSNR
  `[estimate]`. `hole_fraction` is reported before and after. Every new Gaussian is marked
  generated.
- **Use.** `world2 edit` (S3) gains `--fill`. Without the flag, S3 behaves as specified: the hole is
  shown.

### 6.5 Mode `extend`: the unobserved regions of a few-view world

- **Region.** Unknown floor cells and the space above them, up to `max_extent_m` beyond the observed
  floor (2 m `[estimate]`).
- **Order.** Floor first, by extending the floor plane. Then walls, by extending the observed wall
  planes until the room closes. Then contents, only with a generative completer.
- **Lifting the block.** An unknown cell becomes drivable only when generated floor exists there
  and the generated obstacles around it are compiled into the scene program as objects with
  `source: generated`. Otherwise it stays unknown and blocked, as in S7.
- **Plans.** A route or a rollout that enters a generated cell is flagged in the report. It is not
  forbidden; it is labelled.

### 6.6 Mode `single`: one photo

1. The S7 backend, or a monocular depth model, gives depth and a camera for the photo `[verify]`.
2. The pixels become observed Gaussians. This is everything the world knows as fact.
3. The floor is found and the declared height sets the scale.
4. Mode `extend` closes the room around the observed part, within `max_extent_m`.
5. The proxy, the simulator, the rollouts, the JEPA chain and the report run as for any scene.

Consequences to state plainly on the results page: most of a single-image world is generated; the
predictor is trained on rollouts that mostly show generated content; the planning numbers describe
a plausible room, not the real one.

### 6.7 Stage, command and outputs

```
uv run world2 complete --scene <name> --mode fill|extend|single [--edit <id>] --seed 0
```

Outputs under `artifacts/complete/<scene>/`:

| File | Content |
|---|---|
| `splats_completed.pt`, `splats_completed.ply` | Observed and generated Gaussians, with provenance |
| `scene_program.json` | v2, with `observed_frac`, `generated_frac`, `completion` |
| `completion.json` | Backend, version, licence, seed, mode, region size, counts, hashes |
| `manifest.json` | As every stage |

A scene that declares `complete` in its file makes later stages take the completed splat through
`find_input`. A scene that does not is untouched.

### 6.8 Evaluation

By withholding, on a benchmark scene whose dense world exists.

| What | Measure | Status |
|---|---|---|
| Inside the input photo's view | PSNR, SSIM, LPIPS on real views close to the input | reported |
| Generated regions, geometry | Depth error, free-space IoU and false-free rate against the dense world | reported |
| Generated regions, plausibility | Critic energy on rollouts through generated regions, beside observed ones | reported |
| Structural gates | MJCF loads and settles; deterministic rollouts; penetration limit | existing gates |
| Provenance | Generated Gaussians without a mark; observed Gaussians changed | must be 0 |
| Fill locality | PSNR outside the hole, filled against unfilled | ≥ 40 dB `[estimate]` |
| Regeneration | Same seed, second run: image distance between renders | reported; bit-identity not required `[verify]` |
| Generated fraction | Share of Gaussians and of floor cells | reported on every world |

### 6.9 Compute and the stop rule

- Probe: peak under 14 GB; one scene completed within 2 GPU-hours `[estimate]`.
- Step budget ≤ 12 GPU-hours `[estimate]`: probes and bake-off 2, `fill` 1, `extend` 3, two
  single-image worlds 6.
- New entries in the gate register, all `binding: false` until the ADR at the step exit:
  `S8.probe_peak_gb`, `S8.unlabelled_generated`, `S8.observed_changed`, `S8.fill_locality_psnr`,
  `S8.hole_fraction_after`, `S8.generated_frac`, `S8.false_free_generated`, `S8.regen_distance`,
  `S8.gpu_hours`.
- **Stop rule.** If no generative candidate passes the probe on a T4, `plane_patch` still ships for
  `fill` and for the floor and walls of `extend`. Whether the one-off generation stage may use a
  larger GPU, or v2.0 is re-scoped, is the owner's decision (PRD §11 Q13). The default is to stay on
  a T4 and re-scope by ADR.

## 7. Acceptance criteria

- [ ] **S8-A1** CPU: provenance survives a round trip through `.pt` and `.ply`; a file without it
  loads as observed; a v1 program loads as fully observed; the v2 schema validates; SimRoom from a
  dense capture is 100 % observed.
- [ ] **S8-A2** CPU: a completer returns only generated Gaussians and leaves the observed ones
  byte-identical.
- [ ] **S8-A3** CPU: `plane_patch` fills a hole made by a move on SimRoom: `hole_fraction` falls,
  pixels outside the hole match at ≥ 40 dB `[estimate]`, the fill is marked generated.
- [ ] **S8-A4** CPU: the render's provenance channel is 1 where a generated Gaussian is seen and 0
  elsewhere; the compositor carries it through.
- [ ] **S8-A5** CPU: `extend` on a few-view SimRoom lifts the block only where generated floor
  exists; a route through a generated cell is flagged; the remaining unknown cells stay blocked.
- [ ] **S8-A6** CPU: `single` on one SimRoom view runs from capture to report with the stand-ins,
  and the structural gates pass.
- [ ] **S8-A7** CPU: with the stand-in, the same seed gives the same artifact hash; rollouts on the
  frozen artifact are byte-identical.
- [ ] **S8-A8** CPU: reports and results pages label generated worlds; a metric on a generated
  region printed without its label fails a test.
- [ ] **S8-A9** CPU: the viewer bundle carries provenance and the viewer's provenance view shows it
  (S5 smoke test).
- [ ] **S8-A10** CPU: dense scenes are untouched; `make check` and `make e2e-cpu` pass.
- [ ] **S8-A11** Probe and bake-off: each candidate that passed the licence check was probed on a
  T4; an ADR records the choice, go or no-go, and the licence.
- [ ] **S8-A12** Real run: `fill` on the S3 demo edit of room, with the metrics of §6.8.
- [ ] **S8-A13** Real run: `extend` on a few-view world of room from S7.
- [ ] **S8-A14** Real run: `single` on one photo of a benchmark scene and on one photo the team
  took; both run end to end on a T4; the structural gates pass; the benchmark one is compared with
  its dense world.
- [ ] **S8-A15** Targets are proposed from S8-A12 … S8-A14 and settled by ADR; results pages are
  generated and labelled.

## 8. Build order

1. The provenance contract: splat field, program v2, render channel (S8-A1, S8-A4).
2. The `Completer` protocol, `plane_patch`, mode `fill` on SimRoom (S8-A2, S8-A3).
3. Licence check, probe and bake-off on a T4, ADR (S8-A11).
4. Mode `fill` on room with the chosen completer (S8-A12).
5. Mode `extend` (S8-A5, S8-A13).
6. Mode `single`: a benchmark photo, then an own photo (S8-A6, S8-A14).
7. Reports, viewer provenance view, results pages, targets, ADR (S8-A7 … S8-A10, S8-A15). P1 items
   after the exit.

Slices 1 and 2 need only step 3 (the hole measurement) and no GPU. Slice 5 needs step 7 at its
exit. Slices 3, 4 and 6 need Kaggle and the owner's answers to PRD §11 Q13 and Q14.

## 9. Risks and open questions

| Risk or question | Response |
|---|---|
| No generative candidate fits a T4 `[verify]` | The stop rule of §6.9. `plane_patch` covers `fill` and the room shell without a model. |
| Generated geometry is taken for measured geometry | Provenance is a schema field and a render channel; labels are tested (S8-A8); the spinoff rule forbids real motion on it. |
| The completed room is plausible and wrong | Depth error, free-space agreement and false-free rate against the dense world are reported for the benchmark scene. |
| Generation is not bit-reproducible on a GPU `[verify]` | The artifact is frozen and hashed after one run. Reproducibility is promised for everything downstream of it, not for the generation. |
| A model's licence forbids the intended release `[verify]` | Licence check before the probe; recorded per model (NFR-9); PRD §11 Q14. |
| The schema bump breaks existing scenes | v1 loads as fully observed; a test loads every committed fixture. |
| A single-image world trains a predictor on invented content | Labelled on the results page. The numbers describe that world, not the place. |
| The step absorbs the schedule | Build order goes from the cheapest useful mode to the hardest; each mode exits alone; the budget is fixed. |
| **Owner:** must every stage stay on a free T4? | PRD §11 Q13. Default: yes; otherwise re-scope by ADR. |
| **Owner:** are research-only model licences acceptable? | PRD §11 Q14. Default: yes while the release is not public; recorded per model. No release is public today (ADR-026, 2026-11-14), so the default holds unless the owner says otherwise. |

## 10. Calls made by the designer, and what is left to the builder

**Calls made**

- Generation happens once, at build time, and is frozen. Nothing generative runs at render time.
- Provenance is part of the contracts: a splat field, scene program v2, a render channel.
- Completion only adds; observed Gaussians are never changed.
- Three modes in rising difficulty, each useful alone: `fill`, `extend`, `single`.
- A model-free `plane_patch` is both the CPU stand-in and the baseline.
- Completion is bounded by `max_extent_m`.
- Metrics on generated regions are reported, and gated only after an ADR.
- A plan through a generated region is flagged, not forbidden.

**Left to the builder**

- Which completer, after the bake-off.
- How the hole in the images becomes a 3D region.
- The colour model of `plane_patch`.
- How the room is closed when only one wall was seen.
- The measure of image distance for the regeneration check.
- The exact fields of `completion.json`.
