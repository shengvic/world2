# Phone capture runbook

- **Status:** active
- **Last updated:** 2026-12-28 (§10: why the breakdown's two rates cannot be compared on the original proxy), 2026-12-28 (§10: the drive breakdown reads only a finished run; what `run_status`, `complete` and the `metrics_*` flags say; where `--out` may not lie), 2026-12-20 (separate flat and spherical projection checks), 2026-12-16 (which capture path to use), 2026-12-15 (completed C3 B comparison), 2026-12-14 (separate verification record for the frozen chain), 2026-12-12 (§10: a coverage setting for `living_room`, ADR-048 C3 B, built and not run: the setting, why 0.005, its price and its rollback, and how to read the run with the drive breakdown; after review: the render check's hole result restated, and what the breakdown's `verified` and `caveats` say); 2026-12-07 (§10: the re-localisation reading after ADR-041: the control's miss keeps the error from being put on the photos alone); 2026-12-05 (§6: COLMAP starts from an empty result, the folders moved by hand on 2026-12-03; §7: the exit codes of an unknown id and a missing clip, what a promotion leaves out and refuses; §10: each number with its source, the re-localisation search's start and end distances, the carried-over camera height, the claims worded as measured); 2026-12-04 (§10: the chain on Kaggle, the results of `living_room`, the camera height as measured, whether the pre-flight warnings were right); 2026-12-03 (§10: the own-place findings, four recordings of the living room; the opening paragraph); 2026-12-02 (§8: a later COLMAP model grows through every frame it links to); 2026-12-01 (§7 and §8: pre-flight warns on a portrait clip, `orientation`); 2026-11-27 (§8 and §9: the capture stage refuses a lens fit with unequal focal lengths; §9: the first rehearsal's findings; §7: format-fail sentences, the threshold source, what follows a pass)
- **Related:** ../specs/S4-phone-capture.md (§5 guide, §6.1 scene file, §6.2 pre-flight, §6.3 lens); ADR-025; ADR-027 (memory/DECISIONS.md)

**When to use this guide.** This is the working S4 dense flat path and the basis for future
small-site phone setup. The proposed first managed installation follows the [360° guide](../specs/S6-360-footage.md#5-360-capture-guide).
For targeted phone checks against an existing revision, see the [S6b proposal](../specs/S6b-phone-at-scale.md).
Those workflows are still planned. Keep separate camera sessions out of a shared `paths` input.

This is the guide for the person holding the phone (S4 §5, carried over unchanged), then the steps to
register the clip, check it and hand it over. It needs no code until section 6, the scene file. The owner
records the step-4 clip (ADR-027). The guide's numbers are first proposals. What the first clips showed is
in section 9 (the rehearsal) and section 10 (the owner's living room).

**Current verification.** [The 2026-12-15 comparison](living-room-verification.md) records the
three original PLY approvals, colour correction, independent workload and one-room pilot. The
candidate reached 14/20 goals on C3 B. Restart quality and mask agreement failed. Section 10
describes the original sessions. Their metrics and timestamps remain unchanged.

## 1. Set up the phone

- Use the main (1×) lens. Not ultra-wide, not a 360 camera, no portrait or cinematic mode.
  (A 360 camera has its own guide in S6 §5.)
- Hold the phone in landscape. Record 4K or 1080p at 30 frames a second. 1080p is enough: frames
  are shrunk to 1,280 px on the long side before use. That is the scene file's `max_side: 1280`;
  the code default is 1,024 and stays so, which is why the scene file must say 1280.
- One lens for the whole clip. Do not zoom, and do not let the phone switch lenses: the pipeline
  fits a single camera to every frame.
- Save in the phone's most compatible format: H.264, standard dynamic range, `.mp4` or `.mov`
  `[verify]`.
- Lock exposure and focus if the phone allows it. Turn HDR video off `[estimate]`.
- Leave ordinary stabilisation on; avoid any mode that crops heavily `[verify]`.

## 2. Set up the room

- One room, roughly 10–40 m² `[estimate]`. Lights on and steady. Close curtains if windows blow out.
- Choose a room with nothing sensitive in view. The clip is uploaded to a hosted service, so take
  out or turn away anything you would not put there: documents and post, name plates and
  addresses, photos of people, whiteboards, and anything outside a window that identifies the
  place. If that cannot be done, use another room.
- No people or pets. Screens off. Cover or avoid large mirrors.
- Leave everything where you want it: the world keeps the room as filmed.
- Stand objects you may want to move later a hand's width clear of walls and of each other.
- Move nothing once recording starts.

## 3. Walk

- Go slowly: a shuffle, about a third of a metre a second.
- Travel sideways around the room. Do not stand and pan: a camera that only turns gives no depth.
- Three loops facing inward, then one facing the walls:
  1. chest height, about 1.4 m, level;
  2. head height, about 1.8 m, tilted down;
  3. low, about 0.7 m, tilted slightly up;
  4. chest height again, facing outward along the walls.
- Finish each loop where it started and overlap by a few steps.
- Make the four loops about the same length, and hold the phone at one steady height on loops 1
  and 4. The size of the world is set from the median height of the camera over the whole clip
  (`stages.py`), so the two chest-height loops must make up half of it.
- Keep some floor in the picture most of the time. The floor fixes which way is up and how big
  things are.
- Stay half a metre or more from anything. See every surface from at least three places.
- Two to four minutes in all, as one clip. If you must stop, start the next clip looking at
  something the last one already showed. A longer clip adds no detail: the scene file fixes how
  many frames are taken (240 in the example below), so more minutes spread the same frames thinner.
- Record a second take. It is the spare.

## 4. Write down

- The height of the lens above the floor on the chest-height loops (1 and 4), in centimetres. It
  becomes `proxy.camera_height_m` in the scene file, in metres (140 cm is `1.40`).
- One length measured with a tape, half a metre or longer (a door width, a table edge), and what it is.
  It goes in the `eval.scale_check` block of the scene file (`name`, `metres`); the pixel marks `a` and
  `b` are added later. The proposed [scale check](../specs/S4-phone-capture.md#66-scale-check)
  applies to 360° installation in v1.0 and flat scenes in v1.1. Keep the measurement private
  with the clip until the check is implemented.
- Phone model, lens, resolution and frame rate.

## 5. Before you upload

Do all four before anything leaves the machine.

- [ ] Watch the clip once from start to end. If anything sensitive is in view, record again; do not
      upload it (ADR-025).
- [ ] Copy the original file, not a version sent through a messaging app. Keep the spare take too.
- [ ] Put the clip under `data/captures/` in the repository and nowhere else in the repository. That
      folder is ignored by git. As a second guard, `.gitignore` lists `*.mp4`, `*.MP4`, `*.mov`,
      `*.MOV`, `*.avi`, `*.mkv` and `*.insv`. No frame, splat, render or thumbnail of the place is
      committed either.
- [ ] Say in the session log who looked through the clip and that nothing sensitive was in view
      (S4-A11).

The shared capture registry does not take a phone clip yet. Today the scene file names the clip with
`capture.source.path`. When the registry does take it, the clip is registered there and named by ID.
Nothing already on the drive is moved, renamed or deleted (ADR-020).

## 6. Scene file

A new place is one file, `configs/scene/<name>.yaml`. This is the S4 §6.1 example with the clip named
by path:

```yaml
capture:
  source:
    kind: video
    path: data/captures/<file>.mp4       # or  capture: <registered capture ID>
                                         # or  paths: [...], several clips (below)
    target_frames: 240
    max_side: 1280                       # the guide's size; the code default stays 1024
    min_sharpness: 20.0
    matcher: sequential
    camera_model: OPENCV
    undistort: auto
  min_registered_frac: 0.9
  preflight: enforce
recon: {max_steps: 7000, cap_max: 600000}
proxy: {segmenter: sam2, align: floor, metric_scale: camera_height, camera_height_m: 1.40}
rollouts: {n_rollouts: 300}
```

Set `camera_height_m` to the height you wrote down, not to `1.40`. The scene file's `source` mapping
replaces the default one whole, so a key left out takes the code default below (from
`configs/capture.yaml` and `world2.capture.settings.CaptureSettings`).

| Key | Default if left out | Meaning |
|---|---|---|
| `source.target_frames` | 120 | frames taken from the clip (several clips: from all of them together) |
| `source.max_side` | 1024 | long side in pixels after shrinking |
| `source.min_sharpness` | 20.0 | frames blurrier than this are dropped |
| `source.matcher` | exhaustive | COLMAP matcher |
| `source.camera_model` | SIMPLE_RADIAL | lens model COLMAP fits; phones use `OPENCV` |
| `source.undistort` | auto | `auto`: resample to a pinhole camera above 0.5 px of distortion `[estimate]`; `true`: whenever the model has a distortion term; `false`: never, and the stage fails above 1.0 px `[estimate]` ("lens distortion of N px would be ignored") |
| `min_registered_frac` | 0.9 | the stage fails when COLMAP's largest model holds less than this share of the frames |
| `preflight` | enforce | `enforce` stops a clip that fails pre-flight before COLMAP; `report` records it and carries on |
| `preflight_thresholds` | the table in `configs/capture.yaml` | a scene may override a threshold key by key; nothing needs overriding for the first clip |

Undistorting crops the frames to their valid pixels. The manifest records `valid_area_frac` and
`source_used_frac`; `crop_unsuitable` is an advisory flag, true when the smaller of the two is
under 2/3. It warns and does not fail the run. If it is true, record again with a lens that distorts
less.

Re-running ingest clears `frames/images/` and `frames/distorted/` for a `photos` or `video` source,
so frames from an earlier run never mix with the new ones. COLMAP likewise starts from an empty
`colmap/` result: the database, `sparse/` and the pose files of an earlier run are removed first, so
`sparse/` holds only this run's models (the best in `sparse/0`; `colmap_info.json` records COLMAP's own
index of each). On 2026-12-03 the code did not do this yet: four model folders left by a diagnostic run of the
third recording were moved out of `living_room`'s capture folder by hand before it was promoted.

### Several loops of one place

If the loops were recorded as separate clips, one file each, name them all with `paths` instead of
`path`, in the order they were walked:

```yaml
capture:
  source:
    kind: video
    paths: [data/captures/<loop1>.mp4, data/captures/<loop2>.mp4, data/captures/<loop3>.mp4]
    target_frames: 240
```

- Give exactly one of `capture`, `path` and `paths`. `paths` takes video clips only, each named once.
- `target_frames` is the total over all the clips. One stride is shared, so a loop twice as long
  gives twice as many frames.
- The frames go to one `frames/images/` folder, numbered in clip order. `frames/meta.json` lists
  each clip and the frames taken from it.
- Every clip must decode to the same frame size: record every loop at one resolution and
  orientation. Clips of different sizes stop `capture-check` with exit code 2, and the capture
  stage before pre-flight.
- COLMAP fits one camera to all the clips. The registration report gives each clip's registered
  share and reprojection error, so a loop that registers badly, or much less accurately than the
  others, shows in its own line. The gate stays the share over all the clips.
- The clips must see each other: start each loop looking at something an earlier loop showed.
  Pre-flight's Join check warns when a clip shares no view with the others (section 7).

## 7. Check the clip

```
uv run world2 capture-check --scene <name> [--out out/preflight]
```

It runs on the CPU, reads at most 240 frames shrunk to 640 px on the long side `[estimate]`, prints one
line per check, then one line per soft stretch over 2 s (`soft stretch <clip>: <start>–<end> s (<seconds> s)`,
times from the start of that clip) and writes `out/preflight/<scene>/preflight.json` (schema
`world2.preflight/1`), which lists the same stretches under `soft_runs`.

For several clips (`paths`) it reads at most 240 frames from each clip, so it may take up to two
minutes per clip. It prints one line per clip first (`clip <name>: <seconds> s, <n> frames kept`),
then one line per check, pooled over the clips, with a tenth check, Join, then the soft stretch lines. The
report lists each clip as well.

| Overall | Meaning | Exit code |
|---|---|---|
| pass | every check is within its limits | 0 |
| warn | the clip can be used; something is worth fixing | 0 |
| fail | the clip is refused; the capture stage stops before COLMAP when `preflight: enforce` | 1 |
| (none) | a configuration or source error: the scene's kind is not `video` or `photos`, the source names none or more than one of `capture`, `path` and `paths`, a registered capture cannot be resolved (an unknown ID included), a threshold key is unknown, a `path` or an entry of `paths` does not exist ("capture source not found: …"), or the clips of `paths` decode at different sizes ("the clips decode at different sizes (…); record every loop at one resolution and orientation"). A file that exists but does not open is a format fail (exit 1) | 2 |

Every check prints its status and a sentence, whatever the status; on a pass the sentence says what was
measured (for example "N frames would be kept"). The sentences of a warn or a fail, what each means and
what to do:

| Check | Sentence (as printed) | What to do |
|---|---|---|
| Format, fail | "Raw .insv has no stitched projection." | Use a flat phone export here. For a spherical installation follow [S6](../specs/S6-360-footage.md#62-projection). |
| Format, fail | "`<file>` does not open as a video; record a phone .mp4 or .mov clip" | copy the original file again, or re-record |
| Format, fail | "`<file>` opens but no frame decodes; re-export the clip as H.264 .mp4" | re-export the clip as H.264 `.mp4` |
| Format, fail | "`<file>` could not be read (`<error>`); check the file" | copy the original file again |
| Format, fail (photos) | "`<folder>` is not a folder of photos; point the source at the folder" | point `path` at the folder that holds the photos |
| Format, fail (photos) | "no readable photo in `<folder>`; use .jpg or .png files" | put `.jpg` or `.png` photos in the folder |
| Format, warn | "the clip is N s long, under 60 s; walk the place more slowly or cover more of it" | walk more slowly |
| Projection, fail | "Ambiguous projection." | For a 2:1 flat video specify `pinhole` with matching export provenance. A confirmed sphere uses [S6 preflight](../specs/S6-360-footage.md#67-pre-flight-for-360-footage). |
| Orientation, warn | "the frames are W × H, portrait: a portrait frame sees less to each side, so a close wall can fill it and frames stop linking; hold the phone in landscape (the capture guide)" | record again with the phone held in landscape |
| Frame count, fail | "only N frames would be kept, under 80; record a longer, steadier clip" | record again, slower and steadier |
| Frame count, warn | "N frames would be kept, under 150; a longer or slower walk gives a better world" | optional: a slower walk |
| Sharpness, warn or fail | "N% of sampled frames are blurred (sharpness under 20); move more slowly, add light, hold the phone steady, and stay back from plain walls and doors" | record again: slower, with more light, the phone held steady, about 1.5 m or more from plain walls and doors |
| Soft stretch, warn | "`<clip>` has no sharp frame for N s (A–B s); COLMAP can lose the walk there: stay back from plain walls and doors, keep furniture or an edge in view, and slow down" (it names the longest stretch; when others run over 2 s too, ", and K more stretches run over 2 s" comes before the semicolon) | stay about 1.5 m or more from plain walls, panels and doors; keep furniture, a floor edge or the ceiling line in view; slow down; re-take that part of the loop if the stage then rejects the capture |
| Exposure, warn | "N% of sampled frames are badly over- or under-exposed; avoid pointing at windows and lamps, and lock exposure" | close curtains, lock exposure |
| Overlap, fail | "N% of neighbouring frames share too few features; move more slowly so views overlap" | slower walk |
| Overlap, warn | "neighbouring frames shift by N% of the width; slow down or turn more gently" | slower walk |
| Parallax, fail | "the camera turns but does not travel" | walk sideways around the room; do not pivot |
| Parallax, warn | "N% of moves are turns on the spot; walk sideways around the place instead of pivoting" | travel more |
| Loop, warn | "the end of the walk does not see the start; finish where you began, facing the same way" | close the loops |
| Format, warn (several clips) | "the clips are N s long in all, under 60 s; walk more slowly or cover more" | walk more slowly |
| Loop, warn (several clips) | "the end of the walk does not see its start in `<clip>`; finish each loop where you began" | close that loop |
| Join, warn (several clips) | "`<clip>` shares no view with `<first clip>` or a clip joined to it; COLMAP may build a separate model for it; let each loop cover part of another's route" | record that loop again, starting at something an earlier loop showed |

Thresholds (`configs/capture.yaml` under `preflight_thresholds`; a scene file may override them key by key,
section 6). Width within 2% of twice the height, inclusive, requires projection evidence before
flat preflight. A flat clip under 60 s receives a format warning. Orientation warns when the
decoded frame is taller than wide (portrait), with no numeric threshold and no fail
level (not checked for a photo folder); frame count warn under 150, fail under 80; sharpness warn over
20 %, fail over 40 %; soft stretch warn over 2 s, no fail level; exposure warn when over 20 % of sampled
frames are badly exposed, a frame being badly exposed when over 10 % of its pixels are clipped (grey level 5 or below, or 250 or above);
overlap warn over a 25 % median shift, fail when over 10 % of pairs do not link; parallax warn over 50 %,
fail over 80 % `[estimate]`. For several clips the same limits apply
to the pooled values: the summed duration, the frames kept from all clips, the blurred and exposed shares
over all sampled frames, and the neighbour pairs inside each clip judged together. A soft stretch is
measured inside one clip, never across two; the longest of any clip is compared with the limit. Join has
no number; it only warns.

A check that could not be measured prints `not_checked` with the reason. Pre-flight does not detect
moving people, mirrors or something moved mid-capture; the report says so, and sections 2 and 3 are
what guards against them.

If the stage stops after pre-flight because COLMAP registered less than `min_registered_frac` of the
frames, the message names the lost stretches by frame name and suggests, in order: `matcher: exhaustive`,
a higher `target_frames`, the spare take. There is no automatic retry. For several clips the message
adds one line per clip, `<clip>: <n> of <m> frames registered`.

After a pass or a warn, run the capture stage on this machine, `uv run world2 stage capture --scene <name>`
(on macOS as its own command, below), then promote its output and run the later stages on Kaggle as
`docs/runbooks/kaggle-run.md` sets out: section 3, "An own capture", for the promotion, and section 2 for
the stages in order. The promotion leaves out `colmap/database.db*` and `frames/distorted/`, and refuses to
upload when a text file of the folder holds an absolute local path; it does not look at what else the folder
holds, so read the folder before you promote it.

### On macOS

pycolmap and torch each bring their own OpenMP runtime (`libomp`), and on macOS the two cannot share
one process: the process stops with `OMP: Error #15`. `uv run world2 stage capture --scene <name>`
therefore loads no torch for a clip or photo source; a test (`tests/test_capture_no_torch.py`) keeps
it so. Run the capture stage as its own command, not inside one process with a later stage: `recon`
and the stages after it load torch. `KMP_DUPLICATE_LIB_OK` is not used, because it can give wrong
results silently.

## 8. What goes wrong, and what it looks like

| Mistake | Result |
|---|---|
| Walking fast, or low light | blurred frames are dropped; gaps; cameras fail to register |
| Panning on the spot | cameras register but geometry is flat or folded |
| Bare walls filling the frame | registration breaks at that stretch; pre-flight's Soft stretch check reports it when it lasts over 2 s (section 7) |
| Two parts of the place joined only through a stretch that does not link | COLMAP makes several models (the manifest's `n_models`, `model_sizes`); the fraction counts the largest. The mapper lets a later model grow through every frame it links to, so parts that link somewhere else end in one model; the frames of the dead stretch still do not register |
| Loops not closed | the room drifts; walls doubled |
| Little floor in view | tilted or wrongly sized world |
| Something moved mid-capture | ghosts in the splat |
| Ultra-wide or 360 lens | refused, or bent geometry |
| The phone was held upright | pre-flight warns `orientation`; record in landscape |
| A level walk that only turns, with `camera_model: OPENCV` | the capture stage stops: "the fitted lens has unequal focal lengths"; use `camera_model: RADIAL`, or record loops at more than one height |

## 9. Rehearsal findings

First rehearsal, 2026-11-26 (S4 §8 slice 4), on the CPU of the development machine (macOS). The clip is the
registered Insta360 clip `VID_20260819_110911_00_004`, in flat form: 3840 × 2176, 159.3 s, 4775 frames at
29.97 fps. The scene file is `configs/scene/rehearsal_flat.yaml`: `target_frames: 240`, `max_side: 1280`,
`matcher: sequential`, `camera_model: OPENCV`, `undistort: auto`, `preflight: report`, `private: true`.
There was one capture run, with no change to a threshold or a default. The owner has not looked through
the clip, and nothing of it left `artifacts/`.

**Pre-flight** (`capture-check`): overall warn, exit 0. The report took 239.1 s (258 s wall); inside
the stage it took 252.2 s.

| Check | Status | Value |
|---|---|---|
| format | pass | 159.33 s |
| projection | pass | 1.7647 (3840 × 2176) |
| frame_count | pass | 252 frames would be kept (stride 19) |
| sharpness | pass | 0 % blurred |
| soft_run | pass | 0.0 s; `soft_runs` empty |
| exposure | pass | 0 % badly exposed |
| overlap | pass | median shift 1.66 % of the width; 0 % of pairs unlinked |
| parallax | pass | 1.67 % of moves are turns on the spot |
| loop | warn | the end of the walk does not see the start |

**Capture stage** (`uv run world2 stage capture --scene rehearsal_flat`): status `done` in 1035.6 s
(17.3 min). The phases, from the log:

- pre-flight: 252 s;
- ingest of 252 frames at 1280 × 725: about 213 s;
- SIFT extraction: about 104 s;
- sequential matching: about 149 s;
- mapping: about 293 s;
- lens step and resampling: about 5 s.

| Figure | Value |
|---|---|
| `registered_frac` | 1.0 (252 of 252; gate 0.9: passed) |
| models, `model_sizes` | 1, [252] |
| lost stretches | none (`unregistered` empty) |
| `mean_reproj_error` | 0.527 px; 72,280 points |
| `camera_model`, params | `OPENCV`: fx 431.90, fy 1902.94, cx 640.0, cy 362.5, k1 −0.09803, k2 0.009804, p1 −0.0000143, p2 −0.000759 |
| `max_distortion_px` | 226.25 px, so `undistort: auto` resampled the frames: `undistorted` true |
| size before → after | 1280 × 725 → 1280 × 725 |
| `valid_area_frac`, `source_used_frac` | 1.0, 0.7837 |
| `crop_unsuitable` | false (the smaller share, 0.784, is above 2/3) |
| ingest record | `world2-20261126T170859Z-fdd61a` |

**Findings**

1. The lens fit is not physical. The frames have square pixels (3840 × 2176 scaled by one third), so fx and fy
   should be nearly equal. COLMAP's `OPENCV` fit gives fy 4.41 times fx. With those values the field of view is
   112° across and 22° high; with fy equal to fx it would be 80° high. The cause is the motion:
   - the camera's vertical axis stays within 0.43° of one direction in every registered frame (median 0.15°);
   - the camera centres move 0.013 model units vertically against 5.74 across;
   - the view turns through 114°, about that one axis only.

   For a level walk that only turns left and right, scaling the world's height and fy together changes
   no projection except through the distortion terms. That leaves fy almost free, and `OPENCV` fits fx and
   fy separately; `SIMPLE_RADIAL` and `RADIAL` share one focal length. The Insta360 export keeps its horizon
   level `[verify]`; a phone held level may come close to that. So `max_distortion_px`, both crop shares,
   the poses and the sparse points of this run rest on a fit that is not physical. The 0.527 px
   reprojection error does not show the fault. The capture stage does not check the fit, and the spec
   (§6.3) prescribes `OPENCV` for phone and wide-lens scenes, `living_room` included. Whether to tie fy to
   fx or check the fit is a decision for the spec, not for this rehearsal; nothing was changed.
   Since then the capture stage refuses such a fit (S4 §6.3 step 5: `focal_aspect`, fy ÷ fx, outside 0.90
   to 1.10); this rehearsal has not been run again.
2. The lens path runs end to end on real wide-angle footage: COLMAP `OPENCV`, the distortion figure, the
   decision under `auto`, the resampling, the crop shares, and the ingest record in the registry.
3. Pre-flight took 239 to 252 s on this 159 s 4K clip, read from the USB drive, probably while another
   CPU-heavy process was running (the machine's load was not measured). The spec estimates under two minutes (S4-R2 `[estimate]`, §6.2); it was about twice
   that.
4. No code fault stopped the run. The only warning was COLMAP's notice that SIFT extraction uses every
   CPU thread.

**Qualification as the second option (§6.5).** The clip passes pre-flight (warn) and registration (1.0, one
model). The §9 crop rule reads "not unsuitable", but that figure comes from the fit in finding 1, so the
rule is not settled. On this run, therefore, the clip does not qualify. It could once the lens question
is decided and a run gives a physical fit. The owner must also look through it before any upload (§6.5).

## 10. Own-place findings

The owner's living room, recorded on an iPhone 15 with the main lens, on the CPU of the development machine
(macOS). The scene file is `configs/scene/living_room.yaml`: `target_frames: 720`, `max_side: 1280`,
`min_sharpness: 20.0`, `matcher: exhaustive`, `camera_model: OPENCV`, `undistort: auto`,
`min_registered_frac: 0.9`, `preflight: enforce`, `private: true`. The room was recorded four times. The
first three recordings did not pass and were not used; no threshold, pre-flight limit or scene default was
changed for any of them. Everything here is a number: no image of the place is in git.

### The four recordings

| | First, 2026-11-24 | Re-take, 2026-12-01 | Third, 2026-12-02 | Fourth, 2026-12-03 |
|---|---|---|---|---|
| Clips | 3 (`IMG_1622`, `1624`, `1625`) | 3 (`IMG_1798` … `1800`) | 4 (`IMG_1805` … `1808`) | 2 of 4 (`IMG_1820`, `1821`) |
| Held | portrait | portrait | landscape | landscape |
| Heights | chest, above head, below knee | chest | not stated | chest |
| Length in all | 178.1 s | 229.1 s | 318.8 s | 221.2 s |
| HDR video | on (HLG) | on (HLG) | on (HLG) | off (`bt709`) |
| Pre-flight | warn | **fail** | **fail** | warn |
| Blurred share (warn 0.20, fail 0.40) | 0.385 | 0.385 | 0.283 | 0.174 |
| Neighbours that do not link (fail above 0.10) | 0.054 | 0.126 | 0.124 | 0.096 |
| Frames kept | 469 | 471 | 530 | 610 |
| `registered_frac` (gate 0.9) | 0.648 (304) | 0.501 (236) | 0.48 (256) | **0.926 (565)** |
| Models, sizes | 4: 304, 105, 19, 3 | 5: 236, 132, 27, 19, 2 | 3: 256, 234, 2 | 1: 565 |
| Mean reprojection error | 0.682 px | 0.651 px | 0.658 px | 0.638 px |

- The first recording was run once more at `target_frames: 960`, the one retry allowed: 0.642 (429 of
  668), four models. More frames did not join the lost part of the room.
- The re-take and the third recording failed pre-flight, which stops a capture of record. Each was mapped
  once with `-o preflight=report` to measure what pre-flight had predicted; the third was mapped again
  with `-o source.min_sharpness=12` (0.47, 278 of 593, five models). These are diagnostic runs, not
  captures.
- The fourth recording holds two more clips (`IMG_1822`, `IMG_1823`, 183.9 s, chest height) held in
  portrait. They are not used: the clips of one capture must decode to one frame size (section 6), and the
  guide asks for landscape.

### Why the first three failed

1. **Plain surfaces.** In the first and the third recording, the two where it was measured, the walk
   passed a stretch where a plain wall, a wardrobe or a cabinet door filled the frame, or where a turn
   blurred it. In the first recording the frames there
   hold a median of 22 to 70 keypoints, many of them under 20, against a median of 2,422 on the frames
   that registered. The sharpness limit drops most of them, and those that stay do not match their
   neighbours, so the chain of frames breaks at both ends of the stretch and COLMAP builds the room in
   pieces. In the third recording 74.7 s, 23 % of the footage, was of this kind.
2. **Portrait.** The first two recordings were held upright. The fitted camera then sees 34° sideways
   against 57° in landscape, so less of the room should carry from one frame to the next; this is inferred
   from the field of view, and portrait was not tested on its own. Pre-flight did not
   check it then; it warns now (`orientation`, section 7).
3. **A mapper default, in part.** COLMAP stops a later model once it shares 20 frames with an earlier
   one, so two halves of a room that do link can stay two models. On the third recording's own frames
   lifting that stop changed nothing (largest model 278 of 593 either way). With 369 more frames added
   through the turns it moved the largest model from 369 to 715 of 962 frames (0.74): more, and still
   under the gate. The capture stage now runs with the stop lifted and at most six models (section 8).
   The fourth recording was mapped with it and not without it, so its share in that result is not
   measured.

Denser sampling (720 to 960 frames, first recording: 0.64), a lower sharpness limit (20 to 12, third
recording: 0.47) and extra frames inside the weak stretches (third recording: 0.74 of 962 frames; 0.84 of
725 when only frames that link to a neighbour were added, at the lower sharpness limit) were each tried on
footage in hand. None placed 0.9 of the frames. The cause was in the recording, not in the settings.

### The capture of record (fourth recording, 2026-12-03)

**Pre-flight** (`capture-check`): overall warn, exit 0, 30.2 s (32.4 s wall), read at the time from a local
`capture-check` run; 39.6 s inside the stage (`out/capture/living_room/preflight.json`, `seconds`).

| Check | Status | Value |
|---|---|---|
| format | pass | 221.24 s in all (125.32 s and 95.92 s; 1920 × 1080, 30 frames a second) |
| projection | pass | 1.7778, both clips |
| orientation | pass | landscape, both clips |
| frame_count | pass | 610 frames would be kept (stride 9) |
| sharpness | pass | 17.4 % blurred (17.1 % and 17.9 % by clip) |
| soft_run | **warn** | longest 5.7 s (`IMG_1821`, 28.8–34.5 s); six more over 2 s (2.1 to 3.6 s) |
| exposure | pass | 2.1 % badly exposed |
| overlap | pass | 9.6 % of neighbours do not link (fail above 10 %); median shift 2.8 % of the width |
| parallax | pass | 37.9 % of moves are turns on the spot |
| loop | pass | both loops close |
| join | pass | the two clips link; none unjoined |

The `soft_run` warning was accepted: the mapping held one model above the gate, and the frames that did not
register come in runs of nine at most.

**Capture stage** (`uv run world2 stage capture --scene living_room`): status `done` in 1872.8 s
(31.2 min), one run, no retry.

| Figure | Value |
|---|---|
| frames kept | 610 of 6,636 (345 from `IMG_1820`, 265 from `IMG_1821`) |
| `registered_frac` | 0.9262 (565 of 610; gate 0.9: passed) |
| by clip | `IMG_1820` 0.9362 (323 of 345); `IMG_1821` 0.9132 (242 of 265) |
| models, `model_sizes` | 1, [565] |
| lost stretches | 45 frames in 8 runs of 1 to 9 frames: four in each clip |
| `mean_reproj_error` | 0.638 px over all observations; 61,405 points |
| by clip (mean over images) | 0.758 px and 0.788 px, both under twice the overall mean |
| `camera_model`, params | `OPENCV`: fx 1180.56, fy 1176.00, cx 640.0, cy 360.0, k1 0.07973, k2 −0.13452, p1 −0.00171, p2 −0.00075 |
| `focal_aspect` | 0.9961 (allowed 0.90 to 1.10) |
| `max_distortion_px` | 9.92 px, so `undistort: auto` resampled the frames: `undistorted` true |
| size before → after | 1280 × 720 → 1263 × 710 |
| `valid_area_frac`, `source_used_frac` | 0.9730, 0.9934 |
| `crop_unsuitable` | false |
| mapper | `max_model_overlap` 100000, `max_num_models` 6 |

Pre-flight's split of the 610 frames (347 and 263) differs from the stage's (345 and 265). Pre-flight
decodes at most 240 frames a clip and scales its kept count to the frames its stride gives (418 and 320,
`clips[].sampled` in `out/capture/living_room/preflight.json`), so its split is an estimate; the
difference was not looked into further.

Both clips are at chest height, so `proxy.camera_height_clip` is left unset and the world's size comes from
the median height of every camera, set to `camera_height_m: 1.40`: the owner's chest height as stated on
2026-11-24 for the first recording, carried over to this one and not measured again.

### Findings

1. A phone recording of an ordinary room can pass the capture gate with the settings above, on the fourth
   attempt. The same room, phone and settings gave 0.48 to 0.65 three times before. What differed in the
   recording that passed: landscape, HDR off, a blurred share of 17 % against 28 to 39 %, and 9.6 % of
   neighbours unlinked against 12.4 to 12.6 % in the two that failed pre-flight. These factors, and the
   mapper option of "Why the first three failed" item 3 and the use of two clips of four, were not measured
   apart, so which of them made the difference is not known.
2. The margin is small on both counts: 0.926 against 0.9, and 9.6 % unlinked against a fail line of 10 %.
3. Pre-flight's overlap check sorted the four recordings the right way round at its fail line: the two it
   failed mapped at 0.50 and 0.48, and the one it passed with this warning mapped at 0.926. The first
   recording passed it at 5.4 % and still mapped at 0.65; it was portrait, with the plain stretch in
   every loop. `soft_run` was added after it and `orientation` after the re-take, for those two causes.
4. The fit is physical: fy ÷ fx is 0.9961 on two loops at one height. The level-walk fault of the
   rehearsal (section 9, finding 1) did not appear.
5. Pre-flight took 54.3 s, 60.0 s, 209.3 s and 39.6 s on the four recordings (three, three, four and two
   1080p clips): 52 s a clip at most, inside the two minutes a clip of S4 §6.2 `[estimate]`. The figures
   are `seconds` in these pulled files under `out/capture/living_room/`:
   - first: `attempts/run3-target960/preflight.json` (the stage's);
   - re-take: `attempts/run4-retake-target720/preflight-capture-check.json`;
   - third: `attempts/run5-take3-target720/preflight-capture-check.json`;
   - fourth: `preflight.json` (the stage's).
6. The capture of record has one camera height, not the guide's three. Loops at three heights were
   recorded only in the first recording, which failed for the other reasons above. The re-take and the
   fourth recording are at chest height only (owner, 2026-12-01 and 2026-12-03); the third recording's
   heights were not stated. After the re-take the owner was asked for a chest-height trial loop first, on
   the same route. What was measured is that one height. The proxy's floor fit took the thin-floor path on
   the capture's 61,405 sparse points (3,221 inliers, tilt 1.54° to the camera-up hint, no warning) and
   reads the median camera 1.4596 capture units above the floor, spread 0.1605 ((p95 − p5) / median). The
   owner's chest height of 1.40 m (stated 2026-11-24, not taped, carried over) then gives a metric scale of 0.9592. On
   the proxy's 120 views the two clips' median heights are 1.363 m (`IMG_1820`, 69 cameras) and 1.426 m
   (`IMG_1821`, 51 cameras). The scale is not checked against a taped length (`S4.scale_error`, v1.1),
   and this capture does not say whether the guide's head-height and low loops help or hurt
   registration.
7. Whether the pre-flight warnings were right. First recording: `warn` (blurred share 0.385, over the
   0.20 warn line), accepted then because a warning does not stop a capture; it mapped at 0.648, so the
   warning was borne out. Re-take and third recording: `fail` on overlap (12.6 % and 12.4 % of neighbours
   unlinked); mapped for diagnosis only, at 0.50 and 0.48, so the fails were right. The third also warned on
   sharpness (0.283) and `soft_run`. Fourth recording: `warn` on `soft_run` only (longest soft stretch
   5.7 s against 2.0 s `[estimate]`), accepted on 2026-12-03 because the mapping placed 0.926 of the frames
   in one model, both clips above 0.91, with no lost run longer than nine frames. That warning did not stop
   registration; one capture does not say whether its 2.0 s line is too strict.

### The chain on Kaggle (2026-12-03 and 2026-12-04)

The capture was uploaded as the private dataset `world2-capture-living-room` (v1); every kernel of the chain
is private as well (checked 2026-12-04). The results page is `docs/results/living_room.md`; the acceptance
report reads **`fail`**: 16 pass, 1 fail, 6 pending, 1 exception, 9 not in scope. The binding fail is
`M4.planning`; the logged `S4.real_reloc_position` fails too.

**Commands.** An own capture is a private dataset, not a kernel, so the stages whose config lists `capture`
upstream are pushed without it: `--upstream ""` for recon, `--upstream recon` for proxy and
`--upstream proxy` for name_objects; the later stages keep their configured upstreams.

**Versions and times.** recon ran at `world2-src` 65 (commit `cb0a1fe`), every later stage at 67
(`4814eeb`); proxy is kernel v3 and name_objects v2, the rest v1. The times are each manifest's
`metrics.seconds` and the end of each kernel log (session time). Every manifest of this chain has
`started` equal to `finished`, so neither is read from those two stamps. name_objects and eval run on CPU
(`accelerator: null`) and are not GPU time.

| stage | `seconds` | log end (s) | GPU-hours on the page |
|---|---|---|---|
| recon | 726.55 | 783.7 | 0.2018 |
| proxy (v3) | 513.87 | 569.9 | 0.1427 |
| name_objects (v2, CPU) | 256.48 | 314.7 | — |
| rollouts | 743.00 | 798.3 | 0.2064 |
| reloc_real | 1380.61 | 1432.8 | 0.3835 |
| jepa_features | 248.52 | 319.8 | 0.0690 |
| jepa_train | 4290.96 | 4361.0 | 1.1919 |
| jepa_plan_eval | 210.13 | 302.3 | 0.0584 |
| eval (CPU) | 12.97 | 80.9 | — |
| total | | | **2.2538** (gate `S4.gpu_hours` 2.254, ≤ 6 `[estimate]`: pass, logged) |

The rule is the eval report's: the sum of `metrics.seconds` ÷ 3600 over the stages whose
`configs/kaggle/<stage>.yaml` names an accelerator, kernel start-up left out. Beside it, not in it: the two
failed proxy sessions below took 435.1 s (0.1209 h, to the last line of its log) and 598.7 s (0.1663 h),
0.2872 h together. Kaggle's own counter read 0.00 h used of 30 on 2026-12-03 and 2.67 h used on 2026-12-04
after the chain. rollouts and reloc_real each waited about 78 to 80 minutes in Kaggle's queue before they
started; the last three kernels did not wait.

**Proxy: two failed sessions and their fixes.**

1. Kernel v1 (`cb0a1fe`) was killed for memory after about 418 s; its manifest still reads `running`. The
   floor fit had run on the splat's Gaussian means, which hold floaters under the floor (8.65 % of the
   means lie more than 0.05 capture units under it, measured in a local check, 2026-12-04): it found 11
   inliers and a metric scale of 0.077 (0.9592 on the run of record), and at that scale `main_cluster`'s
   pair list grew past memory. The old fit on the capture's sparse points would not have been safe either: it
   gave a slab tilted 25.64° with 12.43 % of the points under it (local check, 2026-12-03). The RANSAC
   tolerances are in capture units, not metres. Fixes: a thin-floor path on the capture's sparse points
   (`7f95613`; the RANSAC path is unchanged), and `main_cluster` keeps its pair list only up to 5,000,000
   pairs and uses grid cells beyond that, with the same result (`923195e`; 96.8 million pairs at the right
   scale against 11.28 billion at the wrong one, peak 0.57 GB, local check 2026-12-04).
2. Kernel v2 (`923195e`) finished but failed the settle check: `sim_sanity.ok` false, `max_speed` 8.1016,
   object 46 moved 15.79 m. Object 46, dynamic, overlapped the smaller static object 27 by about 0.2 m on
   every axis and was launched out of the room: the overlap pass skipped every neighbour of smaller volume,
   against its own docstring and `docs/01` §6 (measured in a local diagnosis, 2026-12-04, whose text was not
   kept). Its manifest reads
   `done` all the same. Fix (`4814eeb`): a dynamic box that overlaps a neighbour by more than 3 cm on every
   axis is fixed, whatever the two sizes; of two dynamic boxes that overlap, both are fixed. Object 46 of
   `living_room` is now static, and object 11 of `mipnerf360_room` would become static on its next proxy
   run; no stored evidence was run again.

**Proxy v3, the world of record.** 69 objects (87 raw boxes, 128 groups, 4 walls), 10 dynamic. Mobility
(proxy `metrics.json`, `mobility`, counted by `settle_mobility` over all 69 objects): 22 rest on the floor and
5 on another object, whatever their mobility; of the 42 that rest on neither, the 21 still dynamic were fixed
(`fixed_unsupported`) and the rest were static already. Of the 27 that rest, 13 were dynamic; 3 of them
overlapped a neighbour by more than 3 cm on every axis and were fixed (`fixed_overlap`), which leaves the 10
dynamic. `fixed_thin` (6) counts the static boxes thinner than 0.1 m, whatever made them static. The floor
polygon is 129.36 m² and the room bounds −7.25 to 8.15 m by −3.82 to 4.58 m: far larger than the room,
because they follow the splat's extent, floaters included. The ceiling is the 2.6 m default. Mask
agreement: median 0.511 (`M2.mask_iou` ≥ 0.5: passes narrowly), mean 0.2925 before refinement and 0.4957
after, on 120 of 565 views. The settle check passes (`M2.mjcf_settles`; deterministic, largest penetration
3.733e-05 m, largest final speed 0.001819 m/s), **but two objects still move far while it settles**: object
51 by 1.489 m and object 25 by 0.114 m (`sim_sanity.moved`); the rest move under 6 mm. Naming (CLIP, kernel
v2): 11 of 69 objects named (0.159), mean confidence 0.452: table 4, bush 2, box, cabinet, sofa, television
and trash_bin 1 each. "bush" is an outdoor label in a living room.

**Rollouts.** 300 rollouts, 18,000 frames (A* 135, press 108, walk 57), deterministic. 46 % of the steps
are stopped, 36 % turning and 11.5 % blocked (108 rollouts, 2,071 blocked steps); the mean speed is
0.137 m/s. The robot's coverage mask blocks 63.6 % of its 0.1 m grid (measured in the local diagnosis of
2026-12-04 described under "Planning" below), so the robot moves in a few small pieces of floor. The M4 gates that pass
(`M4.latent_gain` 0.3798, `M4.pose_error` 0.06706 m, `M4.critic_auroc` 0.8404, logged `M4.blocked_auroc`
0.9599) were measured on that motion. They say less about this world than the same gates say about the
room scene. How many A* rollouts found no path was not measured.

**Training and critic.** jepa_train is the largest GPU item (1.1919 of 2.2538 h). On the rollout split the
gate reads, 630 held-out windows, the latent gain over copy-last is 0.4429, 0.4277, 0.3990, 0.3798, 0.3569
and 0.3511 at horizons 1 to 6; the pose head reads 0.06706 m and 2.367°; the blocked head 0.9599 AUROC
(precision 0.7589, recall 0.7759). The window split, reported beside it and not the gate's split, reads
far better (blocked AUROC 0.9961, pose 0.01821 m): windows of one rollout sit on both sides of it. The
critic's 0.8404 is a mean over three kinds of wrong clip: reversed 0.9922, shuffled 0.9778 and
wrong actions 0.5511, which is near chance.

**Planning: no episode ran.** `M4.planning` reads 0.0, and that 0.0 is a reading from zero episodes: in all
four arms the evaluation asked for 20 goals and skipped all 20 (`n_requested_goals` 20, `n_skipped_goals`
20, `n_goals` 0). The page prints it as "0 / 0" and "nan from nan". The cause was measured in a local
diagnosis on the proxy v3 program with the stage's settings (0.1 m cells, inflation 0.35 m, robot radius
0.3 m, coverage `min_frac` 0.1), 2026-12-04; its text is kept in
`out/diagnosis/living_room/plan-eval-free-floor/` (`sweep.txt`, `diag.txt`). The coverage mask keeps
56.52 m² of the grid (a region 14.4 by 6.8 m); box footprints, walls and cells outside the polygon take 23.37 m² of that. Free floor inside the
coverage, by inflation:

| inflation (m) | free floor (m²) | pieces | largest piece (m²) |
|---|---|---|---|
| 0 | 33.15 | 13 | 19.33 |
| 0.05 and 0.10 | 19.42 | 23 | 5.60 |
| 0.15 and 0.20 | 8.17 | 27 | 1.43 |
| 0.25 and 0.30 | 3.06 | 18 | 0.92 |
| 0.35 and 0.40 | 0.72 | 6 | 0.43 (0.9 by 1.0 m) |

At the stage's inflation under 1 m² of floor is free, in six pieces, the largest 0.9 by 1.0 m. The evaluation's sampler on that grid gave 0, 0 and 1 of 20 episodes for seeds 0, 1 and
2; without the coverage mask, or with it and no inflation, it gave 20 of 20. Rollouts still move because
their goal sampler differs: at least 1.0 m apart with no upper limit, the longest of up to 40 tries,
against 1.0 to 3.0 m and 50 tries in the evaluation. Ruling of 2026-12-04: zero episodes is a measured
result of this place; nothing is tuned and nothing is run again.

**A coverage setting for this place (C3 B, built 2026-12-12).** The owner's rulings of 2026-12-11
(ADR-048, decision 4, and its notes) took this up again: joining the mask after inflation (option E) sampled 2
of 20 goals on the stage's seed, so B, a coverage setting for this place, is built. The scene file sets
`coverage_min_frac: 0.005` under `rollouts:` and under `jepa_plan_eval:` (each stage reads its own section
through `load_stage_config`); a test holds the two equal and every other scene, and `blocked_motion` everywhere,
on the default 0.1. The [private comparison](living-room-verification.md) used the free T4 after
552/610 frames registered and the owner allowed the isolated blur warning. The earlier run above
stays the record. Why 0.005, measured by a CPU sweep on the downloaded proxy v3
output: 0.006 and under samples 20 of 20 goals on the stage's seed; 0.005 blocks 17.2 % of the grid instead of
63.6 %, leaves 20.52 m² of free floor (the largest piece 7.36 m²), samples 20, 18 and 20 goals on seeds 0, 1
and 2, and executed A* reaches 20 of 20 on seed 0. What it costs, measured: at every setting that samples 20,
76 to 85 % of the free floor is floor the default cut blocks (at 0.005, 15.81 of 20.52 m²), and that floor holds
62 Gaussians per m² below 0.3 m against 1377 on open floor above the cut. A CPU render check from still poses
split the 1,980 cells that 0.005 adds by their own density against the cut's reference: B, 0.1 and above (399
cells, 20 %); C2, 0.02 to 0.1 (951, 48 %); C1, under 0.02 (630, 32 %). The median hole share is zero in every
band; 6 % of C2's frames and 15 % of C1's are over 5 % see-through, against none from kept floor and none from
B; over all frames the comparison of B and of C2 with kept floor is inconclusive (each interval spans zero), and
C2's frames are far less sharp than from kept floor. Those
renders use SH0 colour on the CPU renderer, not the stage's gsplat with full SH, and still poses, not driven
rollouts, so they are not gate evidence (`docs/03` §4.8). Rollback: delete the two keys from the scene file.

**Reading that run by where the robot drove.** After the run is pulled, `uv run python -m
world2.eval.drive_breakdown --run <pulled artifacts/jepa_plan_eval/living_room> --proxy <its proxy folder> --out
<a file outside the repo>` drives each episode's stored actions again on the CPU, refuses unless that replay gives
the run's own steps, success, blocked moves, distances and final pose (or when the proxy folder's commit or scene
is not the run's), and puts every position the robot passed in a band: A, floor the default cut keeps; B, C2 or C1,
added floor from denser to thinner, the bands of the render check. Read, per planning block, the success rate of
episodes wholly on default floor (`default_floor`) beside that of episodes with any position on added floor
(`added_floor`), and each episode's `default_free_step_frac` (its share of positions in A). The two rates describe
where episodes drove, not whether the added floor carried the plan: an episode that starts on added floor is on
added floor. On the original proxy (v3) the two rates cannot be compared at all. On seed 0 one episode of 20 starts
on default floor, and its goal lies 0.70 m from the nearest default floor, beyond the 0.5 m that success needs. 14 of
the 20 starts and 18 of the 20 goals lie in C2 or C1, so read the band shares as where the episodes were drawn, not
as the planner's choice (`docs/03` §4.8). A later proxy needs its own count. A block with no
completed episode reads `measurable: false` with null rates, never 0.0 (ADR-043). Then read `verified`. A run
that records `replay_inputs` (the executor's fps and tubelet and the proxy files' sha256) is replayed with them,
a proxy whose files differ or a `--tubelet` that differs is refused, and `verified` reads true for `timing` and
`proxy_content`. `jepa_plan_eval` writes that record, so the coming run has it; a run from before it, the stored
one included, reads `verified` false with `caveats`: the replay assumes fps 12 and tubelet 2, and the proxy is
matched by commit and scene only, so a different proxy output of the same commit is not caught. Read `run_status`
and `complete` first. The tool reads only a finished run: a folder whose rerun failed or is still running is
refused, and the run before it is under `_history/<n>` (`--run` may name that folder). A `partial` run reads
`complete` false and covers only the goals that ran. `verified.metrics_sha256` is true when the manifest's hash
of `metrics.json` matches; the stored run predates that hash and is tied by the scalars its manifest copied
(`metrics_scalars` true, with a caveat), which does not prove its per-goal records or its `config` are the same
run's. A status that contradicts `complete`, or a run manifest without a `config` object, is refused. If a rerun
was killed while it moved the record before it, the folder may hold no manifest and the record waits in
`_history/.incoming`; the next run into the folder makes it whole. It reads the run and
the proxy output and writes only the file named by `--out`, which may not lie in the run, proxy or any `_history`
folder (in any letter case, or through a link), nor be a folder, a symbolic link or another name of a file it
reads; it is a reading aid, not gate evidence (`docs/03` §4.8).

**Re-localisation on real photos.** 40 of the 71 held-out frames, each started from its COLMAP pose moved
0.10 to 0.25 m and 5 to 12° in the plane (median start offset 0.1917 m and 10.07°), with a fine pass at
0.1 m and 5°; `gain_offset` off; gsplat.

| arm | median (m / °) | worst (m / °) | within 0.1 m | within 5° | both |
|---|---|---|---|---|---|
| real photos | 0.2242 / 3.299 | 0.567 / 10.89 | 0.20 | 0.875 | 0.175 |
| control_rendered | 0.2316 / 3.246 | 0.588 / 7.10 | 0.225 | 0.85 | 0.225 |
| control_no_offset | 0.000 / 0.00 | 0.137 / 0.00 | 0.95 within one search step | | |

`S4.real_reloc_position` (≤ 0.1 m `[estimate]`) fails and `S4.real_reloc_rotation` (≤ 5° `[estimate]`)
passes; both are logged. The rendered control, which puts the splat's render at the reference in place of the photo,
misses the position limit by as much as the real photos, and the no-offset control holds. Reading, corrected on
2026-12-07 (ADR-041): because the search fails on its own render, the miss cannot be put on the photos alone. The
controls do not show that capture quality has no effect: the splat, the cameras and the proxy come from the same
capture, so the rendered control is not independent of it, and while the search fails on the control the test
cannot see a photo effect smaller than the search error. The search ended closer to the COLMAP pose than it started in 15 of
the 40 frames (37.5 %) on the real photos and in 13 (32.5 %) on the rendered control; the median distance
went from 0.1917 m at the start to 0.2242 m (real) and 0.2316 m (control) at the end (`arms.<arm>.per_frame`,
`start_position_m` and `position_m`, in the pulled `real-reloc.json`). Ruling of 2026-12-04: no re-run with `gain_offset`.

**Owner statements.** Nothing sensitive is in view: 2026-11-24 (first recording), 2026-12-01 (re-take)
and 2026-12-03 (the fourth recording, the capture of record; this is the statement that covers what was
uploaded). The third recording has no statement; neither it nor anything made from it was uploaded.

**Not measured here.** Pending: `M0.check_green` (no green CI run of a commit), `M1.ply_opens` (owner
attestation), `M1.resume_steps` and `M1.resume_psnr` (no resume run of this scene), `M3.silhouette_alignment`
(owner decision), `M3.throughput` (no throughput run). Exception: `M3.depth_alignment`, read from the
ADR-024 dense profile. Nine gates are not in scope (`M4.blocked_motion`, the three M5 refiner gates, the
four S3 edit gates and `S4.scale_error`, which is v1.1).

### Proposals for the guide

These are proposals for sections 1 to 3 (S4 §5). The guide is not changed here.

- Say plainly: never let a plain wall, a door or a cupboard front fill the frame. Step back, or turn so
  that furniture or a corner stays in view. The fourth loop, "facing outward along the walls", invites
  exactly this in a room with plain walls.
- Turn slowly at corners; turns are where the blur was.
- Make "HDR video off" a firm step, with where the switch is on the phone.
- Record one trial loop and run `capture-check` on it before recording the rest.
- Say that every clip of one capture must be held the same way round, in landscape.
