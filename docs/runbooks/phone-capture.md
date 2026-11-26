# Phone capture runbook

- **Status:** active
- **Last updated:** 2026-11-26
- **Related:** ../specs/S4-phone-capture.md (§5 guide, §6.1 scene file, §6.2 pre-flight, §6.3 lens); ADR-025; ADR-027 (memory/DECISIONS.md)

This is the guide for the person holding the phone (S4 §5, carried over unchanged), then the steps to
register the clip, check it and hand it over. It needs no code until "Check the clip". The owner
records the step-4 clip (ADR-027). The numbers are first proposals: no phone clip has been through
the pipeline yet.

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
  `b` are added later. That check is built in v1.1 and nothing reads the block yet, so for now keep the
  number in your notes next to the clip.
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
so frames from an earlier run never mix with the new ones.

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
| (none) | a configuration or source error: the scene's kind is not `video` or `photos`, the source names none or more than one of `capture`, `path` and `paths`, a registered capture cannot be resolved, a threshold key is unknown, or the clips of `paths` decode at different sizes ("the clips decode at different sizes (…); record every loop at one resolution and orientation"). A `path` that does not open is a format fail (exit 1) | 2 |

On a fail or warn, each check prints a sentence. What each means and what to do:

| Check | Sentence (as printed) | What to do |
|---|---|---|
| Format, fail | "`<file>` is an Insta360 .insv file; export it to a flat .mp4 first" | export a flat `.mp4` |
| Format, fail | "`<file>` does not open as a video; record a phone .mp4 or .mov clip" | copy the original file again, or re-record |
| Format, warn | "the clip is N s long, under 60 s; walk the place more slowly or cover more of it" | walk more slowly |
| Projection, fail | "equirectangular 360 footage is not supported" | use the phone's flat main lens (360 waits for S6) |
| Frame count, fail | "only N frames would be kept, under 80; record a longer, steadier clip" | record again, slower and steadier |
| Frame count, warn | "N frames would be kept, under 150; a longer or slower walk gives a better world" | optional: a slower walk |
| Sharpness, warn or fail | "N% of sampled frames are blurred (sharpness under 20); move more slowly, add light, hold the phone steady, and stay back from plain walls and doors" | warn above 20 %, fail above 40 % `[estimate]` |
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

Thresholds: format warn under 60 s; frame count warn under 150, fail under 80; sharpness warn over 20 %,
fail over 40 %; soft stretch warn over 2 s, no fail level; exposure warn over 20 %; overlap warn over a 25 % median shift, fail when over 10 % of pairs
do not link; parallax warn over 50 %, fail over 80 % `[estimate]`. For several clips the same limits apply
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
| Loops not closed | the room drifts; walls doubled |
| Little floor in view | tilted or wrongly sized world |
| Something moved mid-capture | ghosts in the splat |
| Ultra-wide or 360 lens | refused, or bent geometry |

## 9. Rehearsal findings

To be filled after the first rehearsal (S4 task 5).
