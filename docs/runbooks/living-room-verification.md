# World2 phone campaign and one-room field test design

- **Status** — The original f1214 comparison failed two binding checks. The r1218 and t1218 comparisons have separate evidence. The archived run stays in place.
- **Last updated** — 2026-12-29 (silhouette approval only), 2026-12-19, local date in Ho Chi Minh City. Run timestamps below use UTC.
- **Related** — [Research question](../07-spatial-intelligence-research.md), [reconstruction review](../06-reconstruction-review.md), [PRD §8](../05-prd.md#8-definition-of-done), [gates](../../configs/gates.yaml), [ADR-043, 048, 050 and 051](../../memory/DECISIONS.md).

World2 should turn images of one place into a persistent scene that can be viewed, edited, simulated
and used to predict what a robot can do. A useful test of that promise is whether moving an object
changes the answer to “Can this body get through?” A plausible rendering, a connected path, a successful
simulated drive and a measured passage in the room are four separate results.

**Guided planner on 18 December.** The [paired test and t1218 rerun](../results/living_room.t1218.md)
reached 20/20 on the original r1218 episodes and again on a fresh map.
[Check the routes](#check-route-guidance) before comparing results. Keep
the fresh C3 B comparison under `out/s4-turn-20261218`, with separate
evidence and no PLY attestation. All older reports stay in place. The new
PLY review remains pending. The shared silhouette was approved on 2026-12-29.

**Follow-up on 18 December.** The [full T4 rerun](../results/living_room.r1218.md)
completed 20/20 drives and reached 17 goals on C3 B (0.005, ADR-054 D2).
The [floor check](../results/living_room.floor.md) provides the two original
18/20 draws. Their replay now yields 20/20 distinct pairs on both grids.
The r1218 PLY review remains pending.

The [component comparison](../results/living_room.localization.md) replayed the
three missed goals and checked real-photo localization on private T4. Both
logged limits passed on the original 40 and the remaining 31 views. Follow
the [reproduction steps](#diagnose-navigation-and-check-real-photos) below
to check these results separately from the full run.

**Follow-up on 17 December.** The [restart and box checks](../results/living_room.repair.md)
cleared the two limits in separate workspaces through proxy. The new T4 reconstruction had
zero PSNR gap and a fitted and exported median IoU of 0.53420. It has its own PLY, object IDs
and navigation grid. This closed campaign retains every original result and receipt.

**Decision on 15 December.** Keep C3 B for the simulated comparison. The planner reached **14 of
20 goals**, all on floor the standard cut excludes. The isolated workload produced 64,000 frames in
**1.623 allocated GPU-hours**. Restart quality and mask agreement missed their limits. The campaign
demonstrates a complete run on unchanged product code. It leaves v1.0 open.

Use the [aggregate measurements](../results/living_room.campaign.json) and [verdict](#10-acceptance-and-next-decisions)
alongside the [original run](../results/living_room.md). The [one-room study](#5-stage-2-started-in-one-room)
has candidate corridors where the variants predict different answers. Independent measurements
are still needed to decide which predictions hold in the room. The owner confirmed there is no
separate survey yet. The first room remains simulation-only. For future field work, use the
[separate object 20 sheet](#which-edit-can-be-identified-in-the-room) first.

### Check the goal panel on a new proxy

The original campaign below used 50 attempts per request. The living room now
enables `jepa_plan_eval.fill_missing_goals` (ADR-058). Set `PROXY` to the completed
proxy directory containing the manifest, scene program and aligned splat.

```bash
uv run python -m experiments.goal_sampling --proxy "$PROXY" --default-cut --out out/goal-audit.json
```

Use `--legacy` to reproduce the [original floor audit](../results/living_room.floor.md).
For each cut, `pairs.feasible` counts all eligible ordered pairs. The probabilities,
`requests` and `draws` describe the original draw. In the scene-enabled run,
`goal_sampling` records the initial skips, repeated pairs and filled slots, indexed
from zero. The audit checks each retained pair and yaw, the new paths and the number
of distinct pairs. The 0.1 control can have free cells yet no reachable pair 1–3 m
apart. Keep it separate from C3 B (0.005, ADR-054 D2).

Once the four drives for each request are available, use the exact proxy and
planning metrics together. For r1218, run from the repository root.

```bash
R=out/s4-full-20261218
uv run python -m experiments.goal_sampling \
  --proxy "$R/remote/build/artifacts/proxy/living_room" --default-cut \
  --plan-metrics "$R/remote/learn/artifacts/jepa_plan_eval/living_room/metrics.json" \
  --out "$R/panel-recheck.json"
```

This checks the proxy hashes in `replay_inputs`, the sampling record, every
count and each goal index, `start_full`, `goal_full` and `yaw0_full` against the
draw. The scene's `verified_drives` must show 20 for each of the four arms.
The 0.1 control stays separate. The output omits coordinates and drive scores.
Distinct ordered pairs can share a destination. Require 20 completed drives
to judge the headline (ADR-043). Score all completed drives, including those
on added floor and those from the filled slots.

### Check route guidance

The living room enables `jepa_plan_eval.route_guidance` (ADR-060). To isolate
its effect, use the r1218 checkpoint, predictor, proxy and original episodes.
The private comparison job checks the digests and original episode inputs
before changing this one setting. For a fresh campaign, use that campaign's
own proxy, checkpoint and seeded panel. Its goal numbers have local meaning.

Run from the repository root after downloading the verified private outputs.
The first command checks the paired trial against a new unguided control
using the same predictor mode. Omit `--control` to compare the guided
result with the archived run. The second command checks all four arms
on the fresh reconstruction.

```bash
R=out/s4-full-20261218
T=out/s4-turn-20261218
uv run python -m experiments.route_guidance \
  --run "$R/remote/learn/artifacts/jepa_plan_eval/living_room" \
  --proxy "$R/remote/build/artifacts/proxy/living_room" \
  --trial "$T/jobs/matched/output/guide.json" \
  --control "$T/jobs/baseline/output/control.json" --out "$T/matched-recheck.json"
uv run python -m experiments.route_guidance \
  --run "$T/remote/learn/artifacts/jepa_plan_eval/living_room" \
  --proxy "$T/remote/build/artifacts/proxy/living_room" --out "$T/route-recheck.json"
```

The check verifies proxy hashes, draw, drive timing and recorded outcomes.
It replays the commands at frame rate and checks each one against the guide.
An interrupted track cannot be certified this way. Inspect its blocked frames
and keep its outcome in the total. Count decisions from the action trace.
The loop can record one extra terminal check without issuing a command.

Compare `reached` with `direct_reached`, the result of always selecting the
direct turn or advance. This control uses command history. The
separate `astar_reached` count uses the executed baseline with true pose
feedback. `non_reference` counts winning first commands that differed from
the direct option. The saved trace contains only winners, so replay can
check the bounds on `decisions_with_choices` but cannot reconstruct all the
other candidates the model saw. When no step was blocked, closed-loop
blocked-head AUROC is undefined. Verify its null and listed path in the
report separately from held-out AUROC.

For a finish close to the strict radius, retain the full-precision distance
and count every frame in each command. For a separate arithmetic check on
an unblocked drive, initialize from the recorded start and yaw, then use
70 decimal digits and an unwrapped heading. Repeat each normalized command
`(v, w)` twice. Each frame advances by `v × (4/5) / 12` metres at the
midpoint heading and rotates by `w × (9/5) / 12` radians. Compare the minimum
distance over the frames with the saved value. A separate segment check
intersects each pair of consecutive positions with the closed squares of
the occupied grid, including corners. Check the executor grid first.
Report contact with the additional 10 cm scoring band separately. Neither
check adds commands to the recorded outcome.

### Check predictor mode on a repeat

Keep two questions separate. Replaying a saved command sequence checks
the executor and the reported result. Running the network again tests
whether it selects that sequence. Record the predictor hash, mode on
entry to planning, attention implementation, first blocked-motion
probability and first command. Compare the complete actions for each
goal before attributing a change to the route guide.

For a repeat of t1218, mount the same private build, naming and learning
outputs. Keep the checkpoint, model cache, scene settings and seeded
episodes fixed. Use an empty output workspace. Run `jepa_plan_eval`,
`reloc_real` and `eval` in that order. Verify the four inferences start
in evaluation mode (ADR-062). The report must reference the repeated
planning and photo results and the original six upstream stages. Check
the separate output against the same proxy with the second command above,
substituting `$T/jobs/fixed/output` for `$T/remote/learn`. Use a separate
evidence map for the three changed sources. No PLY attestation carries over.

### Diagnose navigation and check real photos

Run these checks on the r1218 outputs. The first command reads the original
planning run with its own coverage, timing, proxy and full-precision starts.
It verifies all four arms and compares the saved A* drive with two isolated
changes. One doubles the frame budget. The other turns in place until the
heading error falls to 15° and retains the original budget. These tests
leave the planner scores unchanged.

```bash
R=out/s4-full-20261218
L=out/reloc-20261218
uv run python -m experiments.goal_diagnosis \
  --run "$R/remote/learn/artifacts/jepa_plan_eval/living_room" \
  --proxy "$R/remote/build/artifacts/proxy/living_room" --out "$L/navigation.json"
```

To check both T4 navigation trials, pull the two private job outputs to
the paths below. The jobs used the original encoder, predictor, action
budget and all six routes disconnected by the extra clearance. Each job
ran its own control. The clearance trial removed only the extra 10 cm.
The waypoint trial kept that margin and called `nearer_visible` from
[`goal_diagnosis.py`](../../experiments/goal_diagnosis.py) for intermediate
targets. Both jobs left the original execution grid in place.

```bash
uv run python -m experiments.goal_diagnosis \
  --run "$R/remote/learn/artifacts/jepa_plan_eval/living_room" \
  --proxy "$R/remote/build/artifacts/proxy/living_room" \
  --clearance "$L/jobs/routes/output/routes.json" \
  --visibility "$L/jobs/visible/output/visible.json" --out "$L/trials.json"
```

The verifier checks the selected routes, starts, headings and retraced
motion. In each trial, `matching_actions` counts the initial actions
identical to the archived run for the control or to the fresh control for
the changed arm. `first_change` counts actions before the first replacement
waypoint. If actions diverged earlier, report that difference.

For the original r1218 depth comparison, use the ADR-059 version 1 snapshot.
For a private T4 rerun, mount the **same** prepared capture, recon and
aligned proxy for both stages. Check the source and input hashes first.
Use two empty workspaces. The second command excludes the same 40 indices
used in the first. Preserve both records and their checkpoints separately.
Run these commands inside the prepared private workspace.

```bash
python -m world2.kaggle.stage --stage reloc_real --scene living_room \
  --workspace /kaggle/working/paired -o renderer=gsplat
python -m world2.kaggle.stage --stage reloc_real --scene living_room \
  --workspace /kaggle/working/heldout -o renderer=gsplat -o exclude_evenly_spaced=40
```

Keep the stage records private. After pulling the verified JSON files, run
the comparison locally. The first 40 cameras and images must match the
original fingerprints exactly. The other 31 views must exhaust the remaining
validation indices. The script verifies the starts for each arm and rejects
repeated image content, partial results and inconsistent records.

```bash
P="$L/jobs/photos/output"
RR=artifacts/reloc_real/living_room/real-reloc.json
uv run python -m experiments.reloc_comparison \
  --grid "$R/remote/learn/$RR" --paired "$P/paired/$RR" \
  --heldout "$P/heldout/$RR" --out "$L/comparison.json"
```

Judge the 31 views separately with the two logged S4 localization gates.
For each panel, point `sources.real_reloc` at that panel alone in a separate
evidence map. Use `world2 acceptance --no-docs` with a separate output
directory and verify the result with `--verify`. Preserve the campaign
evidence map and PLY review status.

### Check the photo retries

For t1218 use the full run's depth version 1 result as the paired baseline.
Run the same two localization commands above with version 2 on that
reconstruction in new workspaces. The second panel comprises 29 views.
Check the downloaded records from the repository root.

```bash
T=out/s4-turn-20261218
RR=artifacts/reloc_real/living_room/real-reloc.json
P="$T/jobs/confirm/output"
uv run python -m experiments.reloc_comparison \
  --depth-v1 "$T/remote/learn/$RR" --paired "$P/paired/$RR" \
  --heldout "$P/heldout/$RR" --out "$T/retry-comparison.json"
```

The verifier requires identical fingerprints and seeded offsets on the
paired views. It checks that only the retry settings changed, verifies
the disjoint panel and counts gains and losses separately. To check
r1218, use `out/reloc-20261218/jobs/photos/output/paired` as the baseline
root and `$T/jobs/previous/output` for the two new panels. That split
has 40 and 31 views. Do not pool the two reconstructions or substitute
these results for the full run in its evidence map.

## 1. What changed in the audit

The benchmark reports now use a clean commit with matching local and CI checks.
See [benchmark verification](../results/README.md). Keep the historical scores below
tied to their original evidence. No phone run or PLY review was repeated here.

| Item | Evidence | Decision |
|---|---|---|
| Three recon v1 PLY files | Codex opened each in local SuperSplat 3.10.2. The editor displayed 600,000 Gaussians in room, 800,000 in garden and 600,000 in living_room. | The World2 owner approved those exact files. The [attestations](../../configs/attestations.yaml) bind the operator, owner and file hashes. The new phone file stays pending at the owner's request. |
| M3 silhouettes | [19 December direct comparison](../results/simroom.silhouette-surfaces.json) of saved labels and a proxy ID pass. | Binding. The World2 owner approved this exact file on 2026-12-29. No numerical cutoff or exception was added. |
| S5-A10 | [Headed Google Chrome 158](../results/viewer.md), M1 Pro MacBookPro18,3, local 600k room bundle, 1280 × 720, 10 s. | The Q8 reference achieved 59.88 fps median, 29.94 fps at the first percentile, 2.852 s to first frame and 47,085,019 bytes. The three S5-A10 targets are met. Overall S5 sign-off is separate. |
| M5.lpips | [Room refiner record](../results/mipnerf360_room.json) and [source map](../../configs/evidence/mipnerf360_room.yaml). | Labelled `rollout`. LPIPS stayed 0.3644 versus 0.7918 for the proxy. The checkpoint was partial at step 2,781. |

The room refiner trained on 270 of 300 rollouts and held out every tenth, `r00009` through `r00299`.
Both `-v2` kernels were version 1. Training at `2fc1a502` and evaluation at `fd19f287` used the same
split implementation and the same `-v6` v2 rollout source at `4fb12bb`. The evaluation used 30 clips
from that held-out set and the recorded checkpoint. This evidence supports the label on this run.
Recheck the split on a replacement run.

**Direct silhouette check.** The segmentation records ownership of reconstructed splats. The proxy
render draws the scene program's boxes. Project those boxes through the same saved camera and object
and robot poses using one-hot IDs. Check the proxy colour pass against decoded `proxy.mp4` and compare
each visible object's ID mask with `seg.npz`. Exclude robot and background as targets. Include every
nonempty union, even when one mask is empty. The earlier 20-view analytic comparison (median IoU 0.934,
worst 0.485) and the depth exception cannot settle this question.

The original four CPU SimRoom rollouts gave 64 frames at 64 × 48 and 223 unions. Median IoU was 0.671,
pooled IoU 0.766, minimum 0. There were 13 missing masks, one extra mask and four exact matches.
Among 105 unions of at least 200 pixels, minimum IoU was still 0.072. The largest frame mean absolute
difference from the saved proxy video was 0.0121 on a 0–1 scale. These are CPU test-scene results.
The [replay controls](../results/simroom.silhouette-controls.json) reproduced every saved label across
64 frames. Separate CPU end-to-end runs with Python 3.11.14 and 3.13.7 reproduced all 223 object-frame
counts exactly. When both passes used the same boxes, all 222 nonempty masks matched. Drawing the original
splats and boxes at 256 × 192 on the same poses and 0.20 m sampling gave median IoU 0.650, pooled
0.761, 13 misses and one extra. The gap persisted at the usual image size, motivating the
[box and ownership repair](#simroom-surface-fit-and-ownership). Changing `seg.npz` to use boxes would
make the comparison circular and would change the meaning of the saved labels.

![Four SimRoom examples comparing the saved and proxy masks](../results/simroom.silhouette.svg)

**Where the silhouettes diverge.** A [SimRoom control](../results/simroom.silhouette-ownership.json)
changed one input at a time using information available only in the synthetic scene. All 6,022 centres
were in the same order and frame. The synthetic reconstruction has 1,000 object Gaussians. The proxy
assigned 583 correctly. The wall, floor and ceiling filter excluded 379 of the 1,000 from assignment.
The controls restore their original ownership after matching the eight synthetic IDs to the recovered
IDs. A second control substitutes known poses and dimensions for the seven boxes considered fixed by
the recovered program. It keeps the room and the moving bin as recovered.

| Comparison on the same 64 frames | Nonempty unions | Median IoU | Mask errors | Misses |
|---|---:|---:|---:|---:|
| Saved labels and fitted boxes | 223 | 0.671 | 18,176 | 13 |
| Restore the 367 excluded points of fixed objects | 223 | 0.710 | 15,240 | 12 |
| Restore all 379 excluded object points | 223 | 0.711 | 15,217 | 10 |
| Restore all original labels | 223 | 0.738 | 14,642 | 10 |
| Keep saved labels and substitute known fixed boxes | 214 | 0.919 | 5,180 | 4 |
| Substitute known fixed boxes and original labels | 215 | 0.992 | 1,240 | 2 |

Visibility changes with geometry. For a fixed denominator, count the symmetric difference of each
of the eight binary masks on every pixel in every frame, including empty masks. Of 1,572,864 mask
pixels, switching object ID counts as two errors. The fixed-box control reduced errors by 71.5%.
Restoring all labels reduced them by 19.4%. The effects overlap. Matching known labels can move
newly assigned points with the bin. The two remaining misses in the combined control are both the bin.

The table above explains the 14 December failure. The substitutions use privileged labels and
geometry. Use the first row to reproduce the old comparison.

### SimRoom surface fit and ownership

On 19 December, the [new direct check](../results/simroom.silhouette-surfaces.json) counted
209 nonempty unions and no misses or extras. Review the [three direct examples](../results/simroom.direct.svg)
at the saved poses. For a spatial check, take the symmetric difference separately for each
object. At each differing pixel check whether the other mask includes the same ID in one of the
four neighbouring cells that share an edge. Stay inside the image. Count a change from one
furniture ID to another twice across masks and once across image locations. The [comparison](../results/simroom.md) also
holds the original poses fixed, measures the desk and cabinet separately and checks 24 new
views. The 64 original poses still show one extra corner pixel. The direct check remains
pending owner review under ADR-051. The PLY is a separate pending review.

Use two fresh output directories. The `controls` command creates its own output directory.
The full CPU command also runs the edit. Check the saved segmentation against independently
projected proxy IDs before running any diagnostic substitutions.

```sh
old=out/sim-original
new=out/sim-surfaces
uv run world2 e2e-cpu --out "$new"
uv run world2 acceptance --scene simroom --evidence-map configs/evidence/simroom.e2e.yaml \
  --evidence-root "$new" --out "$new/acceptance" --no-docs
uv run python -m world2.eval.silhouette_alignment --artifacts "$new/artifacts" --out "$new/review.json"
uv run python -m experiments.simroom_controls --artifacts "$new/artifacts" \
  --review "$new/review.json" --out "$new/controls"

uv run world2 e2e-cpu --out "$old" --stop-after recon
uv run world2 stage proxy -s simroom -w "$old" -o fit_surface_boxes=false
uv run world2 stage rollouts -s simroom -w "$old"
uv run python -m world2.eval.silhouette_alignment --artifacts "$old/artifacts" --out "$old/review.json"
uv run python -m experiments.simroom_ownership --artifacts "$old/artifacts" \
  --review "$old/review.json" --out "$old/ownership.json"
uv run python -m experiments.simroom_surfaces --before "$old" --after "$new" \
  --out "$new/comparison.json" --samples "$new/examples.npz"
uv run python -m experiments.simroom_diagnosis --before "$old" --after "$new" \
  --out "$new/diagnosis.json"
```

The old ownership control requires an unassigned architecture band. Run it only on the
old profile. The paired script verifies both direct reviews, replays every saved segmentation,
checks stable IDs and requires all non-label tensors to match. It reads the synthetic
reference only for scoring. For each object in the figure, `examples.npz` contains the original
saved mask, original proxy mask, fitted proxy mask and replay with corrected ownership, in
that order. Each row in the figure uses the frame with the largest original error.

The [capture and corner diagnosis](../results/simroom.diagnosis.md) requires the original
capture, reconstruction and proxy artifacts in those workspaces. It checks the 74 scored
projections and replays 120 CPU updates with temporary checkpoints. Its precision and
background controls use the original 64 poses. Keep this output separate from the direct review.

Compare the original run records and scene-program hash with the archive. Tensor archive
filenames can change the hash of a rewritten `.pt`. Owner review always refers to the actual
direct file and its hash. The versioned [new controls](../results/simroom.surfaces-controls.json)
and [paired results](../results/simroom.surfaces-comparison.json) are supporting measurements.

## 2. How to read completion

A local re-score at `1f834eb` with working-tree changes applies today's gates to the previous evidence.
Count each binding ID once, requiring every applicable scope to pass or have an accepted exception.
**20 of 27 pass outright (74.1%). One more has an approved exception (77.8% including exceptions).**
Counting by distinct applicable scene or shared check instead gives 48 passes and two exceptions out
of 59 (84.7% including exceptions). These diagnostic fractions do not weight difficulty or approve a release.

| Previous inputs re-scored | Pass | Exception | Pending | Fail |
|---|---:|---:|---:|---:|
| Room | 23 | 2 | 2 | 0 |
| Garden | 18 | 1 | 5 | 0 |
| SimRoom | 3 | 1 | 1 | 0 |
| Living room | 17 | 1 | 6 | 0 |

Rows share synthetic and repository checks. Adding the rows would double-count them. The old
[phone report](../results/living_room.md) retains its recorded failure. Today ADR-043 treats zero
completed goals out of 20 as unmeasurable. The stored check record belongs to `f977b87`.
[CI run 48961624774](https://github.com/shengvic/world2/actions/runs/48961624774) passed Python 3.11,
3.13 and the viewer on the base commit `1f834eb`. The working tree includes subsequent changes.
Local checks passed 1,582 tests on each Python version. They cannot supply the missing CI record for
`M0.check_green`. No phone result can close the garden's resume and throughput obligations.

## 3. Directional colour before learning

ADR-050 changes coordinates once when the proxy is built. For `x′ = s R x + t`, the new colour at
direction `d′` must equal the original colour at `Rᵀ d′`. Rotate each nonconstant spherical harmonic
band. Keep the constant term, opacity and the existing world-fixed lighting rule for moving objects.
The PT marker `world2.world-sh/1` guards against a second bake. Rebuild from the recon output whenever
the frame of an older proxy is unknown.

An independent Cartesian-basis replay of the original recon v1 and proxy v3 gave mean PSNR
**23.1833 → 26.2523 dB** on 71 held-out phone views, with 68 improvements. The largest difference
from rotating the view directions back instead was 0.0000038 dB. Positions, rotations, scales, opacity
and the constant colour were unchanged between controls. This isolates the frame error. It says
nothing about the planner. Run a full-SH CUDA test and the held-out render check on the actual
rebuilt proxy before making any learning rollouts.

## 4. One CPU sweep on the original phone proxy

The [aggregate evidence](../results/living_room.cpu-comparison.json) includes the input hashes, all 22
settings, the sampled counts over seeds 0–99, and both route controls. Vary 11 coverage cuts with
and without a height filter for static obstacles. Keep all ten moving objects. Apply the coverage mask
before inflation. The robot is 0.40 m high with radius 0.30 m and margin 0.05 m. At 0.10 m cells,
inflation rounds to four cells along an axis. “Weak” is free floor excluded by the usual 0.1 density cut.

| Cut | Height filter | Free m² | Weak m² | Goals sampled, seed 0 | Seeds filling 20 / 100 | A* drives reaching target, seed 0 |
|---:|---|---:|---:|---:|---:|---:|
| 0.1 | off | 0.72 | 0 | 0 | 0 | unavailable |
| 0.1 | on | 1.89 | 0 | 16 | 2 | 14/16 |
| 0.025 | off | 4.86 | 2.07 | 15 | 0 | 14/15 |
| 0.025 | on | 8.81 | 2.58 | 20 | 80 | 16/20 |
| 0.005 (C3 B) | off | 20.52 | 15.81 | 20 | 59 | 20/20 |
| 0.005 | on | 29.33 | 19.62 | 20 | 80 | 14/20 |

Each row samples on its own grid. These true-pose A* results measure what can be executed on the
chosen goals. They are unsuitable for ranking methods on common tasks. On the fixed 20 C3 B goals,
both 0.005 settings succeeded on all 20 and both 0.025 settings routed none. That panel favours
its own sampler. The independent choice of common endpoints in §5 addresses this dependence.

Keep `coverage_min_frac: 0.005` in both `rollouts` and `jepa_plan_eval` for this campaign. The 0.1
height-only alternative underfills the workload. Height plus 0.025 needs less weak floor (29% versus
77%) but changes both the obstacle set and the sampled tasks. Report performance separately by
observation strength. A low-density area is uncertain even if the program allows a drive through it.

## 5. Stage 2 started in one room

Keep the original proxy v3 and its IDs fixed. Move dynamic object 64 by −2 m along world X with the
edit API. The placement check passes. A two-second MuJoCo settle moves the target about 0.013 mm.
Object 51 moves 1.489 m. The room still has a support problem. Object IDs are local to this program.
A physical object must be matched independently before replaying the edit in the room.

**First panel.** Select 24 pairs from continuous geometry before constructing the candidate grids,
four each for clear, blocked, opening, closing, marginal and weakly observed corridors. Test before
and after without snapping. None of the four grids routed any of the 48 cases. C3 B accepted both
endpoints on two, height at 0.005 on four and the stricter grids on zero. Keep this result. It reveals
that endpoint validity masks any route comparison. The program's boxes supplied strata, never labels.

**Common-endpoint control.** Intersect endpoint validity across both states and all four grids.
The 486 common cells yield 17,519 unordered pairs at 1–3 m. Four-connected components determine path
existence under the no-corner-cut rule. Across 35,038 pair-states, C3 B and height plus 0.025 differed
on 4,338 (12.4%). Of those, 4,332 connected only under C3 B and six only under the combined setting.
The edit opened 38 pairs under C3 B and zero under the combined setting. Pairs share cells, so this
census does not contain 35,038 independent physical observations.

A second panel samples 24 of those pairs once (seed 1214). All endpoints are valid in all 48
pair-states. A direct corridor, any routed path and reaching the goal under true-pose A* are different
outcomes. The common-endpoint control intentionally excludes cases of endpoint disagreement.

| Variant | Direct | Routed | Reached |
|---|---:|---:|---:|
| C3 B | 4 | 28 | 24 |
| Height only at 0.005 | 4 | 32 | 26 |
| Coverage only at 0.025 | 2 | 6 | 6 |
| Height and 0.025 | 2 | 26 | 26 |

### Which measurements can separate the variants?

The first two panels had **zero** straight-passage disagreements between C3 B and height alone.
Only two of their 96 pair-states separated C3 B and the combined setting. The 4,338 connectivity
differences include detours. Measuring straight clearance on those routes could answer the wrong
question.

On the same 17,519 shared pairs the planner's straight-segment check found five patterns.
The before and after answers were identical across this domain. The shared-endpoint requirement
excludes many places affected by the edit.

| Predict straight passage | Pairs |
|---|---:|
| All four variants | 1,105 |
| C3 B and height at 0.005 only | 268 |
| Both height-filtered variants only | 241 |
| Height at 0.005 only | 304 |
| None | 15,601 |

On the wider set where C3 B accepts both endpoints before **and** after the edit, 286 of 260,261
pairs open and 35 close under C3 B. Other variants can reject an endpoint there. Keep those
rejections visible. These are model predictions in a single reconstruction.

**Targeted simulation test.** The 28-pair sheet for the same object 64 edit includes
four pairs from each pattern, four openings and four closings. It excludes all 48 earlier pairs.
The draw uses seed 1215, after inspecting patterns and before collecting labels. All 224 straight
answers replayed identically in the reverse direction. Of the 56 pair-states, C3 B differs from
height alone on 16 and from the combined setting on 24. Only 40 have valid endpoints at 0.025.
The [aggregate file](../results/living_room.cpu-comparison.json) records the denominators and hashes.

This deliberately enriched sample can expose errors and check a predicted change. It cannot estimate
how often errors occur in the room. Analyse the three panels separately. Pairs with readings on only one
side of the edit cannot establish a correct transition. For fully measured pairs report the counts
correct in both states, split into openings, closings and unchanged. Count each predicted passage
through a measured obstruction even if the other state was correct.

### Which edit can be identified in the room?

**Retain the object 64 edit as a simulation test.** Its visible masks include large patches of
floor in the original frames. The replay could not establish a distinct movable item. A stable box
and an admissible placement do not establish that the object exists. Keep the original 76 pairs,
predictions and keys. Do not ask a surveyor to move an unidentified object.

A [second check in the same room](../results/living_room.observed-edit.json) matched the exact
Gaussian membership of two objects to the original masks. Here the IoU averages **all** associated
views of the exported box. A mask near the edge has a pixel in the outer 1% of the image.

| Original v3 ID | Assigned points | Mask views | Near image edge | Mean IoU | Views ≥ 0.50 |
|---|---:|---:|---:|---:|---:|
| 64 | 153 | 15 | 15 | 0.181 | 0 |
| 20 | 4,599 | 25 | 6 | 0.655 | 24 |

The second item is visible from several directions. Its automatic name is unreliable. The observer
can check its identity in the original photos. The alternative edit translates this object by 1 m
along world X. It starts from the same unedited v3 scene. The target moved 0.013 mm in the two-second
settle, while object 51 still fell 1.489 m. Do not transfer this edit to the fresh reconstruction.

### Why the edit can disappear from the planner

The [local comparison](../../experiments/observed_edit.py) formed 77,252 unordered segments
1–3 m long around that move. Endpoints were observed at the 0.005 raw cut, within 2.25 m of the
middle of the move, projected inside a reference image with a 3% border, and more than 0.40 m from
the relevant boxes in both states. This image check locates the area. It cannot test occlusion.
Use the continuous minimum distance to the reconstructed boxes as a geometric control. The grid
inflates the occupied cells by four cells at 0.1 m resolution. The planner then samples along the
centreline and half a cell either side. These tests can give different answers near edges.

Of those pairs, 5,848 kept valid endpoints both before and after the edit in C3 B and
height-filtered 0.005. **No pair** kept valid endpoints in all four variants. The two 0.025
variants must be reported separately as declining coverage on the chosen sheet.

| On the 5,848 common pairs | Observation | Implication |
|---|---|---|
| 693 geometric closures | Continuous distance goes from above 0.40 m to below 0.30 m. Both 0.005 grids already block all 693 before the edit. | The coverage mask blocks all 693. On 372 it acts alone. On 321 the geometry layer also blocks the segment. Removing high boxes cannot fix this set. |
| 16 C3 B closures | After the edit the geometry layer alone blocks these. The continuous box distances are 0.432–0.463 m. | Compare the inflated footprint with measured clearance. |
| 12 differences between variants | Height filtering admits straight passage before and after. C3 B blocks passage both times. | Separate the height question from sensitivity to the edit. |

The layer check independently inflated each cause and reconstructed the original grid by taking
their union. Across the entire local domain, 22 C3 B passages close. Six lose an endpoint. Only
the 16 above preserve both endpoints. All 22 still exceed 0.40 m in the continuous control.
These are discrepancies between two models of the same room. Their count cannot establish which
one matches the physical floor.

**Field priority.** The new R sheet selects four distinct pairs from each of six groups, including
disagreements, changes predicted by only one kind of test and unchanged controls. The choice followed
inspection of model outputs and preceded any readings. The 24 pairs have 38 distinct endpoints.
All 192 straight-passage checks agreed in both directions. C3 B and the height variant differ in
8 of 48 states. Neither 0.025 variant admits the endpoints of any selected state. A separate replay
reproduced the panel, predictions and summary byte for byte. No physical label has been entered.
The comparison can reveal a counterexample. It cannot estimate performance on a random room.

First verify the target, the floor frame and the survey uncertainty. Approximate back-projections
of four manually located floor landmarks from two photos differed by 6–10 cm between views.
That check includes click error and the estimated floor plane. It provides no independent scale or
measurement tolerance. A 5 cm grouping margin in the calculation cannot resolve that uncertainty.
For a follow-up capture, give the ambiguous floor additional views and retain independent distances.
Keep the original coverage map fixed when evaluating the existing predictions.

**Expansion rule.** The grids differ internally. To decide which predicts passage better, preserve
the panels and prediction hashes, then collect independent measurements for the same corridors and
edit. Keep the second room and viewer switch on hold. A measured obstruction classified as free
requires investigation before widening free space. Record uncertainty and disagreements, including
cases where neither method is correct. A connected detour needs separate route observations.

### Reproduction and measurement protocol

Run on the original downloaded v3 proxy. Use a new private output directory. The sweep command below
describes reproduction of the single sweep, never an extra run on the candidate proxy.

```sh
P=out/kaggle/living_room/proxy-v3-full/artifacts/proxy/living_room
R=out/verify-living-room
mkdir -p "$R"
uv run python experiments/height_sweep.py --proxy "$P" --out "$R/sweep.json"
uv run python experiments/single_room.py --proxy "$P" --out "$R/pilot"
uv run python experiments/single_room.py --proxy "$P" --out "$R/common" --common
uv run python experiments/room_survey.py "$R"
uv run python experiments/single_room.py --proxy "$P" --out "$R/challenge" --challenge
uv run python experiments/room_survey.py "$R" --challenge
C=out/worktree-archive/2026-12-10/s4-phone-capture/artifacts/capture/living_room
uv run python -m experiments.observed_edit --proxy "$P" --capture "$C" --root "$R"
uv run python experiments/room_survey.py "$R" --reference
```

Keep all coordinates and records under `out/`. The original templates include the names of the candidate
groups. To keep the observer blind, use the two local CSVs under `survey/field/`. They mix both panels
in random order. The targeted sample has a separate pair of CSVs under `challenge/survey/field/`.
Its markers start with C. The other two panels use L. The separate object 20 sheet uses R under
`reference/survey/field/`. The observer needs the locations, a verified
reference frame, the edit and the blank form. Only the analyst uses the private lookup keys, panels,
predictions and summaries. Never regenerate the keys after giving out the forms.
The code checks their hashes when importing measurements. A changed mapping invalidates the import.

Register the room to independently measured anchors. Confirm object identity, both placements, body
height, floor support and the two endpoints. Record two independent minimum centreline-to-obstacle
distances in metres across the entire segment for each state, including obstructions within the body
height. Leave unverified or inaccessible cases blank. Fill a copy of `readings.csv`. Only use physical
measurements. Document the survey source and uncertainty, including marker registration error. Require
both readings minus uncertainty to exceed 0.35 m for clear, or both plus uncertainty to fall below
0.35 m for blocked. Borderline cases stay unknown. This labels straight passage only. Set `SOURCE` and
`ERROR_M` from the survey record.

For the reference edit use only its own markers and a copy of its blank form.

```sh
uv run python experiments/room_survey.py "$R" --reference --sheet "$R/reference/filled.csv" \
  --source "$SOURCE" --uncertainty-m "$ERROR_M"
uv run python experiments/single_room.py --out "$R/reference" --measurements "$R/reference/measurements.json"
```

The following imports apply only if an observer can establish the original object 64 edit separately.

```sh
uv run python experiments/room_survey.py "$R" --sheet "$R/filled.csv" --source "$SOURCE" --uncertainty-m "$ERROR_M"
for PANEL in pilot common
do
  uv run python experiments/single_room.py --out "$R/$PANEL" --measurements "$R/$PANEL/measurements.json"
done
uv run python experiments/room_survey.py "$R" --challenge --sheet "$R/challenge/filled.csv" \
  --source "$SOURCE" --uncertainty-m "$ERROR_M"
uv run python experiments/single_room.py --out "$R/challenge" --measurements "$R/challenge/measurements.json"
```

## 6. Single private campaign

The owner authorised one free-T4 campaign and specifically accepted the sole `soft_run` warning
if registration and all remaining checks passed. Capture from the two original phone clips used
`preflight: enforce`. Ten checks passed. The longest soft stretch lasted 5.7 s. COLMAP registered
552/610 in its main model (90.49%, required 549). No frames from the secondary model were added.
The mean reprojection error was 0.635 px. Automatic lens correction handled the 9.92 px maximum
distortion with 97.38% valid area and no unsuitable crop flag.

The fixed World2 source is `1f834ebd1d37f63392e15622f5d79a3046b0c1b2+worktree.93f1401b4a3e9fb5`.
The suffix identifies the content manifest of the working tree. The source archive SHA-256 is
`bcdcf09c905298fad6d008c9201e944fffc20041c860499c5a3f5d555e9dd49e`. Local capture and remote
stages use that same snapshot. The private data payload contains processed images, cameras, points
and stage metadata. Raw phone clips stay local. A local extraction checked the input hashes before
submission. The private dataset was downloaded again. All 189 source files and 616 capture files
matched the local originals byte for byte. Documentation, evidence maps, offline checks and research
scripts can change outside that snapshot. They do not patch the code used in the campaign.

The dataset and all five jobs stayed private. An initial description copied a licence from the
project metadata. Codex removed that text under ADR-026 and specified that the private evaluation
grants no public licence. The dataset licence field remained `other`. A second download confirmed
that all five files, including the input archives and diagnostics, were byte-identical.

| Job | Inputs and checks |
|---|---|
| Build | Fresh reconstruction and proxy. Compare an independent process interrupted at step 2,000 with the uninterrupted 7,000-step run and a no-op restart. Separately compare two restores of the exact primary prefix, with state equality and pairwise PSNR recorded. Run both colour controls. |
| Learn | Use only the fresh proxy. Generate 300 × 60 frames for learning, extract V-JEPA 2 features, train for 16,000 steps with a rollout split, run planning, replay the drives and check re-localisation. |
| Throughput | Use the same proxy in isolation. Start from zero rollouts, measure 1,000 × 64 frames including startup, and inspect every depth and segmentation array and both video containers. Report wall time and allocated GPU-hours. |
| Object names and report | CPU only. Identify objects, join the declared stages and check the private report against the downloaded sources. |

The timed workload and the resume controls are separate diagnostic work. Do not treat either as
training data or add it to the product chain's default stage sum. Account for the total campaign
separately. A completed upload or a successfully terminated kernel alone cannot satisfy PRD §8.

### Interpreting the restart experiment

The independent kill and resume tests whether training can recover from a process exit. ADR-023
judges quality on three runs sharing the step-2,000 checkpoint. It requires **every** pair to stay
within 0.1 dB, together with the prefix, state, step-count, evaluation and configuration checks.
Restoring state and reproducing the long-run image score are separate questions.

One hypothesis for differences between launches is variation in the order of gradient accumulation.
The installed [gsplat 1.5.3 backward kernel](https://github.com/nerfstudio-project/gsplat/blob/v1.5.3/gsplat/cuda/csrc/RasterizeToPixels3DGSBwd.cu#L238-L256)
uses floating-point atomic additions. [CUDA's execution model](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-c-programming-guide/index.html#simt-architecture)
does not prescribe the order of competing atomic updates. [Floating-point rounding](https://docs.nvidia.com/cuda/floating-point/index.html)
can make a sum depend on order. The [MCMC strategy](https://github.com/nerfstudio-project/gsplat/blob/v1.5.3/gsplat/strategy/mcmc.py#L105-L130)
periodically changes which splats are active and adds noise to positions. Small numerical differences
could grow over the remaining 5,000 steps. The recorded state comparison cannot identify the first
divergent operation.

In a future authorised diagnostic, compare two restores before and after the first post-restart step.
Fingerprint parameter tensors, selected camera, gradients, optimizer updates, RNG draws and the next
relocation indices separately. If the first difference is in the backward pass, test a fixed-order
reduction on a small scene and measure its time and memory cost. If the first difference predates
backpropagation, inspect checkpoint deserialisation and sampling first. A
[PyTorch deterministic-algorithm check](https://docs.pytorch.org/docs/2.11/notes/randomness.html)
can identify some sources of variation. A third-party CUDA extension still needs its own comparison.
The proxy colour transform is downstream of this test.

## 7. Candidate f1214 and the previous phone run

### Reconstruction and proxy

Passage clearance needs an independent measurement. The candidate used the same two clips,
but the camera solve changed from 565 to 552 registered frames.
Treat old versus new as an end-to-end comparison. Only the old-colour control rendered on the
same new splats isolates the colour change.

| Measure | Archived run | Candidate f1214 | Reading |
|---|---:|---:|---|
| Main model registration | 565/610 | 552/610 | Both clear 90% |
| M1 PSNR, eight evaluation views | 27.6311 dB | 27.0329 dB | Pass on the candidate |
| M1 SSIM, eight evaluation views | 0.92978 | 0.92785 | Pass |
| Step count after interruption | unavailable | 7,000 of 7,000 | Pass, including no-op restart |
| Shared-prefix maximum gap | unavailable | 0.33380 dB | Fails 0.1 dB |
| Objects retained | 69 | 79 | IDs are specific to the reconstruction |
| Mean of per-object IoUs | 0.49568 | 0.50841 | Diagnostic |
| M2 median of per-object mean IoUs | 0.51100 | 0.49436 | Fails 0.50 |
| Named objects | 11 of 69 | 9 of 79 | Clears six. The other 70 lack a confident name. |
| Largest displacement in two seconds | 1.48863 m | 0.00001331 m | New run settles quietly. Physical placement is unverified. |
| Sampled on the configured planning grid | 0 of 20 on the original 0.1 cut | 20 of 20 on C3 B | The new 0.005 grid kept 14.16 m². Sampling alone cannot pass M4. |

Kaggle allocated two T4s. The CUDA directional test gave a maximum view RGB mean absolute error of 8.57 × 10⁻⁸
and minimum old-control error 0.03074. On **all 69 candidate validation views**, the original
reconstruction averaged 26.59135 dB, the transformed proxy 26.59137 dB and the old-basis control
23.90838 dB. The corrected version beat the old basis in 67 views. Mean RGB error against the
original was 0.00000148 on a 0–1 scale. The eight-view M1 evaluation and the 69-view colour check
have different denominators. The former is the registered evidence.

The independent restart gave 26.76009 dB and reloading its finished checkpoint reproduced the same
eight scores. The two restarts from the primary prefix gave 26.83104 and 27.16484 dB. Both restored
all recorded state exactly. The comparison below uses absolute differences of the mean view PSNR,
then counts individual views whose absolute difference exceeded the same 0.1 dB for diagnosis.

| Pair | Gap in dB | Views over 0.1 dB | Largest view gap in dB |
|---|---:|---:|---:|
| Primary versus interrupted independent run | 0.27284 | 8/8 | 0.9017 |
| Primary versus restart A | 0.20189 | 5/8 | 0.8174 |
| Primary versus restart B | 0.13191 | 5/8 | 0.5502 |
| Restart A versus restart B | 0.33380 | 6/8 | 0.6359 |

The first row is the independent control. The last three decide ADR-023. All three miss the limit.
The primary reconstruction alone supplied the proxy.

**Where divergence is first visible.** Six supplemental worker logs downloaded from build v1
record loss to four decimals every 100 steps. These logs supplement the 33 files in the receipts.
The [aggregate](../results/living_room.campaign.json) includes their hashes and comparisons.

| Records compared | Earliest different printed loss | Differing observations |
|---|---|---:|
| Two independent launches before the interruption | Step 200, 0.1270 versus 0.1271 | 18/20 |
| Primary and the independent restart | Step 2,100, 0.0746 versus 0.0764 | 50/50 |
| The three runs from the same prefix | Step 2,200, 0.0642, 0.0623 and 0.0631 | 48/50 for every pair |

Splat counts matched at every logged comparison. All three common-prefix records printed 0.0746 at
2,100. Rounded agreement does not prove tensor equality. Differences before the independent
interruption show why that pair alone cannot identify a checkpoint bug. In a future experiment
instrument steps 2,001–2,200 first, retaining the full-run quality criterion.

### Where M2 loses agreement

The stage computes `proxy_mask_agreement` after fitting the boxes, then `settle_mobility` can
shift a box vertically to rest on another object. Consequently the gate describes the fitted
intermediate geometry. A separate [support diagnostic](../../experiments/mask_support.py) replayed
the stored masks, matched all 600,000 Gaussian assignments after accounting for group order,
and recovered the bottom heights preserved by the refiner. It reproduced all 79 recorded
per-object scores at their published precision and the unrounded median exactly. Applying support
again reproduced final positions to within 0.01 mm and the same mobility designations.

| Candidate ID | Vertical shift (cm) | IoU before | IoU on exported geometry |
|---:|---:|---:|---:|
| 31 | −1.71 | 0.504 | 0.463 |
| 39 | +11.54 | 0.680 | 0.150 |
| 61 | −1.50 | 0.614 | 0.630 |
| 68 | −4.21 | 0.679 | 0.621 |
| 76 | −13.06 | 0.820 | 0.395 |

Before snapping, 39 of 79 scored at least 0.50, compared with 39 of 69 in the previous run.
After snapping, 36 of 79 remained at or above 0.50 and the median was **0.47215**. This diagnostic
does not replace the registered 0.49436. The fit uses up to 16 views with the largest masks.
For the 28 objects with additional views, the median exported IoU was 0.597 on those largest views
and 0.412 on the remaining views. The latter was lower for 21 of 28 objects. These other views
participated in lifting, so they are unsuitable as independent ground truth.

### Does a broader range of viewing directions help?

One CPU comparison used the 23 objects for which more than 16 training views remained after reserving
every fifth observation in the camera list. Both fits started at the same lifted boxes and used the same
16-view limit and optimiser settings. The first took the largest masks. The second began with the largest
mask, then maximised the minimum separation between unit viewing directions weighted by the square
root of mask area. Both used the same 128 reserved object-views for evaluation. A failed projection
counted as zero. The other objects retained their fitted geometry and both scenes went through support
assignment again. The initial median on these 23 objects was 0.3584.

| Reserved views, 23 objects | Largest masks | Direction and area |
|---|---:|---:|
| Median IoU after fitting | 0.5700 | 0.5747 |
| Median IoU after support adjustment | 0.5310 | 0.5407 |
| Exported objects reaching 0.50 | 14 | 14 |
| Dynamic objects across the scene | 9 | 11 |
| Largest displacement over two seconds | 9.31 mm | 13.44 mm |
| Maximum penetration | 9.80 mm | 11.56 mm |

Direction and area helped 15 of 23 objects. The median paired change was +0.0030, ranging from
−0.0572 to +0.0974. The difference of the two medians is larger because each method ranks the
objects differently. Keep the current selection. The small gain leaves the number reaching 0.50
unchanged and the simulation moved farther. Both fits saw information from the reserved views
during lifting. Neither result represents independent accuracy or the 79-object M2 gate.

**Next geometry test.** Record pre-fit, post-fit and exported scores separately. For a proposed
height snap, verify support and reproject the moved box across views before deciding the contact.
Start with objects 39 and 76. Measure both the exported mask loss and support stability on a
separate camera pass. Quiet settling alone can reward a misplaced or immovable box.
Changing the binding score would require a new decision.

## 8. Learning, planning and re-localisation on the candidate

Kaggle ran the learning job once. Its 12 recorded outputs match their hashes. All 300 training
rollouts completed 60 frames each. V-JEPA 2 encoded all 300 with finite 1,024-dimensional features.
The predictor trained for 16,000 steps on the rollout split. Of 6,300 windows, 630 were validation
windows. Each comparison below uses its own run's rollouts. Camera registration, geometry and the
action distribution all changed.

| Metric | Previous phone run | Candidate f1214 | Criterion |
|---|---:|---:|---|
| Frames with near-zero action | 45.55% | 3.58% | Diagnostic |
| Mean signed forward command, normalised | 0.137 | 0.419 | Diagnostic |
| Fraction of frames blocked | 11.51% | 11.27% | Diagnostic |
| M4 latent gain at horizon four | 37.98% | 30.62% | ≥ 30%, pass |
| M4 pose error | 0.0671 m | 0.0918 m | < 0.30 m, pass |
| M4 planning | No completed goals | **14/20** | ≥ 10 of 20, pass |
| M4 critic AUROC | 0.8404 | 0.8537 | ≥ 0.80, pass |
| M4 blocked-step AUROC on held-out rollouts | 0.9599 | 0.8667 | Logged offline |

The change in action coverage matters when interpreting prediction error. A frame counts as stopped
when the magnitudes of its normalised linear and angular commands are below 0.05 and 0.10. A
nonzero command can still be blocked. The stored 0.0 on the previous phone page cannot serve as
a measured success rate or support a 70-percentage-point improvement claim.

### What the robot actually did

The downloaded planning traces replayed locally against the downloaded proxy. The replay reproduced
the remote breakdown byte for byte and verified the timing and both proxy hashes. All four arms used
the identical 20 start, goal and initial heading triples. Each had 40 decisions of two frames at
12 fps, with a 0.5 m goal radius. Independently executing the supplied A* control in MuJoCo also
reproduced its 20 results. A* had a route for all 20 cases.

| Controller or observation | Reached | Only this arm reached | Only the primary arm reached |
|---|---:|---:|---:|
| Primary, dead reckoning and re-localisation every five decisions | **14** | — | — |
| No re-localisation | 13 | 1 | 2 |
| Pose head for heading | 16 | 2 | 0 |
| True pose supplied to the learned planner | 15 | 1 | 0 |
| A* with true pose and the same 80-frame budget | 16 | 5 | 3 |

One goal changes the rate by five percentage points. Use these small paired differences for diagnosis.
The primary arm retains its original protocol. Four of the six misses encountered blocked movement,
compared with one of the 14 successes. All six misses exhausted the step budget. Their closest
approaches ranged from 0.892 to 1.494 m. All seven routes with no intermediate A* corner succeeded.
All three with seven corners failed. Inspect turns, blocked-motion recovery and localisation on the
same failed episodes before attributing the gap to latent prediction.

**Where the drives went.** On this reconstruction the stage-wide 0.1 cut leaves 0.15 m² of free floor
after inflation. C3 B leaves 14.16 m². The 896 positions in the primary replay include initial positions
and subsequent samples, including repeats.

| [Drive band](../../src/world2/eval/drive_breakdown.py) | Positions | Goals that entered | Reached among those goals |
|---|---:|---:|---:|
| A, accepted by the 0.1 grid | 0 | 0 | Unmeasured |
| B, local density at least 0.1 but next to thinner floor | 32 | 6 | 5 |
| C2, local density from 0.02 to below 0.1 | 492 | 17 | 12 |
| C1, local density below 0.02 | 372 | 10 | 5 |

The last two columns overlap because a drive can visit several bands. The **entire** primary test
took place outside the floor retained at 0.1. The success rate measures planning in this simulated
grid. It supplies no physical clearance labels. Five of ten drives entering C1 failed, as did one of
the other ten. Route length and geometry could explain the difference. Focus independent observations
on the least observed turns before treating the extra floor as traversable.

**Blocked-motion warning.** Offline AUROC of 0.8667 did not carry over to the primary controller.
Of 438 executed two-frame decisions, both frames were blocked in 27 decisions, one frame in seven
and neither in 404. At the 0.5 threshold the head flagged one false positive and detected **0/27**
fully blocked decisions. Closed-loop AUROC was 0.2983. Only three goals supplied positives.
One supplied 24 of the 27. Removing that goal as a sensitivity check raises AUROC to 0.9384 on just
three positives and recall remains zero. Keep the full result. Count independent goals, inspect the
stuck trajectory and compare recovery with and without this correction on a future matched panel.
This observation cannot decide the separate S2 blocked-motion protocol.

### Re-localisation on real photos

The same 40 held-out cameras were used for the real image and both controls. Position refers to
planar distance from the COLMAP pose. The start perturbation was the same for the first two arms.

| Image source | Median start | Median end | Median yaw error | Closer at end | Within both limits |
|---|---:|---:|---:|---:|---:|
| Phone photo | 0.1917 m | 0.2342 m | 3.51° | 13/40 | 7/40 |
| Render from the reference pose | 0.1917 m | 0.2259 m | 3.42° | 14/40 | 7/40 |
| No starting offset | 0 m | 0 m | 0° | Already at reference | 40/40 |

The rendered control misses the 0.10 m position limit. ADR-048 leaves the logged real-position
result pending. The 5° rotation check passes. Start with the search and scoring function on rendered
observations. The comparison cannot isolate the additional effect of the camera photos until the
control works. The learned pose-head error of 0.0918 m measures a different task.

## 9. Work completed and time used

The [campaign record](../results/living_room.campaign.json) identifies each private job, its script,
input and receipt hashes, and the derived results. Each job ran at version 1. The [offline audit](../../experiments/README.md#private-run-and-offline-verification)
compared the submitted and returned scripts, upstream jobs, input versions, devices and all 33 files
listed in the five receipts. It also compared the private report with the metrics and source of each
of its eight upstream stages. The separate acceptance verification found no changed evidence.

| Job | Allocation | Script hours | Files checked against receipt |
|---|---|---:|---:|
| Build, restart controls and colour | 2 × T4 | 0.7935 | 11 |
| Object naming | CPU | 0.0560 | 3 |
| Learning, planning and re-localisation | 2 × T4 | 2.7566 | 12 |
| Report | CPU | 0.0090 | 4 |
| Isolated throughput | 2 × T4 | 0.8117 | 3 |

Three different measurements answer three different questions.

| Question | Measurement | Verdict |
|---|---|---|
| M3 throughput on this scene | 1,000 × 64 in 2,921.28 s including bootstrap, simulation, rendering and export. Two allocated T4s give **1.6229 GPU-hours**. | Pass, limit 4 |
| S4 cost of a normal chain | The seven GPU stages in the report sum to **3.0707 hours** with none missing. The training set has 300 × 60 frames. | Logged pass, limit 6 |
| Total work in this campaign | GPU scripts ran for **4.3618 hours**, or **8.7237 allocated device-hours**, including controls and the isolated workload. CPU scripts took a further 0.0650 hours. | Accounting only |

The M3 clock stops when the measured workload finishes. Its audit and receipt add a small amount
to the script time. Both workers exited successfully. The audit inspected all depth and segmentation
arrays and the metadata of both video containers per rollout. It did not decode every video frame.
All 64,000 frames belong to the throughput check alone. The S4 sum follows the stage manifests.
The total includes duplicated work for the restart and throughput tests and excludes queue time.

## 10. Acceptance and next decisions

**Keep the candidate separate.** Substituting its phone evidence in the same register gives the
following comparison. The first two rows require all applicable scenes for each binding ID.
The next two count distinct applications, sharing repository and synthetic evidence only once.
The last column includes accepted exceptions. S4 and S5 do not contribute to these fractions.

| Evidence and unit | Pass | Exception | Pending | Fail | Satisfied |
|---|---:|---:|---:|---:|---:|
| Previous inputs, binding IDs | 20 | 1 | 6 | 0 | 21/27 (77.8%) |
| Substitute candidate, binding IDs | 19 | 1 | 5 | 2 | 20/27 (74.1%) |
| Previous inputs, distinct applications | 48 | 2 | 9 | 0 | 50/59 (84.7%) |
| Substitute candidate, distinct applications | 49 | 2 | 6 | 2 | 51/59 (86.4%) |
| Candidate living room alone | 18 | 1 | 3 | 2 | 19/24 (79.2%) |

The phone gains planning, step recovery and throughput. Garden lacked its own restart and
throughput evidence at the time of this comparison, so only planning cleared a new ID across scenes.
The [19 December Garden checks](../results/mipnerf360_garden.verification.md) are separate.
On this phone candidate, mask agreement drops below the cut. The new PLY needs a separate
attestation. Restart quality moves from pending to fail.
The candidate passes 19/27 IDs (70.4%) without counting exceptions. The phone's only exception
is the shared SimRoom depth measurement under ADR-024.

| Open binding check on the candidate | What must be resolved |
|---|---|
| M1.resume_psnr | All three shared-prefix gaps exceed 0.1 dB. Locate the first divergent training operation before repeating a full run. |
| M2.mask_iou | 0.49436 against 0.50. Recheck the exported boxes as well as the fitted ones, especially support adjustments to 39 and 76. |
| M1.ply_opens | Codex opened the fresh reconstruction in local SuperSplat 3.10.2 and saw 600,000 splats. The owner explicitly left this file pending on 2026-12-15. Its SHA-256 is `de211d07a8270e044fe4d8acfd539b7776c5b30379108481b23fd7874ffe7ae8`. |
| M3.silhouette_alignment | Resolved after this comparison. The owner approved the 19 December direct comparison on 2026-12-29 (§1). The stored record keeps pending. |
| M0.check_green | A clean commit with its own check record and CI is still needed. |

**Release interpretation.** The frozen code and unmodified scene file ran from capture to report.
Both relevant stages read 0.005 from the scene YAML with no command-line override. The stage-wide
default stays at 0.1. If C3 B is treated as opt-in for [PRD §8](../05-prd.md#8-definition-of-done),
credit for a result depending on it needs an accepted exception. No such ruling is inferred from
permission to run. The two numerical failures independently prevent sign-off.

### Can the phases coexist in one product?

**Yes.** Keep a common World2 pipeline and give each run its own inputs, derived files and
evaluation. The archived and candidate phone runs already coexist this way. The height comparison
reuses the original scene program. It requires no second reconstruction or JEPA model.

| Increment | Implementation effort | Evidence needed to move on |
|---|---|---|
| Compare runs and gate counts | Low, working now | Link source revision, input hashes, scene config and report for each run. Keep the baseline read-only. |
| Compare geometric policies | Moderate, one room working | Hold the program, body, edit and endpoint pairs fixed. Report coverage refusals, straight clearance and executed routes separately. |
| Decide physical accuracy | Highest uncertainty | Independent anchors, repeated distances and a verified object placement. Include ambiguous readings and false passages. |
| Compare variants in the product viewer | Moderate, deferred | Replicate only after the first measured comparison separates methods. Keep a run index outside the v1 bundle. Verify each object's visible splats and match IDs across runs only with an explicit correspondence. |

Keep each input root explicit. A lookup that takes the first complete stage can silently mix runs.
Any change to the reconstruction resets the camera solution, splat ownership and ID mapping.
Archive its evidence separately. The difference between the old phone run and f1214 cannot
isolate an algorithm. A paired replay on one program can isolate a grid choice.

**Research sequence.** Keep the recorded runs, the C3 B configuration and the height alternative
available side by side. Start with the R sheet in the original room after verifying object 20.
Report false passages and rejected endpoints along with correct transitions. If the measurements
distinguish the methods, replicate in the second room before generalising the finding. Defer the
viewer selector until that first measured comparison. No second room, viewer switch or further
GPU run was used to obtain these results.
