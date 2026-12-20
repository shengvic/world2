# Living room floor, naming and goal sampling

**18 December 2026 · Component check.** On the [r1217 reconstruction](living_room.r1217.md),
the corrected proxy passed mask overlap, naming and settling. The unchanged sampler found
**18 of 20** start–goal pairs. No drives ran on either corrected proxy. Planning and the
**r1217 PLY review remain pending**. The original full run keeps its own results.

[Measurements and hashes](living_room.floor.json) · [Floor selection](../01-architecture.md#63-proxy) ·
[S4 procedure](../specs/S4-phone-capture.md#65-the-run) · [Decisions](../../memory/DECISIONS.md)

## Why the floor moved

Only one Gaussian plane cleared the 5% RANSAC cutoff, with 3,260 of 60,000 sampled
centres. The old estimator accepted it, then warned that 13,429 of 60,585 sparse
points were below it. The warning was only logged, so the suspect plane set alignment
and scale. The sparse estimator ran only when RANSAC found no candidate.

With `proxy.verify_floor_candidate` enabled for `living_room`, a below-floor warning
triggers a comparison **before** alignment. The sparse fit cleared the warning, lay
below every camera with margin and showed a distinct height peak. Of its 3,211 window
points, 1,941 were in the central half. Their shorter in-plane interquartile span was
2.012 capture units, well above the 0.0724 window width. A second plane fitted with
half the tracks also showed a peak on the other half (965 of 1,618 in the centre).
The earlier f1214 solve and its repaired reconstruction already used the sparse
path. Replaying both gave unchanged planes.

| Same r1217 inputs | Original | Corrected |
|---|---:|---:|
| Tilt from mean camera up | 6.92° | 1.89° |
| Sparse points more than 4.2 cm below the plane | 13,429 (22.17%) | 539 (0.89%) |
| Scale at the 1.40 m camera-height prior | 1.3778 | 0.9191 |
| Camera heights, 5th–95th percentiles on the other 429 poses | 0.77–1.71 m | 1.29–1.52 m |
| Preliminary boxes / discarded outside the room | 88 / 67 | 95 / 0 |

Five further fits each held out a fifth of the sparse points, partitioned by a seed-0
permutation. All selected the sparse floor. The largest normal change from the full
fit was 0.21°. Across held-out folds, 519 of 60,585 points (0.86%) fell below the
same relative cutoff. This checks stability within the solve. Absolute scale still
depends on the assumed camera height. There is no independent physical measurement.

The [synthetic fixtures](../../tests/test_floor_thin.py) also test a dense surface
0.65 units above the true floor. Across 100 seeds per case, the guard retained the
Gaussian candidate in all 300 cases with only diffuse points, a line with height
noise or a narrow strip below it. It switched to the lower floor in all 200 level
and tilted floor cases. The separate half-sample check rejected two of the diffuse
clouds that had a peak in the full sample.

## What changed in the proxy

| Measure | r1217 | Corrected locally | Corrected on Kaggle CPU |
|---|---:|---:|---:|
| Retained boxes / dynamic | 19 / 1 | 82 / 8 | 82 / 7 |
| Median fitted mask IoU | 0.49959545 | 0.56091033 | 0.55995636 |
| Median exported mask IoU | 0.49959545 | 0.56091033 | 0.55995636 |
| Accepted support moves / proposed | 0 / 0 | 2 / 12 | 1 / 12 |
| Largest movement on settling | 0.013 mm | 3.585 mm | 3.039 mm |

Both corrected runs used the same 120 saved SAM 2 masks. Independent replays matched
all 600,000 Gaussian assignments in each run. The two corrected runs also agreed on
the initial per-object IoUs. No box lost IoU at export. The median covers a changed
population of objects, so a one-to-one comparison to the old 19 boxes would mislead.

The local scene program matched the earlier forced sparse-floor diagnostic byte for
byte. Kaggle and local floor transforms agreed to within 1.4 × 10⁻¹⁵. The two CPU
environments produced slightly different refined boxes. For example, snapping box
22 improved IoU locally and reduced it on Kaggle, where that move was rejected.
The [record](living_room.floor.json) keeps the two sets of measurements separate.

## Naming check

The same private Kaggle CPU worker scored both sets of boxes with CLIP ViT-B/32
over 44 classes. Each object had five crops. The winning class had to clear 0.35
mean probability, win at least three views and differ from `other`. The old 19
rows and named program reproduced byte for byte. No old object cleared either
threshold. The highest confidence was 0.3362.

On the corrected proxy, **13 of 82** cleared both thresholds against a minimum of
six. Of the 69 remaining boxes, 48 missed both thresholds, 19 missed confidence
alone and two missed agreement alone. Naming preserved all object IDs, geometry,
mobility and physical properties within each proxy.

| Predicted class | Corrected IDs | Winning views out of five, in ID order |
|---|---|---|
| Table | 5, 32, 50 | 5, 5, 5 |
| Shelf | 16, 53, 68 | 3, 4, 4 |
| Sofa | 1, 62 | 3, 5 |
| Box | 18, 22 | 5, 5 |
| Plant | 47 | 4 |
| Television | 30 | 4 |
| Backpack | 29 | 5 |

The crop check found 46 distinct image windows among the 65 used for accepted
labels. IDs 18 and 22 share all five box crops. Several table and shelf IDs reuse
views. The backpack prediction used a projected bounding box and is ambiguous in
the images. All 82 crop selections matched across the corrected proxies. The gate
counts labelled boxes. These data cannot establish naming accuracy or the number
of distinct physical objects.

## Why the sampler returned 18/20

Floor estimation ends before sampling. The planner draws two free cell centres
independently, allowing repeats. They must be 1–3 m apart inclusive and connected
by A*. After 50 rejected pairs it skips that request. Only an accepted pair uses
a random heading draw. The audit reproduced the production positions, headings
and skips with seed 0 and C3 B (`coverage_min_frac = 0.005`, ADR-054 D2).

The count includes both directions and pairs with identical endpoints. A* forbids
cutting corners, so every allowed diagonal also has a two-step route along cell
edges. Four-connected components therefore give the exact reachability test for
these free endpoints. The audit uses the sampler's scalar distance at both limits.

| Grid | Free area | Components | Eligible ordered pairs / all | Sampled |
|---|---:|---:|---:|---:|
| Original r1217 | 1.27 m² | 4 | 1,768 / 16,129 (10.96%) | 20/20 |
| Original sparse replay and corrected local | 17.38 m² | 22 | 170,628 / 3,020,644 (5.65%) | 18/20 |
| Corrected Kaggle proxy | 17.42 m² | 23 | 166,864 / 3,034,564 (5.50%) | 18/20 |

The larger grid contains many more feasible pairs, but far more draws exceed 3 m.
The original sparse replay used 379 attempts. It accepted 18, rejected 314 as too
far and 18 as too close, and found 29 disconnected in-range pairs. These are all
the exhausted requests, using the planner's zero-based indices.

| Proxy | Request | Under 1 m | Over 3 m | In range, disconnected |
|---|---:|---:|---:|---:|
| Original sparse replay and corrected local | 13 | 2 | 47 | 1 |
| Original sparse replay and corrected local | 14 | 2 | 46 | 2 |
| Corrected Kaggle | 8 | 6 | 40 | 4 |
| Corrected Kaggle | 17 | 3 | 44 | 3 |

The coverage masks matched between corrected proxies. Swapping the fitted
footprints of IDs 12, 27, 46 and 54 into the local program accounted for all
50 changed planning cells and reproduced Kaggle's per-request counts.

For eligible fraction *p*, independent draws miss a request with probability
*(1 − p)⁵⁰*. On the original sparse grid this is 5.46%. The probability of filling
all 20 requests is about 32.5% under that model. The default 0.10 coverage cut
leaves **zero** eligible pairs on all three grids. The seed, cut, clearance,
distance band, attempt cap and requirement for 20 completed drives are unchanged.
No earlier driving result transfers to the corrected geometry.

## Reproduction and scope

Private Kaggle CPU job `world2-floor-living-room-p1218` v2 reused the pinned r1217
capture, reconstruction, masks and model cache. All 12 input and 18 output hashes
in the receipt verified. Version 2 added the strip and held-out peak checks. Its
scene program, Gaussian assignments, CLIP rows and named program matched version 1
byte for byte. The component evidence map excludes old learning, driving and
evaluation outputs. The PLY has no new attestation. No private imagery is included.

A second private CPU job, `world2-floor-cached-p1218` v1, copied and hash-checked
the eight CLIP files on the worker before scoring. All eight compared outputs,
including both sets of naming rows, matched v2. Scoring the original proxy took
52 seconds end to end after that copy, compared with 159 and 972 seconds for the
two direct runs. The corrected pass took 67–69 seconds in all three. These jobs
ran on different workers, so the cause of the timing variation remains uncertain.

With a completed proxy directory, run the [offline audit](../../experiments/goal_sampling.py)
from the repository root. It writes counts and input hashes without coordinates.

```sh
uv run python -m experiments.goal_sampling --proxy "$PROXY" --default-cut --out out/goal-audit.json
```
