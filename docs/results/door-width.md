# How the grid changes a doorway

- **Status** — CPU sensitivity study complete. Planner settings unchanged.
- **Last updated** — 2026-12-17
- **Related** — [S6 openings](../specs/S6-360-footage.md#68-the-run-and-its-gates), [counts](door-width.json)

On 17 December 2026, A* crossed the **82 cm opening in 0 of 40 trials** with the production
10 cm grid and a 5 cm margin. At 5 cm per cell and the same margin, it crossed in **40 of 40**.
We completed this CPU study before running the [paired room edit](mipnerf360_room.edit-comparison.md).
Both sides of that comparison keep the production settings.

## What changes the outcome

The chassis is 40 cm wide. The planning radius is 30 cm. The default margin adds 5 cm on
each side. The nominal diameter is therefore 70 cm. The planner rasterises both wall ends
and inflates by a whole number of cells, rounding up. With 10 cm cells, 35 cm and 40 cm of
inflation both give four cells per side. This explains why the last two margins give
identical counts at that resolution.

All widths below are clear openings between wall ends. The first two width columns give the
smallest tested width at which **any** and **all** offsets and orientations had a route.
Each route count has 40 trials. The width step was 1 cm, so these are sampled transitions.

| Cell | Added margin | Cells per side | First route | All 40 | 82 cm | 91 cm | 95 cm | 100 cm |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 cm | 0 cm | 3 | 71 cm | 80 cm | 40 | 40 | 40 | 40 |
| **10 cm** | **5 cm** | **4** | **91 cm** | **100 cm** | **0** | **4** | **20** | **40** |
| 10 cm | 10 cm | 4 | 91 cm | 100 cm | 0 | 4 | 20 | 40 |
| 5 cm | 0 cm | 6 | 66 cm | 70 cm | 40 | 40 | 40 | 40 |
| 5 cm | 5 cm | 7 | 76 cm | 80 cm | 40 | 40 | 40 | 40 |
| 5 cm | 10 cm | 8 | 86 cm | 90 cm | 0 | 40 | 40 | 40 |
| 2.5 cm | 0 cm | 12 | 63 cm | 65 cm | 40 | 40 | 40 | 40 |
| 2.5 cm | 5 cm | 14 | 73 cm | 75 cm | 40 | 40 | 40 | 40 |
| 2.5 cm | 10 cm | 16 | 83 cm | 85 cm | 0 | 40 | 40 | 40 |

A 2 cm width error has different effects in different parts of the table. At 82 cm, changing
the width to 80 or 84 cm leaves the production result unchanged. With 2.5 cm cells and a
10 cm margin, the count goes from 0 at 82 cm to 24 at 84 cm. The proposed 2 cm field
tolerance in [S6 §6.8](../specs/S6-360-footage.md#68-the-run-and-its-gates) remains an estimate.
An A* refusal alone cannot rule out physical passage. These synthetic trials cannot certify clearance.

## Reproduce the study

A 6 by 4 m floor has a central dividing wall 10 cm thick. For each orientation the centre of
the gap moves along the wall in 20 equal subcell steps centred on the midpoint. The vertical
wall separates (1.5, 2) and (4.5, 2) m. The horizontal wall separates (3, 1) and (3, 3) m.
All endpoints remain free. The test rejects any endpoint substitution.

The 51 widths from 60 through 110 cm, 40 placements, three resolutions and three margins
give 18,360 cases. For a fixed frame and endpoint pair the code reuses a result only when
all occupancy bytes match. Across the nine settings A* checked 336 distinct maps, counted
separately per setting. Four-connected free-space labels agreed with every route decision.
The planner forbids corner cutting, so a valid diagonal always has a two-step orthogonal
alternative. Each orientation gave the same count at every width. No controller or robot
motion enters this study.

```sh
uv run python -m experiments.door_width --out out/door-width.json
cmp out/door-width.json docs/results/door-width.json
```

See the [full counts](door-width.json), [study code](../../experiments/door_width.py) and
[regression test](../../tests/test_door_width.py).
