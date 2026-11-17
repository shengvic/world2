# Scene reliability experiments

- **Status:** all three experiments audited; garden re-localisation improves; S2 measured the blocked head in closed loop and ended on the exit `open` (ADR-035, proposed)
- **Last updated:** 2026-11-18
- **Related:** validation-first.md; ../superpowers/plans/2026-11-12-scene-reliability.md
- **Current checks (2026-11-16):** `make check` passes 489 CPU tests (plus lint, mypy and `docs-check`). The closed-loop blocked-motion failure below is outside the gate register; the register's logged `M4.blocked_auroc` reads the offline value (S1 reports). Its follow-up is S2

## Findings so far

Clean room planning succeeds on 20/20 goals, but its blocked-motion head misses all
five majority-blocked steps. Four additional steps are half-blocked. At diagnostic
thresholds 0.05, 0.1, 0.2, 0.3 and 0.5, none of the four saved planning protocols
has a true positive. The old probabilities were rounded to three decimals: a saved
zero is not proof of an exact zero. Offline AUROC 0.9614 is not evidence that this
head reliably detects planning-time collisions. Do not tune the threshold on these
evaluation episodes and report the same episodes as an independent improvement.

`out/reliability/room-blocked-diagnosis.json` preserves the source metrics hash and
reports majority labels (>0.5) separately from any-blocked labels (>0). No historical
metric or threshold was changed. New traces retain unrounded probabilities, chosen
normalized actions, observed/padded frame counts, and normalized context RMS/max.
These distinguish low scores from rounding and help investigate context/action shift;
they do not yet establish the cause or fix the head.

## Prepared runs

| Kernel suffix | Device | Comparison |
|---|---|---|
| naming-1112 | CPU | Original versus mean-background masked crops on room and garden |
| room-1112 | T4 | Clean checkpoint, raw blocked traces, re-localisation versus none |
| garden-1112 | T4 | Legacy checkpoint, same-seed 20-goal re-localisation versus none |

All IDs start with `shengruan/world2-reliability-`. The source is pinned to
`world2-validation-src-20261111/1`, with two explicitly hashed reporting overlays
and a hashed experiment payload. `out/reliability/package.json` records the exact
identity. The launcher verifies code, metadata and archive hashes; receipts prevent
duplicate submissions. Existing checkpoints are reused without training.

```bash
zsh out/reliability/launch.sh
# Or one run: zsh out/reliability/launch.sh naming
```

The session launch attempt failed resolving `api.kaggle.com` before submission.
Run the launcher locally. For a completed run, replace `naming` below with `room`
or `garden` as needed:

```bash
kaggle kernels output shengruan/world2-reliability-naming-1112 \
  -p out/reliability/results/naming --page-size 200
```

These jobs export small reports/crop sheets, not the prior 64,000-frame workload.

## Interpretation and review

Naming keeps vocabulary, thresholds, crop coordinates and selected views identical.
Physics priors remain unchanged. Review the first ten object IDs, fixed before
looking at results, as right/wrong/undecidable using original and masked crop sheets.
Report accepted-label precision on decidable named objects, undecidable counts,
coverage, and baseline/candidate changes on the same IDs. A higher named count is
not higher precision. Keep precision pending until the images have been inspected.

Garden uses its existing legacy weights; it does not inherit clean room holdout
independence. Both planning arms read the original rollout image resolution, use the
same starts/goals/headings and reject a mismatched episode set. Report successes,
new failures, drift, blocked moves and runtime. These rendered observations match
the splat map by construction; real-camera robustness is unmeasured.

Thirteen new tests cover diagnostic labels/invalid evidence/paired episodes and a real
CPU planner with a known tiny probability. The rounding regression failed before
the change and then passed. Final `make check` of this work (2026-11-13): **166 passed**, one GPU deselected, Ruff/format/mypy clean
(`out/reliability/final-check.log`). Full CPU e2e completed, and both experiment payload smoke paths
passed against the exact frozen source plus overlays. A fresh review identified missing
trace-coverage validation; it now fails explicitly, with unavailable status for headless
legacy checkpoints. Remote
precision, calibration and garden improvement remain pending.

## Downloaded naming and room evidence (2026-11-13)

Naming and room v1 outputs match the packaged source/checkpoint identities. Recomputed
blocked diagnostics and paired navigation agree with the remote reports. Crop coordinates,
selected views and all object physics/geometry are identical between naming arms.
Raw artifact hashes and checks: `out/reliability/results-verification.json`.

| Measurement | Original / no re-localisation | Masked / re-localisation |
|---|---|---|
| Room labels accepted (all objects) | 24/67 | 19/67 |
| Garden labels accepted (all objects) | 28/39 | 11/39 |
| Room navigation (20 matched goals) | 19/20 | 20/20 |
| Room mean final drift | 0.2469 m | 0.1066 m |
| Room blocked simulation moves | 79 | 14 |

Re-localisation recovers goal 6 with no regressed goals and costs another 12.87 s per
matched episode on average. These observations are renders from the same splat map.

The preselected first ten IDs were visually checked in both five-view crop sheets.
Garden: original has 3 right, 4 wrong, 2 undecidable named labels and 1 abstention;
masked has 5 right, 0 wrong, 1 undecidable and 4 abstentions. Thus decidable named-label
precision is 3/7 versus 5/5 on this small spot-check, with lower coverage. Several hedges
previously called tables become bushes, but both correct tabletop labels are lost.
Room: original has 2 right, 0 wrong, 2 undecidable and 6 abstentions; masked has 1 right,
0 wrong, 1 undecidable and 8 abstentions. Masking finds a plant but removes clear sofa
and armchair labels. Screen type and sofa-component identity remain ambiguous.
This assistant visual review is not independent ground truth or a full-scene precision
estimate. Per-object judgments: `out/reliability/naming-visual-review.json`.
**Decision:** preserve original naming defaults; masked naming remains opt-in.

Unrounded room blocked-head AUROC is **0.23663**, recall **0/5** on majority-blocked
steps; any-blocked recall is **0/9**. Scores for the five positives range from
8.82e-14 to 2.06e-6. Without re-localisation: AUROC **0.11947**, recall **0/37**.
Rounding these new probabilities to three decimals exactly reproduces the prior
traces and AUROC 0.46520 / 0.46109; the difference is lost ranking precision, not
new checkpoint degradation. Thresholds 0.05–0.5 still catch no positives.

Main-run normalized context RMS spans 0.872–1.495, median 0.995; stored validation
clip RMS spans 0.898–1.101. These summaries do not show a gross global scale mismatch
but cannot rule out feature distribution shift. Failures occur both with padded
history and full 16-frame history. Three of five main-run majority collisions, and
35 of 37 without re-localisation, are reverse actions. Action coverage and causal
encoding are follow-up hypotheses, not established causes. No threshold or weights
were changed on these evaluation results.

Garden v1 is COMPLETE, but local outputs are still missing; the session download
attempt failed at DNS. Retrieve them before concluding Step 2:

```bash
kaggle kernels output shengruan/world2-reliability-garden-1112 \
  -p out/reliability/results/garden --page-size 200
```


## Garden comparison verified (2026-11-13)

Garden v1 artifacts are downloaded. The source identity matches the package, the
reported checkpoint hash matches the kernel log, and both comparisons recompute
from the per-goal traces. The 20 starts/goals/headings match with zero skipped goals.
Verification and output hashes: `out/reliability/garden-verification.json`.
The checkpoint bytes were not included in this download; its hash is reported/logged.

| Measurement | Without re-localisation | With re-localisation |
|---|---|---|
| Success | 19/20 | **20/20** |
| Mean final drift | 0.1616 m | **0.0666 m** |
| Blocked simulation moves | 40 | **4** |
| Executed planner actions | 387 | 366 |
| Executed A* success | 20/20 | 20/20 |

Goal 2 is recovered; no goals regress. Re-localisation adds 23.60 s per episode on
average. Across 66 corrections, mean drift falls from 0.0838 to 0.0449 m immediately
around the correction. Both arms use 256 × 192 images, as recorded in the source
rollout manifest. The entire evaluation stage reports 1,774.43 s.

This verifies the garden re-localisation comparison, not an independent learned-model
holdout: the checkpoint uses the legacy window split and has no blocked head. Its
blocked-head diagnostic correctly reports unavailable. Observations and candidate
views come from the same splat map, so real-camera robustness is still unmeasured.

All three planned experiments are now inspected. Retain re-localisation and opt-in
masked naming; do not claim the closed-loop blocked detector is reliable. The next
unresolved Step 2 issue is its action/context generalisation, especially reverse
motion, before declaring broad scene reliability or advancing the product roadmap.

## S2 outcome (2026-11-18)

On 80 evaluation goals of the room, `head` reached 79 and `nohead` 78, against 73 for executed A*. In closed
loop the head detects few blocked moves (pooled precision 0.0851, recall 0.2741) and none on reverse actions.
The exit is `open` with `closed: null`: the head is neither kept nor retired, and no default changed.
Evidence: `out/s2/world2-blocked-motion-mipnerf360-room-s2-eval-v1/` (pull),
`out/s2/world2-blocked-motion-mipnerf360-room-s2-eval-v1-decision/blocked-decision.json` (decision),
`out/s2/world2-blocked-motion-mipnerf360-room-s2-tune-v1-retry1/` (tuning pull), `out/s2/ledger/` (budget).
Results: `docs/03-eval-plan.md` §4.5.1; decision: ADR-035 in `memory/DECISIONS.md`.
Re-make the decision from the pull (`--dest` must be a new directory; the command exits 2 if it exists):

```bash
uv run python -m world2.eval.blocked_motion decide \
  --pull out/s2/world2-blocked-motion-mipnerf360-room-s2-eval-v1 --dest <new dir>
```
