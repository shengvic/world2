# Validation-first product development

- **Status:** implementation authorized; CPU/reference gates measured, dense rendering and GPU work pending
- **Last updated:** 2026-11-09
- **Related:** docs/01-architecture.md, docs/03-eval-plan.md, docs/04-roadmap-and-risks.md

## Intent and sequence

Deliver the approved sequence: (1) trustworthy validation, (2) reliable scenes,
(3) reproducible object-edit demonstration, (4) fresh phone-capture validation,
(5) a browser viewer. Preserve the Python pipeline and existing artifact contracts.
Do not equate implemented checks with passed experiments.

## Approach

Improve the existing pipeline incrementally. A rewrite would discard working
reconstruction, simulation, and orchestration before a trustworthy comparison
exists. Merely relabeling the roadmap would leave false-positive evaluation
paths intact. The chosen implementation therefore repairs evaluation first and
uses its results to decide subsequent changes.

## Step 1 acceptance

- Run the existing CPU checks and end-to-end pipeline; record failures before changes.
- Never silently use overlapping windows when a rollout split is requested.
- Persist training/validation rollout identities and reject incompatible checkpoint
  resumes. Evaluation must use the checkpoint's normalization and split provenance.
- Execute A* through the controller and simulator on the same start, goal, heading,
  occupancy grid, and frame budget as CEM. Report reachability separately from execution.
- Evaluate the final executed state, including arrival on the last allowed action.
- Keep original synthetic gates: 80% object recovery at IoU 0.5; camera pose error
  below 0.02 m and 1 degree after similarity alignment. Missing evidence is pending,
  never a pass. Resolve discrepancies without silently weakening thresholds.
- Retrain room with a clean rollout split under a new artifact identity; compare
  predictor, critic, and planning results against the recorded chain.

## Later steps

Step 2 adds an opt-in masked naming recipe, records naming precision, diagnoses the
blocked head on executed trajectories, and evaluates garden re-localisation.
Step 3 exports before/after scene programs, simulations, renders, and comparison
metrics from a single reproducible command; refined clips remain optional outputs.
Step 4 needs a user-provided local photo/video path, with no benchmark camera poses.
Step 5 should consume existing scene and rollout artifacts, support playback and
basic editing, and export edits without overwriting the source asset.

## Constraints and unresolved inputs

Use Python 3.11+, lazy GPU imports, deterministic fixtures, OpenCV cameras,
`wxyz` quaternions, z-up coordinates, stable object IDs, and additive metadata.
Real assets stay outside Git. No deployment is required by the current request.
Network access and GPU artifact availability must be established before running
Kaggle experiments. A real phone capture has not yet been supplied. UI details
will be specified after the earlier artifact contracts are exercised.
