# Scene Reliability Implementation Plan

> Use superpowers:executing-plans. Continue the already approved Step 2 inline.

**Goal:** Measure masked naming, diagnose blocked-head failure on executed actions, and compare garden re-localisation on matched episodes.
**Architecture:** Reuse the Python stages and frozen Kaggle source. Add diagnostic reporting without changing planner decisions, thresholds or checkpoint weights. Package fresh experiments with hashed overlays and payloads.
**Tech Stack:** Python, NumPy, PyTorch, pytest, Kaggle CPU/T4.
**Spec:** docs/superpowers/specs/2026-11-09-validation-first-design.md

## Constraints and review focus

Preserve source artifacts, OpenCV cameras, wxyz, z-up and stable IDs. No fabricated naming truth or independent-holdout claims for legacy garden weights. Missing/unequal traces and mismatched goal sets must fail explicitly. All remote outcomes remain pending until inspected.

## Tasks

- [x] Naming preparation: paired paired original/mean runs on the same room and garden proxies, unchanged CLIP vocabulary/thresholds. Save both crop sheets and all labels; assess right/wrong/undecidable on fixed object IDs after download. Label coverage is not precision.
- [x] Blocked reporting: added unrounded probabilities, chosen normalized actions and context statistics to planning traces. Regression: a known sub-0.0005 probability survives serialization and aligns one-for-one with executed actions/labels. Add `eval.reliability.blocked_diagnostics` with literal mixed-block and single-class tests; preserve majority-blocked definition (>0.5), separately report any-blocked (>0).
- [x] Garden packaging: same-seed 20-goal re-localisation/no-relocalisation comparison with the legacy checkpoint. Assert paired starts/goals/yaw; report success, drift, blocked moves and runtime, with no claim of clean retraining.
- [x] Focused tests, full make check (166 passed), CPU e2e, review and frozen-source payload smoke checks complete. Hashes/syntax pass; launch blocked by DNS before submission.
- [x] Inspect remote outputs: fixed-ID naming review and matched room/garden comparisons recorded. Closed-loop blocked-head failure remains unresolved; no broad Step2 completion claim.

## Execution ledger

- Ruling: retain the authorized feature branch and append to this ledger; no extra worktree, commit or upload of unrelated changes.
- Ruling: implementation approach remains the approved incremental Python workflow; no further design approval required.
- Ruling: reuse pinned source 20261111/1 with explicitly hashed reporting-only module overlays; avoid uploading another source dataset for diagnostic instrumentation.
- Initial finding: main room trace has 5 fully blocked and 4 half-blocked steps; all fully blocked scores round to zero. Thresholds 0.05–0.5 all have zero true positives. Diagnose before tuning/retraining.
- Pre-flight: naming does not feed the planner (physics unchanged); room and garden share trace/report schemas. Garden uses legacy weights and therefore cannot inherit room holdout independence.

- Local implementation: raw blocked/action/context traces and diagnostic/paired summaries added.
  The tiny-probability regression failed (rounded to0), then passed. Full checks162 passed,
  one GPU deselected, Ruff/mypy clean; full CPU e2e exits0. Naming and paired planning smoke
  payloads execute on SimRoom; these are execution checks, not real-scene quality evidence.
- Ruling: both real planning arms read image dimensions from their source rollout manifest,
  rather than assuming the current room default also describes legacy garden training.
- Packaging: frozen base plus hash-verified planning_eval/reliability overlays, separate CPU
  naming and T4 room/garden jobs. No new source dataset or retraining needed. Source identity
  and payload hashes live in out/reliability/package.json; original inputs remain unchanged.
- Submission attempt failed at api.kaggle.com DNS before any receipt/job. Ready local command:
  zsh out/reliability/launch.sh (or naming/room/garden separately).

- Fresh reviewer found one important issue: equally truncated p/truth traces could hide
  missing executed actions. Four regression cases failed before the fix, then passed.
  Instrumented runs now require p/truth/action/context coverage; headless legacy models
  explicitly report unavailable. No change to planner decisions or trained weights.
- Both payloads also execute against extracted frozen source with the exact overlays;
  the synthetic paired run is not a real-scene precision/re-localisation measurement.
- Final package identity ends reliability.b0a31d00ebb91644. Prior failed submission had
  no receipts; all three jobs remain unsubmitted. No new source dataset is needed.

- Final make check:166 passed,1 GPU deselected, Ruff/format/mypy clean. No Git commit/push.

- 2026-11-13: naming/room v1 outputs verified against identities and recomputed reports.
  Fixed first-ten visual review recorded in naming-visual-review.json. Garden precision among
  decidable named objects3/7→5/5, but coverage9/10→6/10; room loses correct labels. Keep defaults.
  Room reloc20/20 vs19/20, drift0.1066 vs0.2469 m; blocked raw AUROC0.2366, recall0/5.
  Three-decimal rounding exactly recreates old traces and inflated tied-score AUROC0.4652.
  No threshold tuning performed. Garden COMPLETE; download blocked by session DNS.

- 2026-11-13 garden v1 downloaded/verified:20/20 vs19/20, recoveredgoal2, no regressions;
  drift0.0666 vs0.1616 m, blockedmoves4 vs40, extra23.60 s/episode. Source and logged
  checkpoint identity match, paired reports recompute. Legacy window split/no blocked
  head remains explicit. All experiments reviewed; next unresolved work is blocked-head
  action/context generalisation. No code or threshold changes from this comparison.
