# Validation-first Implementation Plan

> **For agentic workers:** Use superpowers:executing-plans. Track measured outcomes; source changes alone do not complete a validation task.

**Goal:** Establish trustworthy validation before proceeding through the user's approved five-step roadmap.

**Architecture:** Repair evaluation/training in the existing Python pipeline; keep historical artifacts intact and separate measured execution from reachability.

**Tech Stack:** Python 3.11+, NumPy, PyTorch, MuJoCo, pytest, Ruff, mypy, uv, Kaggle.

**Spec:** docs/superpowers/specs/2026-11-09-validation-first-design.md

## Global Constraints

- Preserve OpenCV cameras, wxyz quaternions, z-up coordinates and stable object IDs.
- Keep GPU imports lazy, artifacts outside Git, and the original 80% recovery / 0.02 m / 1 degree gates.
- Execute roadmap steps in order. Historical result files are evidence, not editable estimates.

## Review Focus

Single-rollout rejection; resume/data/normalization consistency; equal A*/CEM execution budgets;
arrival on the final action; explicit pending status for missing evidence and real captures.

## Task 1: Baseline and split integrity

**Files:** jepa/{splits,data,train}.py, eval/jepa_metrics.py, stages.py, tests/test_jepa.py,
tests/test_split_integrity.py.
**Interface:** checkpoint split provenance and training-only normalization consumed by every evaluation.

- [x] Strict rollout partition helper and training-frame normalization; dependency-light regressions pass.
- [x] Content fingerprints and resume checks reject missing/changed provenance or normalization.
- [x] Wire checkpoint normalization into training, metrics and integration tests.
- [x] Run full `make check` and `make e2e-cpu`; 129 CPU tests and full pipeline pass.

## Task 2: Executed A* baseline

**Files:** new eval/navigation_baseline.py and tests/test_navigation_baseline.py;
eval/planning_eval.py, eval/report.py, tests/test_jepa.py.
**Interface:** execute_astar(program, grid, start, goal, yaw, fps, max_frames, goal_radius)
returns measured success, frames, final distance and blocked moves.

- [x] Write failing tests for short-budget failure, straight/obstacle routes, last-frame arrival and invalid endpoints.
- [x] Implement with Executor/FollowPath and a fresh World; same heading/grid/frame budget as CEM.
- [x] Fix CEM scoring on every executed frame, include measured per-goal baseline and explicit reachability.
- [x] Run focused navigation/JEPA/report tests, then full suite; independent review passed.

## Task 3: Synthetic acceptance

**Files:** eval/{pose_metrics,proxy_metrics,acceptance}.py, synthetic/proxy code as diagnosis requires,
tests/test_acceptance_metrics.py, docs/03-eval-plan.md.
**Interface:** explicit pass/fail/pending report from independently estimated poses and recovered scene objects.

- [x] Implement proper Sim(3) camera alignment and class-aware recovery; focused tests pass.
- [x] Add acceptance CLI with missing measurements marked pending.
- [x] Reproduce pipeline recovery, preserve sampling metadata, constrain coarse-mask refinement: 7/8 (87.5%).
- [x] Independent COLMAP on textured ray-box reference: 52/52 registered, median 0.98 mm / 0.017°.
- [x] CPU reconstruction resume regression matches uninterrupted parameters and PSNR.
- [x] Controlled shared-prefix GPU restarts meet 0.1 dB; earlier independent-prefix failure retained.
- [x] Dense synthetic alignment: 20/20 at 0.03 m spacing / eps2d=0.05; default-profile failures retained.
- [x] Reconcile measured gate outcomes in docs; full checks pass.

## Task 4: Fresh GPU experiment

- [x] Verify read-only Kaggle status and upstream identities; source upload fails on session DNS.
- [x] Retrain room in a fresh output/kernel identity: 16k steps; checkpoint records 270/30 disjoint rollouts.
- [x] Run held-out metrics and executed A* with consistent planning ablations: clean eval v1, 20/20 vs 16/20.
- [x] Record evaluation identity, measured timing and gate outcomes in the validation runbook (billing unmeasured).
- [x] Independently held-out critic: 0.8578 AUROC on 30 verified unseen rollouts (v1 follow-up).

## Approved subsequent roadmap

- [ ] Step 2: masked naming, blocked-head diagnosis, garden re-localisation.
- [ ] Step 3: reproducible object-edit → simulate → render comparison and critic evaluation.
- [ ] Step 4: supplied phone capture through ingestion, poses and reconstruction.
- [ ] Step 5: browser viewer with scene inspection, playback and basic editing.

## Execution ledger

- Initial installation failed on DNS. User installed 54 packages; locked Ruff/mypy and 129 CPU tests now pass.
- 22 focused tests passed before dependency installation. Full integration remained unverified.
- Ruling: keep the user's fresh clone/branch and prior AGENTS.md changes; no extra worktree needed.
- Ruling: historical checkpoints remain evaluable, but clean training requires a fresh run rather than unverifiable resume.
- Ruling: recovery counts matching geometry AND class, per existing docs; retain a separate geometry-only metric.
- Independent review found normalization-resume and stale preprocessing in tests; both were addressed in source.
- System mypy previously found an existing optional-int issue at kaggle/cli.py:105; recheck with locked dependencies.
- Restored this plan after detecting accidental session-log contents; the original session log remains intact.
- CPU reconstruction resume now preserves Adam/RNG and step count; its small regression passes the 0.1 dB gate.
- Naming tests use the approved opt-in mean-background mask recipe; real garden evaluation remains queued.
- Refiner budget test uses a controlled clock around real training; predictor test retains its accuracy threshold with 300 training steps.
- Review caught intermediate-tubelet goal arrivals; regression and scoring fix verified.
- Prepared source manifest and fresh room kernel under out/validation; no GPU job launched because upload DNS fails.
- Coarse splat depth diagnostic: 0.181 m vs independent ray-box reference, above 0.02 m. No M3 pass claimed.


### Step 1 continuation — 2026-11-11

- [x] Critic: verify checkpoint feature/label fingerprint, use only recorded validation rollouts,
  filter before clip limit, and expose independent/legacy sampling explicitly; regression tests pass.
- [x] GPU trainer: persist Adam, LR schedule, MCMC strategy, NumPy sampling and CPU/CUDA RNG;
  reject legacy/mismatched resume, preserve completed step count. CPU state-continuation tests pass.
- [x] Implement subprocess reconstruction interruption audit with real SIGKILL after checkpoint,
  unchanged final schedule, held-out NVS comparison and completed no-op resume; CPU protocol passes.
- [x] Implement independent ray-box camera-z depth/ID reference and missing-depth penalties.
- [x] Prepare separate GPU audit and fresh 1000 × 64-frame throughput kernels; measurements pending.
- [x] Execute GPU kernels and reconcile evidence: controlled resume / opt-in dense depth / critic / throughput pass; historical failures retained.
- Ruling: retain this existing feature branch and checklist ledger; no new worktree or Git commit is needed
  for the authorized continuation. Historical output files and the earlier source dataset stay intact.
- Ruling: GPU checkpoints without optimizer/RNG state now require a fresh output directory for training;
  model artifacts remain usable for evaluation. Approximate legacy resumes cannot meet this audit.
- Ruling: independent critic retains the recorded corruption recipes and context window, changing only
  clip isolation. It does not certify teleported objects or refined-video plausibility.
- Final review: fresh reviewer found throughput timing omitted bootstrap. Fixed the budget to start at
  kernel T0; regression rejects 3h58 work + 8min setup. Full-session and allocated-GPU times both reported.
- Review limits: real CUDA numerics, silhouettes and remote execution still require measurements;
  these are pending acceptance items, not exemptions. Earlier unrelated branch changes were out of
  this incremental review (the earlier validation changes were independently reviewed previously).

- 2026-11-11 follow-up GPU outputs inspected: critic passes; depth fails 12/20 views at
  0.03 m; resume PSNR delta 0.1535 dB fails despite correct final steps. Both independent
  runs diverged by logged step 100, before interruption. Failure evidence is preserved.
- Prepared diagnostic-only shared-prefix continuations (continuous + two restarts) and
  0.015 m sampling on unchanged views. CPU workflow yields identical PSNR; CUDA pending.
  No production defaults or acceptance thresholds changed. Throughput remains queued.

- 2026-11-12 diagnostic inspected: shared checkpoint file hash and both receipts match;
  optimizer/schedule/strategy/RNG restore reports exact. Full vs restart PSNR differences
  0.0108/0.0746 dB (<0.1), all final steps 7,000. Original independent-prefix failure retained.
- Finer 0.015 m spacing passes depth in 16/20 views; four corner views still exceed 2 cm.
  CPU slanted-plane experiment isolates smoothing contribution (eps2d 0.3→0.05 reduces
  error 3.188→1.307 cm at 0.015 m spacing). Prepared a paired depth-only CUDA experiment,
  preserving defaults and thresholds; no repeat training. Submission remains blocked by DNS.

- 2026-11-12 depth-filter outputs verified: all 80 saved case/view arrays reproduce metrics;
  0.03 m / eps2d=0.05 passes 20/20, worst median 1.7452 cm. Explicit renderer option
  integrated with default 0.3 preserved; no general real-scene quality claim.
- Eight new regression tests were red before implementation; focused 14 tests then passed.
  Full Ruff/format/mypy and 153 CPU tests pass; full CPU e2e completes. Fresh narrow
  review approved without findings. Frozen throughput source remains unchanged.
- Next: complete-session throughput measurement, then approved scene-reliability work.

- 2026-11-12 throughput v1 audited: 1,000 × 64 rendered frames, 47.61 min including
  bootstrap, two T4s / 1.587 allocated GPU-hours. JSON, log, stage metrics and pinned
  archive agree. Remote render metadata counted; local media decode not performed.
- Planned validation measurements are complete with the documented profile/resume
  qualifications. Next: Step 2 scene reliability; steps 2–5 are not complete.
