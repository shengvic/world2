# S6 Sprint 4 · Synthetic installation and replay

21 December 2026 · [Verification steps](../runbooks/kaggle-run.md#s6-private-handoff) · [Specification](../specs/S6-360-footage.md#611-private-installation-record)

The synthetic package passed the read-only handoff check. A reviewer could
narrow a 6 m² request to 2 m² without losing any of the four omitted cells.
Swapping the two replay tracks failed verification even after the bundle's
file hashes and the fixture decision were updated.

## What the fixture measured

The [report fixture](../../tests/s6_site.py) decoded a generated video and cut
60 views from five panoramas. It supplied poses, registration records, model
scores and stage timings. Eval read all eight predecessors. It recomputed the
split, checked valid pixels and triangulated two projected endpoints. The
[handoff fixture](../../tests/s6_handoff.py) used the SimRoom program and two
simulated rollouts to exercise the S5 export separately from image quality.

| Check | Result | Planted failure |
|---|---|---|
| Panorama accounting | 5 sampled, 3 training, 2 held out. Two scored views belong to 1 held-out panorama. | Keeping 4 of 5 supported groups gave 80% and missed the provisional target. |
| Mask support | 2,048 unmasked pixels and 2,048 SSIM centres on the two cuts | Changing a mask or scoring a training view blocked review. |
| Fallback centres | 2 cm passed on the synthetic check. | 2.001 cm missed. |
| Scale | 1 m camera height and 0.5 m held-out length gave a 0.5 m estimate. | Changing tape to 1 m gave a 50% miss. Removing tape left scale pending. |
| Opening | 1 cm width error with a supported simulated route | At 5 cm the reference still passed. Claiming the route failed. Withholding clearance preserved the unresolved opening. |
| Stage accounting | Six artificial one-hour accelerator stages at the provisional limit | A small excess missed before rounding. Removing any one of the nine durations left the sum pending. |

The GPU-hour figures test arithmetic only. The scores cannot be used for
M1–M4. This run used no accelerator, field data or new owner attestation.

## CPU rehearsal

The [second fixture](../../tests/s6_handoff.py) rendered SimRoom panoramas at
five positions, supplied the camera poses, registration, initial splats and
object masks, then ran all eight stages from reconstruction through eval on
CPU. The half-metre reference came back as 0.5000 m. Three scored views
contained 3,072 valid pixels. Four rollouts were generated and the handoff
checked two of them. The report leaves GPU-hours blank.

The short predictor run used 12 training steps. It completed two planning
episodes and reached neither goal. Two blocked-motion AUROCs were undefined.
The stage manifests record these as null and identify both paths privately.
The diagnostic page reports the count. M4.planning requires at least 20
completed goals (ADR-043). This rehearsal tests the data passed between stages.

## What the reviewer receives

The [validator](../../src/world2/installation.py) checked the initial request,
survey, evidence, reviewer scope and dated decision against the private files.

| Synthetic record | Value |
|---|---:|
| Requested area | 6 m² |
| Observed area | 3 m² |
| Masked, inaccessible and unknown | 1 m² each |
| Within the fixture decision | 2 m² |
| Omitted, including one uncertain observed cell | 4 m² |
| Rollouts checked against the original simulation | 2 |
| Operator time, including the retake | 27 min |
| Retakes and return visits | 1 each |
| Illustrative total, including USD 2 for the failed attempt | USD 14 |

The time, price, permissions and decision are fictional test inputs.
Rejection leaves the active reference unchanged. Bundle checks cover the
program, labels, object pieces, playback tracks and static viewer. The
operator still has to judge visibility and omissions in a real capture.

The ordinary reporting command refused a raw manifest, isolated stage metrics
and attempts to merge them into another report before writing either file.
The configured CLIP scorer passed the privacy check and its identifier stayed
off the aggregate page. An invalid opening name gave a rejection without
printing private paths. A mismatched operator role blocked the handoff.

Reclassifying a fixture in eval alone left hours blank. Changing the eval
stage list, length result or opening count failed even with new file hashes.
The validator also caught a replaced source rollout after a fresh export
and refused a missing or replaced viewer script. It compared the export
with the stock build recorded before eval.

Swapping the bytes of two 24-Gaussian object files failed verification even
after recomputing the inventory. Every file in the ordinary 4,118-Gaussian
export and a 4,000-Gaussian capped export matched the prior exporter byte
for byte on the same synthetic inputs (17 and 15 files respectively).

Two headless Chrome checks on the exported fixture verified the program identity, visible scene,
object list, playback and rapid rollout changes. These smoke checks do not
measure regular Chrome performance.

## What remains open

The [S6 checklist](../specs/S6-360-footage.md#7-acceptance-criteria) still
has nine checked criteria. A1–A8 and A13 retain their synthetic evidence.
A9 needs permission and a registered export under Q11. A10–A12 need a
measured installation, independent tape and opening checks, actual runtime,
M1–M4 evidence and a reviewed field report. A14 needs the operator walkthrough
and private reviewer decision. Both the new PLY and shared SimRoom silhouette
reviews remain pending. S4's archived verdicts are unchanged.
