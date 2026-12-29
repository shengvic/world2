# Garden restart and throughput

19 December 2026 · Mip-NeRF 360 Garden · private Kaggle T4 jobs

**All three checks passed.** Training resumed to step 7,000. The largest gap in mean PSNR
between runs from the same checkpoint was **0.03992 dB** against a 0.10 dB limit.
The fresh workload used **1.40491 of 4 GPU-hours**.
The [Garden report](mipnerf360_garden.md) has 23 binding passes, zero failures and one
exception. The owner approved the shared SimRoom silhouette review on 2026-12-29. The
existing depth exception is ADR-024.

## Restart

The [restart job](https://www.kaggle.com/code/shengruan/world2-resume-garden-g1219)
used Garden capture v1 and the normal Garden settings. The 185 cameras yielded 161 training views
and 24 held out. All five finished runs scored the same eight held-out views as the
[original evaluation](mipnerf360_garden.json). Training used the 800,000-Gaussian cap and
the 1,024-pixel image limit. The phone-only option `ordered_gradients` stayed off.

One process ran continuously to step 7,000. An independent process received SIGKILL immediately
after saving step 2,000. Starting it again finished the remaining 5,000 steps. Reopening the
completed checkpoint ran no training steps and reproduced all eight view scores exactly.

| Run | Final step | Mean PSNR (dB) | Absolute difference from continuous (dB) |
|---|---:|---:|---:|
| Continuous | 7,000 | 25.14257 | — |
| Independently interrupted | 7,000 | 25.08311 | 0.05946 |
| Reopen completed run | 7,000 | 25.08311 | 0.05946 |
| Shared checkpoint A | 7,000 | 25.10390 | 0.03867 |
| Shared checkpoint B | 7,000 | 25.10265 | 0.03992 |

For ADR-023 the harness copied the continuous run's step-2,000 checkpoint twice. Both copies
matched its SHA-256. Immediately after loading, both workers matched the saved optimizers,
scheduler, refinement strategy, NumPy, PyTorch and CUDA random states, configuration and
checkpoint version. A and B differed by **0.00126 dB**. All three shared comparisons were
within the limit. The independent comparison also passed, so the register records a direct pass.

The gate compares the mean PSNR across eight views for each run. Five views had a spread
over 0.10 dB across the three shared runs. The largest was **0.30342 dB** on `DSC07988`
between the continuous run and A. The rounded training logs first differ at step 2,200
between A and B. They sample every 100 steps and cannot locate the first differing operation.

## Throughput

The [throughput job](https://www.kaggle.com/code/shengruan/world2-throughput-garden-g1219)
rendered **1,000 new rollouts of 64 frames** at 256 × 192 and 12 fps. It started with no previous
rollout input. Each T4 completed 500 rollouts and exited successfully. Both workers used the original
Garden proxy v2, including its 800,000 Gaussians and five dynamic objects. The run kept Garden's 0.1
floor coverage setting. Only the rollout count and duration changed for this workload.

| Timed work | Seconds |
|---|---:|
| Setup and input checks | 61.29 |
| Simulation, rendering and export | 2,412.10 |
| Export inspection and index | 55.46 |
| **Elapsed from script start** | **2,528.84** |

Using unrounded timestamps, 2,528.84303 seconds × 2 T4s ÷ 3,600 = **1.40491 GPU-hours**.
The [4 GPU-hour gate](../../configs/gates.yaml) passes with 2.59509 GPU-hours to spare.
Queueing and Kaggle's subsequent notebook conversion and publication fall outside the timer.

The job read every depth and segmentation array and checked frame count, dimensions and frame
rate in both video containers for every rollout. The downloaded index listed 1,000 consecutive IDs
and 8,000 nonempty files. It records 64,000 frames in each mode. Video checks used container
metadata. The media stayed in temporary storage. This is a timing measurement on the historical
proxy, which predates the directional colour correction in ADR-050. No training data changed.

## Scope

Re-scoring the previous inputs first isolated the three changes made by these jobs.
The [original CI run](https://github.com/shengvic/world2/actions/runs/49969083114) accounts
for the fourth new pass since 14 December. It covers the clean base commit `da9bd44`.
The current report uses [CI run 52474304076](https://github.com/shengvic/world2/actions/runs/52474304076) at `d71781d61a6c`.
Only the shared silhouette gate changed outcome, from pending to pass. SimRoom recovery now reads 8/8 from the proxy used for silhouette comparison.
The GPU jobs used a worktree snapshot with local changes. The original reconstruction metrics,
legacy M4 split and PLY attestation remain tied to the earlier artifacts. No new PLY was
reviewed or approved. The pending phone PLY review is unchanged.

## Verification

The [restart evidence](mipnerf360_garden.resume.json) and
[throughput evidence](mipnerf360_garden.throughput.json) are the original JSON outputs of
version 1 of each job. The [verification record](mipnerf360_garden.verification.json)
contains input identities, SHA-256 hashes, device allocations, configurations and per-view
scores. Both jobs ran the same source snapshot from the worktree at `da9bd44` with wheels v8.
The scripts and source archive matched the copies downloaded from Kaggle.

Run the following checks from the repository root. They need only the checked-in measurements.

```sh
uv run pytest tests/test_garden_verification.py
make docs-check
```

To check the private outputs independently, download the small files with the Kaggle CLI.

```sh
umask 077
mkdir -p out
dest=$(mktemp -d out/garden-audit.XXXXXX)
for role in resume throughput; do
  kaggle kernels output "shengruan/world2-${role}-garden-g1219/1" \
    -p "$dest/$role" --page-size 200 -q --file-pattern '.*[.](log|json)$'
done
cmp "$dest/resume/resume/resume-evidence.json" docs/results/mipnerf360_garden.resume.json
cmp "$dest/throughput/throughput/throughput-audit.json" docs/results/mipnerf360_garden.throughput.json
```

Use that same shell to compare each receipt and every file it lists with the recorded measurements.
Each kernel log also records the SHA-256 of its receipt.

```sh
uv run python - "$dest" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

audit = json.loads(Path("docs/results/mipnerf360_garden.verification.json").read_text())
for role, job in audit["jobs"].items():
    root = Path(sys.argv[1]) / role
    receipt = (root / "job-evidence.json").read_bytes()
    assert hashlib.sha256(receipt).hexdigest() == job["receipt_sha256"]
    files = json.loads(receipt)["files"]
    assert files == job["output_hashes"]
    for name, digest in files.items():
        assert hashlib.sha256((root / name).read_bytes()).hexdigest() == digest, name
    print(role, len(files), "files verified")
PY
```
