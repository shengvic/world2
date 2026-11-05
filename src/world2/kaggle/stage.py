"""Entry point used inside Kaggle kernels (and by the CLI): run one stage under a time budget.

python -m world2.kaggle.stage --stage recon --scene mipnerf360_room --timeout-s 7200 --workspace /kaggle/working
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from world2.common.budget import TimeBudget
from world2.common.paths import Workspace


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True)
    ap.add_argument("--scene", required=True)
    ap.add_argument("--timeout-s", type=float, default=None)
    ap.add_argument("--margin-s", type=float, default=20 * 60)
    ap.add_argument("--workspace", default=None)
    ap.add_argument("--configs", default=None, help="configs/ directory (defaults to the installed repo's)")
    ap.add_argument("-o", "--override", action="append", default=[], help="key.sub=value")
    ap.add_argument("--config-file", default=None, help="JSON with the full stage config (used by shard children)")
    args = ap.parse_args(argv)
    from world2 import stages
    from world2.common.config import apply_overrides
    from world2.common.io import load_json

    ws = Workspace(Path(args.workspace)) if args.workspace else Workspace.default()
    if args.config_file:
        cfg = apply_overrides(dict(load_json(args.config_file)), args.override)
    else:
        cfg = stages.load_stage_config(
            args.stage, args.scene, args.override, Path(args.configs) if args.configs else None
        )
    budget = TimeBudget.from_timeout(args.timeout_s, args.margin_s)
    metrics = stages.run(args.stage, args.scene, cfg, ws, budget)
    print(
        f"[world2] {args.stage}/{args.scene}: "
        + ", ".join(f"{k}={v}" for k, v in metrics.items() if isinstance(v, (int, float, str, bool)))
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
