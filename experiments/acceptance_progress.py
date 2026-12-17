"""Compare the two phone records under the same binding gates. Writes only private diagnostics."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from typing import Any

from world2.common.io import load_json, save_json_strict
from world2.eval.acceptance_report import run_acceptance
from world2.eval.gates import load_register, verify_hashes

SCENES = ("simroom", "mipnerf360_room", "mipnerf360_garden", "living_room")
ORDER = ("pass", "exception", "pending", "fail")


def summarise(scopes: dict[str, str], scenes: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Aggregate applicable binding results. A shared result must agree wherever it is cited."""
    seen: dict[tuple[str, str], tuple[str, Any]] = {}
    worst: dict[str, str] = {}
    for scene, gates in scenes.items():
        for row in gates:
            if not row["binding"]:
                continue
            key, status = row["id"], row["status"]
            entity = {"repo": "repo", "scene": scene, "synthetic": row.get("reference", scene)}[scopes[key]]
            evidence = status, row.get("default", {}).get("value")
            if seen.setdefault((key, entity), evidence) != evidence:
                raise ValueError(f"shared results disagree on {key} in {entity}")
            worst[key] = max(worst.get(key, "pass"), status, key=ORDER.index)
    if missing := scopes.keys() - worst.keys():
        raise ValueError(f"binding IDs absent from all reports: {sorted(missing)}")
    by_scope = Counter(status for status, _ in seen.values())
    by_id = Counter(worst.values())
    return {
        "by_id": {key: by_id[key] for key in ORDER},
        "by_scope": {key: by_scope[key] for key in ORDER},
        "by_scene_including_shared": {
            scene: {key: sum(row["binding"] and row["status"] == key for row in gates) for key in ORDER}
            for scene, gates in scenes.items()
        },
        "results": [{"id": key, "scope": unit, "status": seen[key, unit][0]} for key, unit in sorted(seen)],
    }


def compare(root: Path) -> dict[str, Any]:
    """Re-score the original four scenes, then replace only the phone and check its evidence again."""
    if not root.resolve().is_relative_to(Path("out").resolve()):
        raise ValueError("keep the comparison under out/")
    cfg = Path("configs")
    register = cfg / "gates.yaml"
    scopes = {g.id: g.scope for g in load_register(register) if g.binding}
    rows = {}
    result = {}
    for name in ("previous", "candidate"):
        directory = root / ("rechecked" if name == "previous" else "candidate-acceptance")
        maps = cfg / "evidence" if name == "previous" else root / "comparison-maps"
        attestations = (cfg if name == "previous" else maps) / "attestations.yaml"
        for scene in SCENES if name == "previous" else ("living_room",):
            rc = run_acceptance(
                scene=scene,
                evidence_root=Path("out"),
                out=directory,
                evidence_map=maps / f"{scene}.yaml",
                docs_out=None,
                register=register,
                exceptions_path=cfg / "gate_exceptions.yaml",
                decisions=Path("memory/DECISIONS.md"),
                attestations=attestations,
                repo_root=Path.cwd(),
            )
            if rc not in (0, 1, 2):
                raise ValueError(f"could not build {name} report for {scene}")
            report = load_json(directory / f"{scene}.json")
            if verify_hashes(report, Path("out"), Path.cwd()):
                raise ValueError(f"evidence changed in {name} report for {scene}")
            rows[scene] = report["gates"]
        result[name] = summarise(scopes, rows)
    return {"diagnostic_only": True, **result}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    args = cli.parse_args()
    counts = compare(args.root)
    save_json_strict(args.root / "progress.json", counts)
    for label in ("previous", "candidate"):
        print(label, counts[label]["by_id"], counts[label]["by_scope"])
