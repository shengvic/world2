"""Local, blind field sheets for the fixed pair panels. No room coordinates leave the private workspace."""

from __future__ import annotations

import argparse
import csv
import math
import random
from pathlib import Path
from typing import Any

from world2.common.io import load_json, save_json, sha256_file

PANELS = ("pilot", "common")
HEADER = ["marker", "before_1_m", "before_2_m", "after_1_m", "after_2_m"]


def _frozen(root: Path, panels: tuple[str, ...]) -> dict[str, str]:
    result = {}
    for name in panels:
        folder = root / name
        summary = load_json(folder / "summary.json")
        for key in ("panel", "predictions"):
            if sha256_file(folder / f"{key}.json") != summary[f"{key}_sha256"]:
                raise ValueError(f"{key} changed since freeze")
        result[name] = sha256_file(folder / "summary.json")
    return result


def _layout(root: Path, challenge: bool, reference: bool) -> tuple[Path, tuple[str, ...], str]:
    if reference:
        if challenge or load_json(root / "reference/panel.json")["target"] != 20:
            raise ValueError("the reference sheet is separate and requires target 20")
        return root / "reference/survey", ("reference",), "R"
    if challenge:
        return root / "challenge/survey", ("challenge",), "C"
    return root / "survey", PANELS, "L"


def prepare(root: Path, challenge: bool = False, *, reference: bool = False) -> None:
    folder, panels, prefix = _layout(root, challenge, reference)
    frozen = _frozen(root, panels)
    rows = [(k, c) for k in panels for c in load_json(root / k / "panel.json")["cases"]]
    random.SystemRandom().shuffle(rows)
    field = folder / "field"
    field.mkdir(parents=True, exist_ok=False)
    codes = {}
    with (
        (field / "markers.csv").open("x", newline="") as markers,
        (field / "readings.csv").open("x", newline="") as raw,
    ):
        locator, sheet = csv.writer(markers), csv.writer(raw)
        locator.writerow(["marker", "start_x_m", "start_y_m", "goal_x_m", "goal_y_m"])
        sheet.writerow(HEADER)
        for i, (panel, row) in enumerate(rows, 1):
            code = prefix + f"{i:03d}"
            codes[code] = [panel, row["case"]]
            locator.writerow([code, *row["start"], *row["goal"]])
            sheet.writerow([code, "", "", "", ""])
    save_json(folder / "key.json", {"summaries": frozen, "codes": codes, "markers": sha256_file(field / "markers.csv")})
    (folder / "key.sha256").write_text(sha256_file(folder / "key.json") + "\n")


def read_sheet(
    root: Path, sheet: Path, source: str, uncertainty: float, challenge: bool = False, *, reference: bool = False
) -> dict[str, Any]:
    folder, panels, _ = _layout(root, challenge, reference)
    if not source.strip() or not math.isfinite(uncertainty) or uncertainty < 0:
        raise ValueError("provide a source and finite nonnegative uncertainty in metres")
    if (folder / "key.sha256").read_text().strip() != sha256_file(folder / "key.json"):
        raise ValueError("survey key changed after preparation")
    key = load_json(folder / "key.json")
    if key["summaries"] != _frozen(root, panels) or key["markers"] != sha256_file(folder / "field/markers.csv"):
        raise ValueError("survey markers or panel summaries have changed")
    labels: dict[str, Any] = {
        name: {
            "panel_sha256": sha256_file(root / name / "panel.json"),
            "uncertainty_m": uncertainty,
            "source": source,
            "sheet_sha256": sha256_file(sheet),
            "readings_m": {},
        }
        for name in panels
    }
    seen = set()
    with sheet.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.reader(stream)
        if next(reader, []) != HEADER:
            raise ValueError("wrong measurement columns or units")
        for row in reader:
            if len(row) != len(HEADER) or row[0] in seen or row[0] not in key["codes"]:
                raise ValueError("unknown, malformed or duplicate marker")
            seen.add(row[0])
            panel, case = key["codes"][row[0]]
            values = {}
            for state, i in (("before", 1), ("after", 3)):
                readings = [float(x) for x in row[i : i + 2] if x.strip()]
                if any(not math.isfinite(x) or x < 0 for x in readings):
                    raise ValueError("invalid distance")
                values[state] = readings
            labels[panel]["readings_m"][case] = values
    if seen != set(key["codes"]):
        raise ValueError("missing marker, leave unavailable measurements blank")
    return labels


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--sheet", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--challenge", action="store_true", help="use only the supplementary panel")
    mode.add_argument("--reference", action="store_true", help="use only the independent edit on object 20")
    parser.add_argument("--source")
    parser.add_argument("--uncertainty-m", type=float)
    args = parser.parse_args()
    if not args.root.resolve().is_relative_to(Path("out").resolve()):
        parser.error("private workspace must be under out/")
    if args.sheet:
        if args.source is None or args.uncertainty_m is None:
            parser.error("supply --source and --uncertainty-m with measurements")
        raw = read_sheet(
            args.root, args.sheet, args.source, args.uncertainty_m, args.challenge, reference=args.reference
        )
        for panel, data in raw.items():
            save_json(args.root / panel / "measurements.json", data)
    else:
        prepare(args.root, args.challenge, reference=args.reference)
