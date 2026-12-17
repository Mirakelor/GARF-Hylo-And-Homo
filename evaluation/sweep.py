"""Evaluate ten HyloFrac conditions and report changes from clean predictions."""

import argparse
import csv
import subprocess
import sys
from pathlib import Path

from evaluate import CONDITIONS
from report import write_csv


def compare(root):
    rows = []
    for condition in CONDITIONS:
        with (root / condition / "summary.csv").open(newline="") as handle:
            row = next(csv.DictReader(handle))
        if row.pop("group") != "all":
            raise ValueError(f"Missing overall summary for {condition}")
        if rows and row["scenes"] != rows[0]["scenes"]:
            raise ValueError(f"Scene count differs for {condition}")
        result = {"condition": condition, **row}
        for key, value in row.items():
            if key not in ("scenes", "parts"):
                baseline = rows[0][key] if rows else value
                result[f"delta_{key}"] = float(value) - float(baseline)
        rows.append(result)
    write_csv(root / "comparison.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    args, extra = parser.parse_known_args()
    if not args.manifest.is_file():
        parser.error("Provide an existing foreign-fragment manifest.")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Choose a new output directory.")
    for condition in CONDITIONS:
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).with_name("evaluate.py")),
                *extra,
                "--dataset",
                "hylo",
                "--manifest",
                str(args.manifest),
                "--condition",
                condition,
                "--output",
                str(args.output / condition),
            ],
            check=True,
        )
    compare(args.output)


if __name__ == "__main__":
    main()
