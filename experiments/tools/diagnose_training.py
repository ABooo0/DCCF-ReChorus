"""Export per-epoch DCCF loss and intent diagnostics from completed validation logs."""

import argparse
import csv
import json
from pathlib import Path


PREFIX = "Training diagnostics: "


def records(log):
    lines = log.read_text(encoding="utf-8").splitlines()
    if not lines or " END: " not in lines[-1]:
        raise ValueError(f"Incomplete training log: {log}")
    rows = [json.loads(line.split(PREFIX, 1)[1]) for line in lines if line.startswith("INFO:root:" + PREFIX)]
    if not rows or [row["epoch"] for row in rows] != list(range(1, len(rows) + 1)):
        raise ValueError(f"Expected one diagnostic record per epoch: {log}")
    return [
        {"stage": log.parent.name, "run": log.stem, **row, "output_norm_ratio":
         row["mean_output_norm"] / row["mean_initial_norm"]}
        for row in rows
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    rows = [row for log in args.logs for row in records(log)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as dest:
        writer = csv.DictWriter(dest, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {len(rows)} epoch records to {args.output}")


if __name__ == "__main__":
    main()
