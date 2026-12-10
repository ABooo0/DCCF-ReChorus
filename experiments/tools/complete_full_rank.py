"""Evaluate any newly completed main checkpoints missing a catalog-wide result."""

import csv
import os
import torch

from compare_protocols import full_catalog_tests
from full_rank import evaluate
from summarize_main import ROOT, eligible_runs, read_csv


def main():
    folder = ROOT / "results"
    output = folder / "full_rank_additional_checkpoints.csv"
    known = full_catalog_tests(folder)
    rows = read_csv(output) if output.exists() else []
    torch.set_num_threads(2)
    for runs in eligible_runs(folder).values():
        for run in runs.values():
            log = ROOT / run["log"]
            if (run["stage"], log.stem) in known:
                continue
            rows.extend(evaluate(log, torch.device("cpu")))
            temporary = output.with_suffix(".tmp")
            with temporary.open("w", encoding="utf-8", newline="") as dest:
                writer = csv.DictWriter(dest, fieldnames=rows[0])
                writer.writeheader()
                writer.writerows(rows)
            os.replace(temporary, output)
            print("Evaluated", log.stem, flush=True)


if __name__ == "__main__":
    main()
