"""Match sampled and full-catalog test metrics for the same model checkpoint."""

import csv
from pathlib import Path
from statistics import mean, stdev

from summarize_main import ROOT, eligible_runs, read_csv


def full_catalog_tests(folder):
    full = {}
    for file in sorted(folder.glob("full_rank_*.csv")):
        for row in read_csv(file):
            if row["split"] == "test":
                key = row["stage"], row["run"]
                if key in full and row != full[key]:
                    raise ValueError(f"Conflicting evaluation of {key} in {file}")
                full[key] = row
    return full


def main():
    folder = ROOT / "results"
    full = full_catalog_tests(folder)
    summary = []
    for (dataset, model), runs in sorted(eligible_runs(folder).items()):
        paired = []
        for seed, row in sorted(runs.items()):
            key = row["stage"], Path(row["log"]).stem
            if key in full:
                paired.append((seed, float(row["NDCG@10"]), float(full[key]["NDCG@10"])))
        if not paired:
            continue
        entry = {"dataset": dataset, "model": model, "matched_seeds": ",".join(str(x[0]) for x in paired)}
        for index, name in ((1, "sampled"), (2, "full_catalog")):
            values = [sample[index] for sample in paired]
            entry[name + "_NDCG@10_mean"] = f"{mean(values):.8f}"
            entry[name + "_sample_sd"] = f"{stdev(values):.8f}" if len(values) > 1 else ""
        summary.append(entry)
    if not summary:
        raise SystemExit("No matched test runs")
    with (folder / "protocol_comparison.csv").open("w", encoding="utf-8", newline="") as dest:
        writer = csv.DictWriter(dest, fieldnames=summary[0])
        writer.writeheader()
        writer.writerows(summary)
    print("Matched test checkpoints:", sum(len(row["matched_seeds"].split(",")) for row in summary))


if __name__ == "__main__":
    main()
