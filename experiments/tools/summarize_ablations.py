"""List the completed E3/E4 variants alongside their matched main configurations."""

import csv
from collections import defaultdict
from statistics import mean, stdev

from summarize_main import ROOT, eligible_runs, read_csv


def main():
    folder = ROOT / "results"
    groups = defaultdict(list)
    for (dataset, model), runs in eligible_runs(folder).items():
        if model in ("DCCF", "TIDCCF"):
            groups[dataset, model, "main"].extend(runs.values())
    for row in read_csv(folder / "local_runs.csv"):
        if row["split"] == "test" and row["stage"].startswith(("E3-", "E4-")):
            groups[row["dataset"], row["model"], row["stage"]].append(row)
    rows = []
    for (dataset, model, variant), runs in sorted(groups.items()):
        ordered = sorted(runs, key=lambda r: int(r["seed"]))
        result = {"dataset": dataset, "model": model, "variant": variant,
                  "seeds": ",".join(r["seed"] for r in ordered), "runs": len(runs)}
        for metric in ("HR@10", "NDCG@10"):
            values = [float(r[metric]) for r in ordered]
            result[metric + "_mean"] = f"{mean(values):.6f}"
            result[metric + "_sample_sd"] = f"{stdev(values):.6f}" if len(values) > 1 else ""
        rows.append(result)
    with (folder / "ablation_summary.csv").open("w", encoding="utf-8", newline="") as dest:
        writer = csv.DictWriter(dest, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
