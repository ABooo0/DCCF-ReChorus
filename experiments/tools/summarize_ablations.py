"""List the completed E3/E4 variants alongside their matched main configurations."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

from compare_protocols import full_catalog_tests
from summarize_main import read_csv, select_runs, summary_arguments


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    summary_arguments(parser)
    args = parser.parse_args()
    folder, main_runs = select_runs(parser, args)
    v2 = args.version == "v2"
    full = full_catalog_tests(folder) if v2 else {}
    prefixes = ("E3v2-", "E4v2-") if v2 else ("E3-", "E4-")
    groups = defaultdict(list)
    for (dataset, model), runs in main_runs.items():
        if model in ("DCCF", "TIDCCF"):
            groups[dataset, model, "main"].extend(runs.values())
        if v2 and model == "DCCF":
            groups[dataset, model, "main-e3-seeds"].extend(runs[seed] for seed in (0, 1, 2))
    for row in read_csv(folder / "local_runs.csv"):
        if (row["split"] == "test" and row["stage"].startswith(prefixes) and
                (not v2 or row["stage"].endswith("-" + args.tag))):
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
            if v2:
                matched = [float(full[r["stage"], Path(r["log"]).stem][metric]) for r in ordered]
                result[f"full_{metric}_mean"] = f"{mean(matched):.8f}"
                result[f"full_{metric}_sample_sd"] = f"{stdev(matched):.8f}" if len(matched) > 1 else ""
        rows.append(result)
    with (folder / "ablation_summary.csv").open("w", encoding="utf-8", newline="") as dest:
        writer = csv.DictWriter(dest, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
