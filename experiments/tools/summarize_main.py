"""Aggregate ticked-off main comparisons using the validation-selected configuration."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

from collect_results import ROOT, METRICS


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def eligible_runs(results):
    stages = {}
    for label, dataset in (("Grocery", "Grocery_and_Gourmet_Food"), ("MovieLens", "ML_1MTOPK")):
        table = results / f"validation_{label}_s0.csv"
        if table.exists():
            best = max(read_csv(table), key=lambda row: float(row["dev_NDCG@10"]))
            stages[dataset] = f"E1-temp{float(best['temp']):g}-ssl{float(best['ssl_reg']):g}"
    groups = defaultdict(dict)
    for row in read_csv(results / "local_runs.csv"):
        model, dataset = row["model"], row["dataset"]
        if dataset not in ("Grocery_and_Gourmet_Food", "ML_1MTOPK") or row["split"] != "test":
            continue
        if model in ("DCCF", "TIDCCF"):
            eligible = row["stage"] == stages.get(dataset)
        elif model == "POP":
            eligible = row["stage"] in ("smoke", "E1") and row["epochs"] == "0"
        else:
            eligible = row["stage"] in ("local", "E1")
        if eligible:
            runs = groups[(dataset, model)]
            seed = int(row["seed"])
            if seed in runs:
                previous = runs[seed]["stage"]
                if row["stage"] == previous:
                    raise ValueError(f"Duplicate result for {dataset}, {model}, seed {seed}, {previous}")
                # Formal E1 logs take precedence over the original local baseline.
                if previous == "E1":
                    continue
            runs[seed] = row
    return groups


def v2_runs(results, tag):
    baseline_names = {"POP", "BPRMF", "LightGCN", "BUIR", "DirectAU"}
    groups = defaultdict(dict, {key: rows.copy() for key, rows in eligible_runs(results.parent).items()
                                if key[1] in baseline_names})
    stage = f"E1v2-{tag}"
    observed = set()
    for row in read_csv(results / "local_runs.csv"):
        if row["stage"] != stage or row["split"] != "test":
            continue
        key = row["dataset"], row["model"]
        seed = int(row["seed"])
        if (key, seed) in observed:
            raise ValueError(f"Duplicate result for {key}, seed {seed}, {stage}")
        groups[key][seed] = row
        observed.add((key, seed))
    if not observed:
        raise ValueError(f"No completed main tests for {stage}")
    return groups


def summary_arguments(parser):
    parser.add_argument("--version", choices=("v1", "v2"), default="v1")
    parser.add_argument("--tag", help="The frozen E1v2 tag")


def select_runs(parser, args):
    results = ROOT / "results"
    if args.version == "v2":
        if not args.tag:
            parser.error("--version v2 requires --tag")
        results /= "v2"
        return results, v2_runs(results, args.tag)
    return results, eligible_runs(results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    summary_arguments(parser)
    args = parser.parse_args()
    results, groups = select_runs(parser, args)
    summary = []
    for (dataset, model), runs in sorted(groups.items()):
        result = {"dataset": dataset, "model": model, "runs": len(runs),
                  "seeds": ",".join(str(x) for x in sorted(runs))}
        if args.version == "v2":
            result["source_stages"] = ",".join(sorted({row["stage"] for row in runs.values()}))
        for key in METRICS:
            values = [float(r[key]) for r in runs.values()]
            result[f"{key}_mean"] = f"{mean(values):.6f}"
            result[f"{key}_sample_sd"] = f"{stdev(values):.6f}" if len(values) >= 2 else ""
        summary.append(result)
    if not summary:
        raise SystemExit("No eligible results")
    with (results / "main_test_summary.csv").open("w", encoding="utf-8", newline="") as dest:
        writer = csv.DictWriter(dest, fieldnames=summary[0])
        writer.writeheader()
        writer.writerows(summary)
    print(f"Summarized {sum(row['runs'] for row in summary)} results in {len(summary)} model/dataset rows")


if __name__ == "__main__":
    main()
