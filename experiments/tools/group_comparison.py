"""Compare DCCF-v2 and TIDCCF-v2 in the same test groups across official seeds."""

import argparse
from collections import defaultdict
import csv
from statistics import mean, stdev

from group_eval import evaluate, evaluate_full
from summarize_main import ROOT, read_csv, select_runs, summary_arguments


MODELS = ("DCCF", "TIDCCF")
DATASETS = ("Grocery_and_Gourmet_Food", "ML_1MTOPK")


def group_rows(groups, seeds):
    for dataset in DATASETS:
        folder = ROOT / "ReChorus/data" / dataset
        for model in MODELS:
            for seed in seeds:
                row = groups.get((dataset, model), {}).get(seed)
                if row is None:
                    raise ValueError(f"Missing formal checkpoint for {dataset}/{model}/seed {seed}")
                log = ROOT / row["log"]
                recommendations = log.with_suffix("") / f"rec-{model}-test.csv"
                for protocol, scores in (("sampled", evaluate(folder, recommendations, crossed=True)),
                                         ("full", evaluate_full(folder, log))):
                    for scores_for_group in scores:
                        yield {"model": model, "seed": seed, "protocol": protocol, **scores_for_group}


def paired_gains(rows, seeds):
    groups = defaultdict(dict)
    for row in rows:
        label = row["dataset"], row["protocol"], row["group"]
        key = row["model"], row["seed"]
        if key in groups[label]:
            raise ValueError(f"Duplicate group result: {label}/{key}")
        groups[label][key] = row
    expected = {(model, seed) for model in MODELS for seed in seeds}
    for (dataset, protocol, group), matches in sorted(groups.items()):
        if matches.keys() != expected:
            raise ValueError(f"Incomplete or unexpected model and seed pairs for {dataset}/{protocol}/{group}")
        comparisons = [(matches["DCCF", seed], matches["TIDCCF", seed]) for seed in seeds]
        counts = {row["rows"] for pair in comparisons for row in pair}
        other_protocol = "full" if protocol == "sampled" else "sampled"
        counterpart = groups.get((dataset, other_protocol, group), {})
        if len(counts) != 1 or min(counts) < 1 or counterpart.keys() != matches.keys() or any(
            row["rows"] != counterpart[key]["rows"] for key, row in matches.items()
        ):
            raise ValueError(f"Inconsistent test cohort for {dataset}/{protocol}/{group}")
        result = {"dataset": dataset, "protocol": protocol, "group": group,
                  "rows_per_seed": counts.pop(), "seeds": ",".join(map(str, seeds))}
        for metric in ("HR@10", "NDCG@10"):
            delta = [float(upgraded[metric]) - float(base[metric]) for base, upgraded in comparisons]
            result[f"{metric}_mean_gain"] = f"{mean(delta):.8f}"
            result[f"{metric}_gain_sd"] = f"{stdev(delta):.8f}" if len(delta) > 1 else ""
        yield result


def write_table(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        output = csv.DictWriter(handle, fieldnames=rows[0])
        output.writeheader()
        output.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    summary_arguments(parser)
    parser.set_defaults(version="v2")
    parser.add_argument("--seed-count", type=int, default=5, choices=(3, 5))
    parser.add_argument("--from-archived-groups", action="store_true",
                        help="Rebuild gains from the per-seed group table without model checkpoints")
    args = parser.parse_args()
    if args.version != "v2":
        parser.error("The crossed full-catalogue comparison uses the frozen v2 runs")
    folder, groups = select_runs(parser, args)
    seeds = tuple(range(args.seed_count))
    group_file = folder / "activity_popularity_groups.csv"
    if args.from_archived_groups:
        raw = [{**row, "seed": int(row["seed"]), "rows": int(row["rows"])} for row in read_csv(group_file)]
    else:
        raw = list(group_rows(groups, seeds))
    expected_all = {(dataset, protocol) for dataset in DATASETS for protocol in ("sampled", "full")}
    if {(row["dataset"], row["protocol"]) for row in raw if row["group"] == "all"} != expected_all:
        raise ValueError("Expected overall cohorts for both datasets and both ranking protocols")
    gains = list(paired_gains(raw, seeds))
    if not args.from_archived_groups:
        write_table(group_file, raw)
    write_table(folder / "activity_popularity_gains.csv", gains)
    print(f"Verified {len(gains)} matched groups using {len(seeds)} seeds and both ranking protocols")


if __name__ == "__main__":
    main()
