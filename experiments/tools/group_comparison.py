"""Compare DCCF-v2 and TIDCCF-v2 in the same test groups across official seeds."""

import argparse
from collections import defaultdict
import csv
from statistics import mean, stdev

from group_eval import evaluate, evaluate_full
from summarize_main import ROOT, select_runs, summary_arguments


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
    for (dataset, protocol, group), matches in sorted(groups.items()):
        comparisons = [(matches["DCCF", seed], matches["TIDCCF", seed]) for seed in seeds]
        counts = {row["rows"] for pair in comparisons for row in pair}
        other_protocol = "full" if protocol == "sampled" else "sampled"
        counterpart = groups.get((dataset, other_protocol, group), {})
        if len(counts) != 1 or counterpart.keys() != matches.keys() or any(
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
    args = parser.parse_args()
    if args.version != "v2":
        parser.error("The crossed full-catalogue comparison uses the frozen v2 runs")
    folder, groups = select_runs(parser, args)
    seeds = tuple(range(args.seed_count))
    raw = list(group_rows(groups, seeds))
    gains = list(paired_gains(raw, seeds))
    write_table(folder / "activity_popularity_groups.csv", raw)
    write_table(folder / "activity_popularity_gains.csv", gains)
    print(f"Verified {len(gains)} matched groups using {len(seeds)} seeds and both ranking protocols")


if __name__ == "__main__":
    main()
