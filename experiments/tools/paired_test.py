"""Compare TIDCCF and DCCF on matched seeds using the original candidate scores."""

import argparse
import csv
from pathlib import Path
from statistics import mean

from scipy.stats import ttest_rel

from collect_results import ROOT
from group_eval import evaluate


def compare(dataset, stage):
    pairs = []
    for seed in (0, 1, 2):
        scores = []
        for model in ("DCCF", "TIDCCF"):
            directory = ROOT / "ReChorus/log" / stage / f"{model}-{dataset}-s{seed}"
            log = directory.with_suffix(".txt").read_text(encoding="utf-8")
            if " END: " not in log.rstrip().splitlines()[-1]:
                raise ValueError(f"Run is incomplete: {directory.name}")
            result = next(row for row in evaluate(ROOT / "ReChorus/data" / dataset,
                          directory / f"rec-{model}-test.csv") if row["group"] == "all")
            scores.append(float(result["NDCG@10"]))
        pairs.append(scores)
    base, modified = zip(*pairs)
    statistic, p = ttest_rel(modified, base)
    differences = [b - a for a, b in pairs]
    return {"dataset": dataset, "stage": stage, "metric": "sampled_test_NDCG@10",
            "pairs": len(pairs), **{f"delta_seed{i}": f"{v:.8f}" for i, v in enumerate(differences)},
            "mean_delta": f"{mean(differences):.8f}", "t": f"{statistic:.6f}",
            "df": len(pairs) - 1, "p_two_sided": f"{p:.8f}"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", required=True)
    parser.add_argument("--stage", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    results = [compare(ds, args.stage) for ds in args.datasets]
    with args.output.open("w", encoding="utf-8", newline="") as dest:
        writer = csv.DictWriter(dest, fieldnames=results[0])
        writer.writeheader()
        writer.writerows(results)
    for result in results:
        print(result)
