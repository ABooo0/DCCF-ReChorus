"""Compare DCCF-family checkpoints on paired seeds under both ranking protocols."""

import argparse
import csv
from pathlib import Path
import re
from statistics import mean

from scipy.stats import ttest_rel

from collect_results import ROOT
from compare_protocols import full_catalog_tests
from group_eval import evaluate


def compare(dataset, stage):
    pairs = []
    for seed in (0, 1, 2):
        scores = []
        for model in ("DCCF", "TIDCCF"):
            scores.append(sampled_score(dataset, stage, f"{model}-{dataset}-s{seed}"))
        pairs.append(scores)
    base, modified = zip(*pairs)
    statistic, p = ttest_rel(modified, base)
    differences = [b - a for a, b in pairs]
    return {"dataset": dataset, "stage": stage, "metric": "sampled_test_NDCG@10",
            "pairs": len(pairs), **{f"delta_seed{i}": f"{v:.8f}" for i, v in enumerate(differences)},
            "mean_delta": f"{mean(differences):.8f}", "t": f"{statistic:.6f}",
            "df": len(pairs) - 1, "p_two_sided": f"{p:.8f}"}


def sampled_score(dataset, stage, run):
    directory = ROOT / "ReChorus/log" / stage / run
    log = directory.with_suffix(".txt").read_text(encoding="utf-8")
    if " END: " not in log.rstrip().splitlines()[-1]:
        raise ValueError(f"Run is incomplete: {stage}/{run}")
    model = run.split("-", 1)[0]
    result = next(row for row in evaluate(ROOT / "ReChorus/data" / dataset,
                  directory / f"rec-{model}-test.csv") if row["group"] == "all")
    return float(result["NDCG@10"])


def compare_v2(dataset, baseline_stage, baseline_model, variant_stage, variant_model, seeds, full):
    baseline = [(baseline_stage, f"{baseline_model}-{dataset}-s{seed}") for seed in seeds]
    variant = [(variant_stage, f"{variant_model}-{dataset}-s{seed}") for seed in seeds]
    protocols = {"sampled": [], "full": []}
    for a, b in zip(baseline, variant):
        protocols["sampled"].append([sampled_score(dataset, *point) for point in (a, b)])
        protocols["full"].append([float(full[point]["NDCG@10"]) for point in (a, b)])
    for protocol, pairs in protocols.items():
        base, modified = zip(*pairs)
        differences = [b - a for a, b in pairs]
        statistic = p = ""
        if len(set(differences)) > 1:
            test_result = ttest_rel(modified, base)
            statistic, p = f"{test_result.statistic:.6f}", f"{test_result.pvalue:.8f}"
        yield {"dataset": dataset, "baseline_stage": baseline_stage, "baseline_model": baseline_model,
               "variant_stage": variant_stage,
               "variant_model": variant_model, "metric": f"{protocol}_test_NDCG@10", "pairs": len(pairs),
               **{f"delta_seed{seed}": f"{delta:.8f}" for seed, delta in zip(seeds, differences)},
               "mean_delta": f"{mean(differences):.8f}", "t": statistic, "df": len(seeds) - 1,
               "p_two_sided": p}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", choices=("v1", "v2"), default="v1")
    parser.add_argument("--datasets", nargs="+", required=True)
    parser.add_argument("--stage", required=True)
    parser.add_argument("--baseline-stage", help="Formal v2 stage to compare with --stage")
    parser.add_argument("--baseline-model", choices=("DCCF", "TIDCCF"), default="DCCF")
    parser.add_argument("--variant-model", choices=("DCCF", "TIDCCF"), default="TIDCCF")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.version == "v2":
        if not all(re.fullmatch(r"E[134]v2-[A-Za-z0-9_-]+", stage or "")
                   for stage in (args.stage, args.baseline_stage)):
            parser.error("Paired v2 comparisons require two formal stage names")
        if len(args.seeds) < 2 or len(args.seeds) != len(set(args.seeds)):
            parser.error("Provide at least two distinct paired seeds")
        full = full_catalog_tests(ROOT / "results/v2")
        results = [row for ds in args.datasets for row in compare_v2(
            ds, args.baseline_stage, args.baseline_model, args.stage, args.variant_model, args.seeds, full)]
    else:
        results = [compare(ds, args.stage) for ds in args.datasets]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as dest:
        writer = csv.DictWriter(dest, fieldnames=results[0])
        writer.writeheader()
        writer.writerows(results)
    for result in results:
        print(result)
