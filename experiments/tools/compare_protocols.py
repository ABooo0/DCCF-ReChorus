"""Match sampled and full-catalog test metrics for the same model checkpoint."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev
from tempfile import TemporaryDirectory

from summarize_main import ROOT, read_csv, select_runs, summary_arguments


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


def checkpoint_comparison(folder, tag, full):
    stages = (f"E1v2-{tag}", f"E2v2-{tag}")
    sampled = {(row["stage"], row["dataset"], row["model"]): row
               for row in read_csv(folder / "local_runs.csv")
               if row["split"] == "test" and row["seed"] == "0" and row["stage"] in stages}
    for dataset in ("Grocery_and_Gourmet_Food", "ML_1MTOPK"):
        for model in ("DCCF", "TIDCCF"):
            try:
                a, b = (sampled[stage, dataset, model] for stage in stages)
            except KeyError as missing:
                raise ValueError(f"Missing completed seed 0 checkpoint: {missing}") from missing
            manifests = [(ROOT / row["log"]).with_suffix(".args.json") for row in (a, b)]
            args_a, args_b = [json.loads(path.read_text(encoding="utf-8")) for path in manifests]
            option = args_b.index("--dev_selection")
            if args_b[option + 1] != "full" or args_a != args_b[:option] + args_b[option + 2:]:
                raise ValueError(f"Expected a matched checkpoint-selection comparison for {dataset}/{model}")
            result = {"dataset": dataset, "model": model, "seed": 0}
            for kind, row in (("sampled_dev", a), ("full_dev", b)):
                checkpoint = row["stage"], Path(row["log"]).stem
                result[f"{kind}_best_epoch"] = row["best_epoch"]
                result[f"{kind}_sampled_test_NDCG@10"] = row["NDCG@10"]
                result[f"{kind}_full_test_NDCG@10"] = full[checkpoint]["NDCG@10"]
            yield result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    summary_arguments(parser)
    parser.add_argument("--selection-comparison", action="store_true", help="Compare v2 sampled/full dev checkpoint pairs")
    args = parser.parse_args()
    if args.selection_comparison and args.version != "v2":
        parser.error("--selection-comparison requires --version v2")
    folder, groups = select_runs(parser, args)
    full = full_catalog_tests(folder)
    if args.version == "v2":
        full = full_catalog_tests(folder.parent) | full
    if args.selection_comparison:
        rows = list(checkpoint_comparison(folder, args.tag, full))
        write_summary(folder / "checkpoint_selection.csv", rows)
        print("Compared matched seed 0 checkpoints:", len(rows))
        return
    summary = []
    for (dataset, model), runs in sorted(groups.items()):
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
    write_summary(folder / "protocol_comparison.csv", summary)
    print("Matched test checkpoints:", sum(len(row["matched_seeds"].split(",")) for row in summary))


def write_summary(path, rows):
    with TemporaryDirectory(dir=path.parent, prefix="rank-summary-") as folder:
        staged = Path(folder) / path.name
        with staged.open("w", encoding="utf-8", newline="") as dest:
            writer = csv.DictWriter(dest, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        staged.replace(path)


if __name__ == "__main__":
    main()
