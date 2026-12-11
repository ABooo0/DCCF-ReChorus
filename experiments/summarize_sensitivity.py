"""Audit E5-v2 results against the frozen one-factor validation grid."""

import argparse
import json
from pathlib import Path

from formal_grid import sensitivity_cases, sensitivity_design
from optimize_base import DATASET_LABELS, METRICS, read_rows
from run_main import ROOT, safe_tag
from tune_dccf import dev_result, signature, write_results


def verified_rows(folder, dataset, frozen, tag, configurations):
    label = DATASET_LABELS[dataset]
    result = {}
    for index, case in enumerate(configurations, 1):
        source = folder / f"val_{label}_sensitivity_{tag}_{index:03}.csv"
        rows = read_rows(source)
        if len(rows) != 1:
            raise ValueError(f"Expected one completed validation row in {source}")
        row = rows[0]
        if (row["dataset"] != dataset or row["model"] != "TIDCCF" or row["seed"] != "0" or
                row["diagnostics"] != "True" or int(row["epoch_limit"]) != frozen["epochs"] or
                any(type(value)(row[key]) != value for key, value in case.items())):
            raise ValueError(f"The validation row differs from its frozen grid configuration: {source}")
        log = ROOT / row["log"]
        if log.parent.name != f"E5v2-sensitivity-{tag}":
            raise ValueError(f"Unexpected sensitivity log: {log}")
        epoch, sampled = dev_result(log)
        if epoch != int(row["best_epoch"]) or sampled["NDCG@10"] != row[METRICS[0]]:
            raise ValueError(f"Inconsistent validation score or checkpoint in {source}")
        result[signature(case)] = row
    return result


def summarize_dataset(folder, dataset, frozen, tag):
    center, ranges = sensitivity_design(frozen)
    results = verified_rows(folder, dataset, frozen, tag, sensitivity_cases(center, ranges))
    control = results[signature(center)]
    for factor, values in ranges.items():
        values = {center[factor], *map(type(center[factor]), values)}
        for value in sorted(values):
            row = results[signature({**center, factor: value})]
            record = {"dataset": dataset, "factor": factor, "value": value,
                      "center": center[factor], "time_ref": center["time_ref"],
                      "best_epoch": row["best_epoch"], "log": row["log"]}
            for protocol, metric in zip(("sampled", "full"), METRICS):
                current, baseline = float(row[metric]), float(control[metric])
                if not 0 <= current <= 1 or not 0 < baseline <= 1:
                    raise ValueError(f"Invalid {protocol} score in {row['log']}")
                record[metric] = row[metric]
                record[f"{protocol}_change_percent"] = f"{100 * (current / baseline - 1):.8f}"
            yield record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", type=safe_tag, required=True)
    parser.add_argument("--datasets", choices=DATASET_LABELS, nargs="+", default=list(DATASET_LABELS))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    folder = ROOT / "results/v2"
    frozen = json.loads((folder / f"frozen_{args.tag}.json").read_text(encoding="utf-8"))
    rows = [row for dataset in dict.fromkeys(args.datasets)
            for row in summarize_dataset(folder, dataset, frozen[dataset], args.tag)]
    output = args.output or folder / "sensitivity_summary.csv"
    write_results(output, rows)
    print(f"Verified {len(rows)} one-factor observations in {output}")


if __name__ == "__main__":
    main()
