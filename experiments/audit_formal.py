"""Verify the frozen formal grids against native logs and both ranking tables."""

import argparse
import json
from pathlib import Path
import re

from formal_grid import DATASET_LABELS, STUDIES, reusable_baselines, study_rows
from run_main import ROOT, planned_runs, safe_tag
from summarize_sensitivity import summarize_dataset
from tools.collect_results import METRICS, read_result
from tools.compare_protocols import full_catalog_tests
from tools.summarize_main import read_csv


def sampled_tests(folder):
    indexed = {}
    for row in read_csv(folder / "local_runs.csv"):
        if row["split"] != "test":
            continue
        key = row["stage"], Path(row["log"]).stem
        if key in indexed:
            raise ValueError(f"Duplicate sampled result for {key}")
        indexed[key] = row
    return indexed


def verify_metrics(row, key):
    if not all(0 <= float(row[metric]) <= 1 for metric in METRICS):
        raise ValueError(f"Rank metrics outside [0, 1] for {key}")


def verify_job(key, command, sampled, catalogue):
    log = ROOT / sampled["log"]
    if log != ROOT / "ReChorus/log" / key[0] / f"{key[1]}.txt":
        raise ValueError(f"The sampled row has an unexpected log path: {key}")
    argv = json.loads(log.with_suffix(".args.json").read_text(encoding="utf-8"))
    if argv != command[1:]:
        raise ValueError(f"The archived arguments differ from the frozen job: {key}")
    original = next((row for row in read_result(log) if row["split"] == "test"), None)
    if original is None or {name: str(value) for name, value in original.items()} != sampled:
        raise ValueError(f"The sampled row differs from its completed native log: {key}")

    trace = log.read_text(encoding="utf-8")
    splits = re.findall(r"^.*Data splits: ([^\r\n]+)$", trace, re.MULTILINE)
    if (splits != ["train,dev"] or "Test Before Training:" in trace or
            trace.index("Dev  After Training:") >= trace.index("Test After Training:")):
        raise ValueError(f"The test protocol did not wait for validation selection: {key}")
    if int(catalogue["rows"]) < 1:
        raise ValueError(f"Missing full catalogue evaluation rows: {key}")
    verify_metrics(sampled, key)
    verify_metrics(catalogue, key)


def verify_study(study, folder, frozen, tag, seeds, sampled, full, reusable):
    if study == "E5":
        count = sum(len(list(summarize_dataset(folder, dataset, frozen[dataset], tag)))
                    for dataset in DATASET_LABELS)
        return f"{count} verified one-factor observations"
    expected = {}
    for dataset in DATASET_LABELS:
        for row in study_rows(study, dataset, tag, seeds, frozen[dataset], reusable):
            ((stage, name, command, _, _, _),) = planned_runs(row[1:])
            key = stage, name
            if key in expected:
                raise ValueError(f"The frozen grid contains duplicate formal jobs: {key}")
            expected[key] = command
    missing_sampled = expected.keys() - sampled.keys()
    missing_full = expected.keys() - full.keys()
    if missing_sampled or missing_full:
        example = sorted(missing_sampled | missing_full)[:5]
        raise ValueError(f"{study} incomplete. Missing {len(missing_sampled)} sampled and {len(missing_full)} "
                         f"full-catalogue runs. Examples: {example}")
    expected_stages = {stage for stage, _ in expected}
    extras = {key for key in sampled if key[0] in expected_stages} - expected.keys()
    if extras:
        raise ValueError(f"{study} has checkpoints outside the frozen grid: {sorted(extras)[:5]}")
    for key, command in expected.items():
        verify_job(key, command, sampled[key], full[key])
    reused = 0
    if study == "E1":
        historical = full_catalog_tests(folder.parent)
        for (dataset, model, seed), row in reusable.items():
            if dataset in DATASET_LABELS and seed in seeds:
                key = row["stage"], Path(row["log"]).stem
                verify_metrics(row, key)
                verify_metrics(historical[key], key)
                reused += 1
    return f"{len(expected)} verified new checkpoints and {reused} reused baselines"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True, type=safe_tag)
    parser.add_argument("--studies", choices=STUDIES, nargs="+", default=list(STUDIES))
    parser.add_argument("--seed-count", type=int, choices=(3, 5), default=5)
    args = parser.parse_args()
    folder = ROOT / "results/v2"
    frozen = json.loads((folder / f"frozen_{args.tag}.json").read_text(encoding="utf-8"))
    sampled = sampled_tests(folder) if set(args.studies) - {"E5"} else {}
    full = full_catalog_tests(folder)
    reusable = reusable_baselines(folder.parent) if "E1" in args.studies else {}
    seeds = tuple(range(args.seed_count))
    for study in dict.fromkeys(args.studies):
        print(f"{study}: {verify_study(study, folder, frozen, args.tag, seeds, sampled, full, reusable)}")


if __name__ == "__main__":
    main()
