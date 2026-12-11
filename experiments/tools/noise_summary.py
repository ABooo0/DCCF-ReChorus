"""Compare noisy Grocery runs to their clean, same-seed test baselines."""

import argparse
import csv
import json
from pathlib import Path

from compare_protocols import full_catalog_tests
from summarize_main import ROOT, read_csv, select_runs, summary_arguments


def check_time_mode(baseline, noisy):
    def options(row):
        log = ROOT / row["log"]
        command = json.loads(log.with_suffix(".args.json").read_text(encoding="utf-8"))
        dataset = command.index("--dataset")
        return command[:dataset] + command[dataset + 2:]

    clean_options, noisy_options = options(baseline), options(noisy)
    if clean_options != noisy_options:
        raise ValueError(f"Time-prior noise run differs from its clean training configuration: {noisy['log']}")
    time_mode = clean_options[clean_options.index("--time_mode") + 1]
    if time_mode not in ("aug", "both"):
        raise ValueError(f"Expected aug or both for the time-prior noise comparison: {noisy['log']}")
    return time_mode


def full_catalog_comparison(full, baseline, noisy):
    keys = [(row["stage"], Path(row["log"]).stem) for row in (baseline, noisy)]
    clean_row, noisy_row = (full[key] for key in keys)
    clean, altered = (float(row["NDCG@10"]) for row in (clean_row, noisy_row))
    if clean_row["rows"] != noisy_row["rows"] or not 0 < clean <= 1 or not 0 <= altered <= 1:
        raise ValueError(f"Expected valid full-catalogue metrics on the same test cohort: {keys}")
    return {
        "clean_full_NDCG@10": clean_row["NDCG@10"],
        "noisy_full_NDCG@10": noisy_row["NDCG@10"],
        "relative_full_drop_percent": f"{100 * (clean - altered) / clean:.3f}",
        "clean_full_HR@10": clean_row["HR@10"],
        "noisy_full_HR@10": noisy_row["HR@10"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    summary_arguments(parser)
    parser.add_argument("--time-tags", nargs=2, metavar=("AUG_TAG", "BOTH_TAG"),
                        help="Tags with clean and noisy runs for each TIDCCF time mode")
    args = parser.parse_args()
    if args.version == "v2" and (not args.time_tags or len(set(args.time_tags)) != 2):
        parser.error("--version v2 requires distinct aug and both --time-tags")
    time_stages = {f"E7v2-{tag}": mode for tag, mode in zip(args.time_tags or (), ("aug", "both"))}
    folder, clean = select_runs(parser, args)
    full = full_catalog_tests(folder.parent) | full_catalog_tests(folder) if args.version == "v2" else {}
    runs = read_csv(folder / "local_runs.csv")
    clean_lookup = {(row["stage"], row["model"], int(row["seed"])): row for row in runs
                    if row["dataset"] == "Grocery_and_Gourmet_Food" and row["split"] == "test"}
    rows = []
    for run in runs:
        if run["split"] != "test" or not run["dataset"].startswith("Grocery_noise"):
            continue
        model, seed = run["model"], int(run["seed"])
        baseline = clean.get(("Grocery_and_Gourmet_Food", model), {}).get(seed)
        time_mode = ""
        if args.version == "v2":
            if model == "TIDCCF" and run["stage"] in time_stages:
                baseline = clean_lookup[run["stage"].replace("E7v2", "E1v2", 1), model, seed]
                time_mode = check_time_mode(baseline, run)
                if time_mode != time_stages[run["stage"]]:
                    raise ValueError(f"Unexpected time mode for {run['stage']}: {time_mode}")
            elif model not in ("LightGCN", "DCCF") or not baseline or run["stage"] != f"E7v2-{args.tag}":
                continue
        elif not baseline or run["stage"] != baseline["stage"].replace("E1", "E7", 1):
            continue
        initial, noisy = (float(row["NDCG@10"]) for row in (baseline, run))
        row = {"noise_percent": int(run["dataset"].removeprefix("Grocery_noise")),
               "model": model, "seed": seed, "clean_NDCG@10": initial, "noisy_NDCG@10": noisy,
               "relative_drop_percent": f"{100 * (initial - noisy) / initial:.3f}" if initial else "",
               "clean_HR@10": baseline["HR@10"], "noisy_HR@10": run["HR@10"],
               "device": run["device"], "stage": run["stage"]}
        if args.version == "v2":
            row.update(time_mode=time_mode, clean_stage=baseline["stage"])
            row.update(full_catalog_comparison(full, baseline, run))
        rows.append(row)
    if not rows:
        raise SystemExit("No completed noisy-data runs with a matched clean baseline")
    rows.sort(key=lambda r: (r["model"], r.get("time_mode", ""), r["seed"], r["noise_percent"]))
    with (folder / "noise_robustness.csv").open("w", encoding="utf-8", newline="") as dest:
        writer = csv.DictWriter(dest, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Compared {len(rows)} noisy test runs with their clean baselines")


if __name__ == "__main__":
    main()
