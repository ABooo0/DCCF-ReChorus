"""Run Phase 1 coordinate grids and record the DCCF validation decision."""

import argparse
import csv
from itertools import product
import json
from pathlib import Path
import subprocess
import sys

from run_main import ROOT
from tools.diagnose_training import records
from tune_dccf import DEFAULT_GRID, write_results


DATASET_LABELS = {"Grocery_and_Gourmet_Food": "grocery", "ML_1MTOPK": "movielens"}
HISTORICAL_SAMPLED = {"grocery": 0.3352, "movielens": 0.3241}
METRICS = ("dev_sampled_NDCG@10", "dev_full_NDCG@10")
STEPS = ("control", "1a", "1b", "1c", "1d")
BASE = {
    "lr": 1e-3, "batch_size": 2048, "temp": 1.0, "ssl_reg": 1e-3,
    "emb_reg": 2.5e-5, "cen_reg": 5e-3, "n_intents": 128, "n_layers": 2,
}
STEP_OPTIONS = {
    "control": {},
    "1a": {"lr": (1e-4, 3e-4, 1e-3), "emb_reg": (2.5e-5, 1.25e-4, 5e-4, 2e-3), "cen_reg": (1e-4,)},
    "1b": {"cen_reg": (0.0, 1e-5, 1e-4, 1e-3), "n_intents": (16, 32, 64, 128)},
    "1c": {"temp": (0.2, 0.5, 1.0), "ssl_reg": (0.0, 5e-4, 2e-3, 1e-2, 5e-2)},
    "1d": {"batch_size": (2048, 4096)},
}


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def check_rows(rows, dataset, grid, label):
    expected = set(product(*grid.values()))
    actual = [tuple(float(row[key]) for key in grid) for row in rows]
    if len(actual) != len(expected) or set(actual) != expected:
        raise ValueError(f"Expected {len(expected)} completed grid configurations in {label}, got {len(actual)}")
    if any(row["dataset"] != dataset or row["model"] != "DCCF" or row["seed"] != "0" or
           row["epoch_limit"] != "80" or row["diagnostics"] != "True" or
           not all(0 <= float(row[key]) <= 1 for key in METRICS) for row in rows):
        raise ValueError(f"Invalid Phase 1 dataset, protocol or budget in {label}")
    return rows


def coordinates(row):
    return tuple(float(row[key]) for key in METRICS)


def select(rows, control):
    scored = [(row, coordinates(row)) for row in rows]
    frontier = [
        (row, point) for row, point in scored
        if not any(other != point and all(x >= y for x, y in zip(other, point)) for _, other in scored)
    ]
    reference = coordinates(control)
    if min(reference) <= 0:
        raise ValueError("Relative selection requires a positive control metric in each protocol")

    def balance(candidate):
        ratios = [value / anchor for value, anchor in zip(candidate[1], reference)]
        return min(ratios), sum(ratios)

    return max(frontier, key=balance)[0], [row["log"] for row, _ in frontier]


def params(row):
    return {key: type(value)(row[key]) for key, value in BASE.items()}


def tune_arguments(dataset, suffix, grid, output):
    command = ["--dataset", dataset, "--stage-dir", "E5v2-" + suffix,
               "--output", str(output), "--eval-full-dev", "--diagnostics"]
    for name, values in grid.items():
        command += ["--" + name.replace("_", "-"), *(str(value) for value in values)]
    return command


def export_grid(path, dataset, label, suffix, grid):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open(encoding="utf-8", mode="w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        for index, values in enumerate(product(*grid.values()), 1):
            single = dict(zip(grid, ((value,) for value in values)))
            output = f"results/v2/val_{label}_{suffix}_job{index:03}.csv"
            writer.writerow(["tune", *tune_arguments(dataset, suffix, single, output)])
    print(f"Grid written to {path}")


def write_decision(folder, label, selected, control, stages):
    logs = [ROOT / row["log"] for row in (control, selected)]
    curves = [record for log in logs for record in records(log)]
    write_results(folder / f"diagnose_{label}_base.csv", curves)
    selected_epoch = next(record for record in records(logs[-1]) if record["epoch"] == int(selected["best_epoch"]))
    ratio = selected_epoch["output_norm_ratio"]
    k = int(selected["n_intents"])
    flat = all(selected_epoch[f"mean_top_probability_{side}"] < 2 / k for side in ("user", "item"))
    deltas = {key: float(selected[key]) - float(control[key]) for key in METRICS}
    decision = {
        "dataset": selected["dataset"],
        "parameters": params(selected),
        "selected": selected,
        "control": control,
        "historical_v1_sampled": HISTORICAL_SAMPLED[label],
        "improvement_over_dev_only_control": deltas,
        "selected_epoch_diagnostics": selected_epoch,
        "gate": {
            "best_epoch_at_least_10": int(selected["best_epoch"]) >= 10,
            "both_metrics_above_control": all(delta > 0 for delta in deltas.values()),
            "sampled_above_historical_v1": float(selected[METRICS[0]]) > HISTORICAL_SAMPLED[label],
            "both_sides_flat_below_2_over_k": flat,
        },
        "stages": stages,
    }
    output = folder / f"base_candidate_{label}.json"
    output.write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
    print(f"Phase 1 candidate: {output} (best epoch {selected['best_epoch']}, output norm ratio {ratio:.2f})")
    print(json.dumps(decision["gate"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASET_LABELS, required=True)
    parser.add_argument("--from-step", choices=STEPS, default="control")
    parser.add_argument("--through-step", choices=STEPS, default="1c")
    parser.add_argument("--gpu", help="CUDA_VISIBLE_DEVICES override")
    transfer = parser.add_mutually_exclusive_group()
    transfer.add_argument("--export-grid", type=Path, help="Export the target step as Slurm TSV rows")
    transfer.add_argument("--import-tables", nargs="+", type=Path, help="Combine returned TSV job CSVs for the target step")
    args = parser.parse_args()
    if STEPS.index(args.from_step) > STEPS.index(args.through_step):
        parser.error("--from-step must not follow --through-step")
    assert BASE.keys() == DEFAULT_GRID.keys()

    label = DATASET_LABELS[args.dataset]
    folder = ROOT / "results/v2"
    current = BASE
    control = None
    selected = None
    stages = {}
    for index, step in enumerate(STEPS[:STEPS.index(args.through_step) + 1]):
        grid = {key: STEP_OPTIONS[step].get(key, (value,)) for key, value in current.items()}
        suffix = "control" if step == "control" else "step" + step
        output = folder / f"val_{label}_{suffix}.csv"
        target_step = step == args.through_step
        # Step 1A's coordinates are fixed before evaluating the control, so both can run in parallel.
        if args.export_grid and args.through_step == "1a" and step == "control":
            continue
        if target_step and args.export_grid:
            export_grid(args.export_grid, args.dataset, label, suffix, grid)
            return
        if target_step and args.import_tables:
            rows = [row for table in args.import_tables for row in read_rows(table)]
            check_rows(rows, args.dataset, grid, output)
            for row in rows:
                log = ROOT / row["log"]
                expected_logs = ROOT / "ReChorus/log" / ("E5v2-" + suffix)
                if log.resolve().parent != expected_logs.resolve() or not log.is_file():
                    raise ValueError(f"Restore the original validation log into {expected_logs}: {row['log']}")
            write_results(output, rows)
        if not (args.export_grid or args.import_tables) and index >= STEPS.index(args.from_step):
            command = [sys.executable, str(ROOT / "experiments/tune_dccf.py"),
                       *tune_arguments(args.dataset, suffix, grid, output)]
            if args.gpu is not None:
                command.extend(("--gpu", args.gpu))
            subprocess.run(command, cwd=ROOT, check=True)
        rows = check_rows(read_rows(output), args.dataset, grid, output)
        if step == "control":
            control = rows[0]
            selected, frontier = control, [control["log"]]
        else:
            # 1A selects a point from its prescribed grid. Later steps can keep the previous
            # configuration when a new prototype, contrastive or batch setting has no benefit.
            candidates = rows if step == "1a" else [selected, *rows]
            selected, frontier = select(candidates, control)
        current = params(selected)
        stages[step] = {"table": output.relative_to(ROOT).as_posix(),
                        "selected_log": selected["log"], "pareto_frontier": list(dict.fromkeys(frontier))}
        print(f"{suffix}: selected {selected['log']}, sampled={selected[METRICS[0]]}, "
              f"full={selected[METRICS[1]]}, best_epoch={selected['best_epoch']}", flush=True)

    if args.through_step in ("1c", "1d"):
        write_decision(folder, label, selected, control, stages)


if __name__ == "__main__":
    main()
