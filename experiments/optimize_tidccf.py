"""Run Phase 2 validation grids on the selected Phase 1 DCCF base."""

import argparse
import csv
from itertools import product
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from optimize_base import BASE, DATASET_LABELS, METRICS, coordinates, read_rows, select, tune_arguments
from run_main import ROOT, run_lock
from tune_dccf import dev_result, write_results


STEPS = ("reference", "capacity", "m1-shape", "m1-balance", "m2-placement", "m2-strength")
SIDES = ("user", "item")
TIME_OFF = {"time_mode": "none", "time_ref": "user", "time_window": 10.0, "beta": 0.2}
INTENT_OFF = {"intent_routing": "dot", "intent_temp": 0.2, "proto_reg": 0.0, "balance_reg": 0.0}
WINDOWS = {"user": (10.0, 30.0, 100.0), "global": (30.0, 90.0, 365.0)}
MAX_RELATIVE_LOSS = 0.02


def base_candidate(dataset, folder):
    path = folder / f"base_candidate_{DATASET_LABELS[dataset]}.json"
    if not path.is_file():
        raise ValueError(f"Finish Phase 1 through Step 1C before Phase 2. Missing {path}")
    decision = json.loads(path.read_text(encoding="utf-8"))
    gate = decision["gate"]
    required = ("best_epoch_at_least_10", "both_metrics_above_control", "sampled_above_historical_v1")
    if (decision["dataset"] != dataset or "1c" not in decision["stages"] or
            not all(gate[key] for key in required)):
        raise ValueError(f"Phase 1 numerical gate has not passed for {dataset}. See {path}")
    return decision


def passes_ranking(row, anchor):
    scores = coordinates(row)
    reference = coordinates(anchor)
    return (any(new > old for new, old in zip(scores, reference)) and
            all(new >= (1 - MAX_RELATIVE_LOSS) * old for new, old in zip(scores, reference)))


def describes_intents(geometry, control, k):
    return all(
        geometry[side]["mean_top_probability"] >= 2 / k
        and geometry[side]["effective_intents"] >= 0.7 * k
        and geometry[side]["mean_assignment_entropy"] < control[side]["mean_assignment_entropy"]
        and geometry[side]["mutual_information"] > control[side]["mutual_information"]
        and geometry[side]["max_pair_cosine"] < control[side]["max_pair_cosine"]
        for side in SIDES
    )


def checkpoint_geometry(rows, output):
    import torch
    from tools.intent_analysis import analyze

    torch.set_num_threads(2)
    geometry = {}
    for row in rows:
        records = list(analyze(ROOT / row["log"], dev_only=True))
        geometry[row["log"]] = {record["side"]: record for record in records}
    write_results(output, [record for sides in geometry.values() for record in sides.values()])
    return geometry


def validate_rows(rows, cases, dataset, model, suffix):
    types = {key: type(value) for key, value in cases[0].items()}

    def coordinates_in_grid(row):
        return tuple(kind(row[key]) for key, kind in types.items())

    expected = [coordinates_in_grid(case) for case in cases]
    actual = {coordinates_in_grid(row): row for row in rows}
    if len(rows) != len(expected) or actual.keys() != set(expected):
        raise ValueError(f"Expected {len(expected)} completed configurations for {dataset}/{suffix}, got {len(actual)}")
    expected_dir = ROOT / "ReChorus/log" / ("E5v2-" + suffix)
    for row in rows:
        log = ROOT / row["log"]
        if (row["dataset"] != dataset or row["model"] != model or row["seed"] != "0" or
                row["epoch_limit"] != "80" or row["diagnostics"] != "True" or
                not all(0 <= value <= 1 for value in coordinates(row)) or
                log.resolve().parent != expected_dir.resolve()):
            raise ValueError(f"Unexpected validation run for {dataset}/{suffix}: {row['log']}")
        best, sampled = dev_result(log)
        if best != int(row["best_epoch"]) or float(sampled["NDCG@10"]) != coordinates(row)[0]:
            raise ValueError(f"Validation table does not match the log: {log}")
    return [actual[point] for point in expected]


def case_arguments(dataset, model, suffix, case, output):
    grid = {name: (value,) for name, value in case.items()}
    return ["--model", model, *tune_arguments(dataset, suffix, grid, output)]


def run_step(args, folder, step, cases, model="TIDCCF"):
    label = DATASET_LABELS[args.dataset]
    suffix = "p2-" + step
    output = folder / f"val_{label}_{suffix}.csv"
    target = step == args.through_step
    if target and args.export_grid:
        args.export_grid.parent.mkdir(parents=True, exist_ok=True)
        with args.export_grid.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
            for index, case in enumerate(cases, 1):
                table = f"results/v2/val_{label}_{suffix}_job{index:03}.csv"
                writer.writerow(["tune", *case_arguments(args.dataset, model, suffix, case, table)])
        print(f"Wrote {len(cases)} configurations to {args.export_grid}", flush=True)
        return None
    if target and args.import_tables:
        rows = [row for table in args.import_tables for row in read_rows(table)]
        rows = validate_rows(rows, cases, args.dataset, model, suffix)
        write_results(output, rows)
        return rows
    elif not (args.export_grid or args.import_tables) and STEPS.index(step) >= STEPS.index(args.from_step):
        with TemporaryDirectory() as workspace:
            rows = []
            table = str(Path(workspace) / "case.csv")
            for case in cases:
                command = [sys.executable, str(ROOT / "experiments/tune_dccf.py"),
                           *case_arguments(args.dataset, model, suffix, case, table)]
                if args.gpu is not None:
                    command.extend(("--gpu", args.gpu))
                subprocess.run(command, cwd=ROOT, check=True)
                rows.extend(read_rows(Path(table)))
                write_results(output, rows)
    else:
        rows = read_rows(output)
    return validate_rows(rows, cases, args.dataset, model, suffix)


def optimize(args, folder, base):
    selected = base["selected"]
    base_params = base["parameters"]
    label = DATASET_LABELS[args.dataset]
    k = min(base_params["n_intents"], 64)
    matched_params = {**base_params, "n_intents": k}
    legacy_params = {**BASE, **TIME_OFF, **INTENT_OFF, "time_mode": "both", "proto_reg": 0.01,
                     "balance_reg": 0.01}
    legacy = run_step(args, folder, "reference", [legacy_params])
    if args.through_step == "reference":
        return
    matched = selected
    if matched_params != base_params:
        capacity = run_step(args, folder, "capacity", [matched_params], model="DCCF")
        if args.through_step == "capacity":
            return
        matched = capacity[0]
    elif args.through_step == "capacity":
        print(f"The selected DCCF already provides the K={k} capacity control", flush=True)
        return
    shape_cases = [
        {**matched_params, **TIME_OFF, "intent_routing": "cosine", "intent_temp": temperature,
         "proto_reg": regularization, "balance_reg": 0.01}
        for temperature, regularization in product((0.1, 0.2, 0.5), (0.001, 0.01, 0.05))
    ]
    shape = run_step(args, folder, "m1-shape", shape_cases)
    if args.through_step == "m1-shape":
        return
    shape_pick, _ = select(shape, matched)
    shape_params = configuration(shape_pick)
    balance_cases = [{**shape_params, "balance_reg": value} for value in (0.001, 0.05)]
    balance = run_step(args, folder, "m1-balance", balance_cases)
    if balance is None:
        return
    geometry = checkpoint_geometry([matched, *shape, *balance], folder / f"intent_{label}_p2_m1.csv")
    geometry_passes = {
        row["log"]: describes_intents(geometry[row["log"]], geometry[matched["log"]], k)
        for row in [*shape, *balance]
    }
    viable = [row for row in [*shape, *balance] if geometry_passes[row["log"]]
              and passes_ranking(row, matched) and passes_ranking(row, selected)]
    m1 = select(viable, selected)[0] if viable else None
    if args.through_step == "m1-balance":
        print(f"M1 retained for the time-prior grid: {m1['log'] if m1 else 'none'}", flush=True)
        return
    anchor = m1 or selected
    intent_params = configuration(m1) if m1 else {**base_params, **TIME_OFF, **INTENT_OFF}
    placement_cases = [
        {**intent_params, "time_mode": mode, "time_ref": ref, "time_window": WINDOWS[ref][0]}
        for mode, ref in product(("aug", "base", "both"), WINDOWS)
    ]
    placement = run_step(args, folder, "m2-placement", placement_cases)
    if args.through_step == "m2-placement":
        return
    placement_pick, _ = select(placement, anchor)
    placement_params = configuration(placement_pick)
    strength_cases = [
        {**placement_params, "beta": beta, "time_window": window}
        for beta, window in product((0.2, 0.5, 0.8), WINDOWS[placement_params["time_ref"]])
        if (beta, window) != (placement_params["beta"], placement_params["time_window"])
    ]
    strength = run_step(args, folder, "m2-strength", strength_cases)
    if strength is None:
        return
    def above_legacy(row):
        return all(new > old for new, old in zip(coordinates(row), coordinates(legacy[0])))

    time_candidates = [row for row in [*placement, *strength] if passes_ranking(row, anchor)
                       and passes_ranking(row, selected)]
    m2 = select(time_candidates, selected)[0] if time_candidates else None
    final = m2 or m1
    passing = [row for row in [m1, *time_candidates] if row and above_legacy(row)]
    if passing:
        final = select(passing, selected)[0]
    m3_eligible = bool(m1 and all(geometry[m1["log"]][side]["mean_top_probability"] >= 3 / k for side in SIDES))
    decision = {
        "dataset": args.dataset, "dccf_v2": selected, "tidccf_v1_control": legacy[0],
        "capacity_control": matched, "m1": m1, "m2": m2, "m1_geometry_passes": geometry_passes,
        "m3_eligible": m3_eligible, "max_relative_regression": MAX_RELATIVE_LOSS,
        "selected": final, "parameters": configuration(final) if final else None,
        "retained_modules": {
            "m1": bool(final and final["intent_routing"] == "cosine"),
            "m2": bool(final and final["time_mode"] != "none"),
        },
        "both_above_tidccf_v1": bool(final and above_legacy(final)),
    }
    output = folder / f"tidccf_candidate_{label}.json"
    output.write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
    print(f"Phase 2 candidate decision: {output}", flush=True)


def configuration(row):
    values = BASE | TIME_OFF | INTENT_OFF
    return {name: type(value)(row[name]) for name, value in values.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASET_LABELS, required=True)
    parser.add_argument("--from-step", choices=STEPS, default=STEPS[0])
    parser.add_argument("--through-step", choices=STEPS, default=STEPS[-1])
    parser.add_argument("--gpu", help="CUDA_VISIBLE_DEVICES override")
    transfer = parser.add_mutually_exclusive_group()
    transfer.add_argument("--export-grid", type=Path, help="Write a Slurm TSV for the target step")
    transfer.add_argument("--import-tables", nargs="+", type=Path, help="Merge returned job tables for the target step")
    args = parser.parse_args()
    if STEPS.index(args.from_step) > STEPS.index(args.through_step):
        parser.error("--from-step must not follow --through-step")
    folder = ROOT / "results/v2"
    label = DATASET_LABELS[args.dataset]
    try:
        base = base_candidate(args.dataset, folder)
    except ValueError as error:
        parser.error(str(error))
    with run_lock(folder / f"phase2_{label}.lock"):
        optimize(args, folder, base)


if __name__ == "__main__":
    main()
