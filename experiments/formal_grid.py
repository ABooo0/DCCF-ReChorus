"""Freeze validation decisions and export the Phase 3 Slurm experiment matrix."""

import argparse
import csv
import json
from pathlib import Path
import sys

from optimize_base import DATASET_LABELS, read_rows, select
from optimize_tidccf import INTENT_OFF, TIME_OFF, WINDOWS, base_candidate, configuration
from run_main import MODELS, ROOT, run_lock, safe_tag
from tune_dccf import dev_result, signature

sys.path.insert(0, str(Path(__file__).resolve().parent / "tools"))
from compare_protocols import full_catalog_tests
from summarize_main import eligible_runs


STUDIES = ("E1", "E2", "E3", "E4", "E5", "E7")
GROCERY = "Grocery_and_Gourmet_Food"
FAMILY = ("DCCF", "TIDCCF")


def freeze_dataset(dataset, folder):
    label = DATASET_LABELS[dataset]
    dccf = base_candidate(dataset, folder)
    tidccf = json.loads((folder / f"tidccf_candidate_{label}.json").read_text(encoding="utf-8"))
    if (tidccf["dataset"] != dataset or tidccf["dccf_v2"] != dccf["selected"] or
            not tidccf["selected"] or not tidccf["both_above_tidccf_v1"]):
        raise ValueError(f"Finish the validation gate for {dataset} before selecting formal runs")
    if tidccf["m3_eligible"] and "m3_evaluation" not in tidccf:
        raise ValueError(f"Complete the triggered M3 decision for {dataset} before freezing")
    for row in (dccf["selected"], tidccf["selected"]):
        epoch, _ = dev_result(ROOT / row["log"])
        if epoch != int(row["best_epoch"]):
            raise ValueError(f"Frozen epoch does not match {row['log']}")
    dccf_params, tidccf_params = dccf["parameters"], tidccf["parameters"]
    m1 = tidccf["m1"]
    if m1 is None:
        shape = read_rows(folder / f"val_{label}_p2-m1-shape.csv")
        balance = read_rows(folder / f"val_{label}_p2-m1-balance.csv")
        m1, _ = select(shape + balance, tidccf["capacity_control"])
    m2 = tidccf["m2"]
    if m2 is None:
        placement = read_rows(folder / f"val_{label}_p2-m2-placement.csv")
        strength = read_rows(folder / f"val_{label}_p2-m2-strength.csv")
        m2, _ = select(placement + strength, tidccf["m1"] or dccf["selected"])
    intent_params = {**configuration(m1), **TIME_OFF}
    time_keys = {key: configuration(m2)[key] for key in TIME_OFF}
    if tidccf["retained_modules"]["m2"]:
        time_keys = {key: tidccf_params[key] for key in TIME_OFF}
    time_params = {**dccf_params, "n_intents": tidccf_params["n_intents"], **time_keys, **INTENT_OFF}
    same_capacity = {**dccf_params, "n_intents": intent_params["n_intents"]}
    return {
        "parameters": {"DCCF": dccf_params, "TIDCCF": tidccf_params},
        "epochs": int(dccf["selected"]["epoch_limit"]),
        "validation_logs": {"DCCF": dccf["selected"]["log"], "TIDCCF": tidccf["selected"]["log"],
                            "intent_only": m1["log"], "time_prior": m2["log"]},
        "retained_modules": tidccf["retained_modules"],
        "intent_only": intent_params, "time_only": time_params, "matched_capacity": same_capacity,
    }


def freeze_parameters(folder, tag):
    path = folder / f"frozen_{tag}.json"
    frozen = {dataset: freeze_dataset(dataset, folder) for dataset in DATASET_LABELS}
    serialized = json.dumps(frozen, indent=2) + "\n"
    with run_lock(path.with_suffix(".lock")):
        if path.exists() and path.read_text(encoding="utf-8") != serialized:
            raise ValueError(f"This tag already has frozen parameters. Use a new tag for another validation decision: {path}")
        if not path.exists():
            scratch = path.with_suffix(".tmp")
            scratch.write_text(serialized, encoding="utf-8")
            scratch.replace(path)
    print(f"Frozen Phase 3 parameters: {path}")


def main_row(dataset, model, seed, tag, *, params=None, epochs=None, flags=()):
    row = ["main", "--datasets", dataset, "--models", model, "--seeds", str(seed), "--tag", tag]
    if epochs is not None:
        row.extend(("--epochs", str(epochs)))
    for key, value in (params or {}).items():
        row.extend(("--" + key.replace("_", "-"), str(value)))
    row.extend(flags)
    return row


def sensitivity_design(frozen):
    final = frozen["parameters"]["TIDCCF"]
    center = {**final}
    if not frozen["retained_modules"]["m1"]:
        center.update({key: frozen["intent_only"][key] for key in INTENT_OFF})
    if not frozen["retained_modules"]["m2"]:
        center.update({key: frozen["time_only"][key] for key in TIME_OFF})
    ranges = {"n_intents": (16, 32, 64, 128), "intent_temp": (0.1, 0.2, 0.5),
              "time_window": WINDOWS[center["time_ref"]], "beta": (0.2, 0.5, 0.8),
              "ssl_reg": (0.0, 5e-4, 2e-3, 1e-2, 5e-2)}
    return center, ranges


def sensitivity_cases(center, ranges):
    cases = {signature(center): center}
    for key, values in ranges.items():
        for value in map(type(center[key]), values):
            case = {**center, key: value}
            cases.setdefault(signature(case), case)
    return cases.values()


def sensitivity_rows(dataset, label, tag, frozen):
    center, ranges = sensitivity_design(frozen)
    stage = f"E5v2-sensitivity-{tag}"
    for index, case in enumerate(sensitivity_cases(center, ranges), 1):
        output = f"results/v2/val_{label}_sensitivity_{tag}_{index:03}.csv"
        row = ["tune", "--dataset", dataset, "--model", "TIDCCF", "--seed", "0", "--epochs",
               str(frozen["epochs"]), "--stage-dir", stage, "--output", output, "--eval-full-dev", "--diagnostics"]
        for key, value in case.items():
            row.extend(("--" + key.replace("_", "-"), str(value)))
        yield row


def study_rows(study, dataset, tag, seeds, frozen, reusable):
    params, epochs = frozen["parameters"], frozen["epochs"]
    if study == "E1":
        for model in MODELS:
            for seed in ((0,) if model == "POP" else seeds):
                if (dataset, model, seed) not in reusable:
                    yield main_row(dataset, model, seed, tag, params=params.get(model),
                                   epochs=epochs if model in FAMILY else None)
    elif study == "E2":
        for model in FAMILY:
            yield main_row(dataset, model, 0, tag, params=params[model], epochs=epochs,
                           flags=("--dev-selection", "full"))
    elif study == "E3":
        for variant in ("no-int", "no-gaa", "no-iaa", "no-cl"):
            for seed in seeds[:3]:
                yield main_row(dataset, "DCCF", seed, tag, params=params["DCCF"], epochs=epochs,
                               flags=("--ablation", variant))
    elif study == "E4":
        variants = [("intent-only", "TIDCCF", frozen["intent_only"]), ("time-only", "TIDCCF", frozen["time_only"])]
        if frozen["matched_capacity"] != params["DCCF"]:
            variants.append(("matched-capacity", "DCCF", frozen["matched_capacity"]))
        for variant, model, config in variants:
            for seed in seeds:
                yield main_row(dataset, model, seed, tag, params=config, epochs=epochs, flags=("--ablation", variant))
    elif study == "E5":
        yield from sensitivity_rows(dataset, DATASET_LABELS[dataset], tag, frozen)
    elif study == "E7" and dataset == GROCERY:
        for seed in seeds[:3]:
            for mode in ("aug", "both"):
                config = {**params["TIDCCF"], **{key: frozen["time_only"][key] for key in TIME_OFF}, "time_mode": mode}
                for source in (dataset, "Grocery_noise10", "Grocery_noise20", "Grocery_noise30"):
                    yield main_row(source, "TIDCCF", seed, f"{tag}-{mode}", params=config, epochs=epochs)
            for source in ("Grocery_noise10", "Grocery_noise20", "Grocery_noise30"):
                yield main_row(source, "DCCF", seed, tag, params=params["DCCF"], epochs=epochs)
                yield main_row(source, "LightGCN", seed, tag)


def reusable_baselines(folder):
    full = full_catalog_tests(folder)
    return {(dataset, model, seed): row for (dataset, model), runs in eligible_runs(folder).items()
            if model not in FAMILY for seed, row in runs.items()
            if (row["stage"], Path(row["log"]).stem) in full}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True, type=safe_tag)
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--study", choices=STUDIES)
    parser.add_argument("--datasets", nargs="+", choices=DATASET_LABELS, default=list(DATASET_LABELS))
    parser.add_argument("--seed-count", type=int, choices=(3, 5), default=5)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    folder = ROOT / "results/v2"
    if args.freeze:
        freeze_parameters(folder, args.tag)
    if args.study is None:
        if not args.freeze:
            parser.error("Provide --freeze or select a --study to export")
        return
    if not args.output:
        parser.error("Provide --output for the Slurm grid")
    path = folder / f"frozen_{args.tag}.json"
    frozen = json.loads(path.read_text(encoding="utf-8"))
    reusable = reusable_baselines(folder.parent) if args.study == "E1" else {}
    rows = [row for dataset in dict.fromkeys(args.datasets) for row in study_rows(
        args.study, dataset, args.tag, tuple(range(args.seed_count)), frozen[dataset], reusable)]
    if not rows:
        parser.error("This study has no runs for the requested datasets")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as handle:
        csv.writer(handle, delimiter="\t", lineterminator="\n").writerows(rows)
    print(f"Wrote {len(rows)} {args.study}-v2 jobs to {args.output}")


if __name__ == "__main__":
    main()
