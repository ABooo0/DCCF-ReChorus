"""Train validation-only ReChorus grids and compare the two dev protocols."""

import argparse
import csv
from hashlib import sha256
from itertools import product
import json
import os
from pathlib import Path
import re
import sys
from tempfile import NamedTemporaryFile

from run_main import DCCF_PARAMS, ROOT, TIDCCF_PARAMS, model_options, run_lock, run_training, safe_tag, validate_params


DATASETS = ("Grocery_and_Gourmet_Food", "ML_1MTOPK")
DEFAULT_GRID = {
    "lr": [0.001],
    "batch_size": [2048],
    "temp": [0.2, 1.0],
    "ssl_reg": [0.1, 0.01, 0.001],
    "emb_reg": [2.5e-5],
    "cen_reg": [5e-3],
    "n_intents": [128],
    "n_layers": [2],
}
DEFAULT_TIDCCF = {
    "time_mode": ["both"],
    "time_ref": ["user"],
    "time_window": [10.0],
    "beta": [0.2],
    "proto_reg": [0.01],
    "balance_reg": [0.01],
    "intent_routing": ["cosine"],
    "intent_temp": [0.2],
}
METRIC = "NDCG@10"


def signature(values):
    return sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()[:16]


def stage_name(value):
    value = safe_tag(value)
    if value != "E5v2" and not value.startswith("E5v2-"):
        raise argparse.ArgumentTypeError("Validation stage must use the E5v2 prefix")
    return value


def write_results(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8", newline="", delete=False) as handle:
        scratch = Path(handle.name)
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    try:
        scratch.replace(path)
    finally:
        scratch.unlink(missing_ok=True)


def dev_result(log):
    text = log.read_text(encoding="utf-8")
    splits = re.findall(r"^.*Data splits: ([^\r\n]+)$", text, re.MULTILINE)
    lines = text.rstrip().splitlines()
    if (splits != ["train,dev"] or re.search(r"Test\s+(Before|After) Training:", text) or
            not lines or " END: " not in lines[-1]):
        raise ValueError(f"{log} does not have a validation-only trace")
    final = re.search(r"Dev\s+After Training: \(([^)]+)\)", text)
    best = re.search(r"Best Iter\(dev\)=\s*(\d+)", text)
    if final is None or best is None:
        raise ValueError(f"Missing dev metrics or best epoch in {log}")
    metrics = dict(field.split(":") for field in final[1].split(","))
    return int(best[1]), metrics


def add_grid_args(parser):
    aliases = {"ssl_reg": "--ssl", "n_intents": "--intents"}
    for name, kind in {"lr": float, "batch_size": int, **DCCF_PARAMS, **TIDCCF_PARAMS}.items():
        flags = ["--" + name.replace("_", "-")]
        if name in aliases:
            flags.append(aliases[name])
        parser.add_argument(*flags, type=kind, nargs="+")
    return parser


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--model", choices=("DCCF", "TIDCCF"), default="DCCF")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--gpu", help="CUDA_VISIBLE_DEVICES override")
    parser.add_argument("--eval-full-dev", action="store_true")
    parser.add_argument("--stage-dir", type=stage_name, default="E5v2")
    parser.add_argument("--diagnostics", action="store_true")
    parser.add_argument("--output", type=Path)
    add_grid_args(parser)
    args = parser.parse_args()
    if args.epochs < 1 or args.threads < 1:
        parser.error("--epochs and --threads must be positive")
    if args.model != "TIDCCF" and any(getattr(args, name) is not None for name in TIDCCF_PARAMS):
        parser.error("Time and intent-routing parameters require TIDCCF")
    defaults = (DEFAULT_GRID | DEFAULT_TIDCCF) if args.model == "TIDCCF" else DEFAULT_GRID
    grid = {name: list(dict.fromkeys(getattr(args, name) or values)) for name, values in defaults.items()}
    configs = [dict(zip(grid, values)) for values in product(*grid.values())]
    for config in configs:
        validate_params(config, parser)

    metadata = {"dataset": args.dataset, "model": args.model, "seed": args.seed,
                "epoch_limit": args.epochs, "diagnostics": args.diagnostics}
    grid_id = signature({**metadata, "grid": grid, "full_dev": args.eval_full_dev})
    output = args.output or ROOT / "results/v2" / f"val_{args.dataset}_{args.stage_dir}_{grid_id}.csv"
    if output.resolve().is_relative_to(ROOT / "results") and not output.resolve().is_relative_to(ROOT / "results/v2"):
        parser.error("Validation tables inside results must go under results/v2")
    env = {**os.environ, "OMP_NUM_THREADS": str(args.threads), "MKL_NUM_THREADS": str(args.threads)}
    command = [
        sys.executable, "main.py", "--model_name", args.model, "--dataset", args.dataset,
        "--path", "../data", "--versioned_cache", "--dev_only", "--num_workers", "0",
        "--emb_size", "64", "--l2", "0", "--early_stop", "10", "--epoch", str(args.epochs),
        "--random_seed", str(args.seed), "--main_metric", METRIC, "--topk", "5,10,20",
        "--save_final_results", "0",
    ]
    if args.diagnostics:
        command.append("--diagnostics")
    if args.gpu is not None:
        command += ["--gpu", args.gpu]

    results = []
    with run_lock(output.with_suffix(".lock")):
        for config in configs:
            run = signature({**metadata, **config})
            name = f"{args.model}-{args.dataset}-s{args.seed}-{run}"
            log = run_training(args.stage_dir, name, command + model_options(config), env,
                               dev_only=True, require_checkpoint=True)
            best, sampled = dev_result(log)
            full = {}
            if args.eval_full_dev:
                import torch
                from tools.full_rank import evaluate
                torch.set_num_threads(args.threads)
                full, = evaluate(log, torch.device("cpu"), dev_only=True)
                assert full["split"] == "dev"
            row = {
                **metadata, **config, "best_epoch": best, f"dev_sampled_{METRIC}": sampled[METRIC],
                f"dev_full_{METRIC}": full.get(METRIC, ""),
                "log": log.relative_to(ROOT).as_posix(),
            }
            results.append(row)
            write_results(output, results)
            print(f"Dev {name} epoch={best} sampled={sampled[METRIC]} full={full.get(METRIC, '-')}", flush=True)
    print(f"Saved {len(results)} validation runs to {output}", flush=True)


if __name__ == "__main__":
    main()
