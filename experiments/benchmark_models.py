"""Compare training time and peak allocated memory on one GPU for E8-v2."""

import argparse
import csv
import json
import os
from pathlib import Path
import re
from statistics import median
import sys

from optimize_base import DATASET_LABELS
from run_main import MODELS, ROOT, model_options, run_training, safe_tag
from tune_dccf import dev_result, write_results


BENCHMARK_MODELS = ("LightGCN", "DCCF", "TIDCCF")


def frozen_parameters(folder, label, model):
    if model == "LightGCN":
        return {}
    prefix = "base" if model == "DCCF" else "tidccf"
    candidate = json.loads((folder / f"{prefix}_candidate_{label}.json").read_text(encoding="utf-8"))
    if not candidate["parameters"] or (model == "TIDCCF" and not candidate["both_above_tidccf_v1"]):
        raise ValueError(f"Finish the {model} validation gate for {label} before the benchmark")
    return candidate["parameters"]


def measurement(log, dataset, model, batch_size, epochs):
    trace = log.read_text(encoding="utf-8")
    gpu = re.search(r"^INFO:root:GPU: (.*)$", trace, re.MULTILINE)
    runtime = re.search(r"^INFO:root:Runtime: (.*)$", trace, re.MULTILINE)
    peak = re.search(r"Peak CUDA allocated during training and dev: ([\d.]+) MiB", trace)
    times = [float(value) for value in re.findall(r"Epoch\s+\d+\s+loss=[-+\d.eE]+\s+\[([\d.]+) s\]", trace)]
    if not (gpu and runtime and peak and len(times) == epochs):
        raise ValueError(f"Incomplete CUDA benchmark for {dataset}/{model}: {log}")
    return {"dataset": dataset, "model": model, "gpu": gpu[1], "runtime": runtime[1],
            "batch_size": batch_size, "epochs": epochs, "first_epoch_seconds": times[0],
            "median_epoch_seconds": median(times[1:]), "peak_cuda_allocated_mib": float(peak[1]),
            "log": log.relative_to(ROOT).as_posix()}


def benchmark_command(dataset, model, config, args):
    options = model_options({**config, "batch_size": args.batch_size})
    return ["main.py", "--model_name", model, "--dataset", dataset,
            "--path", "../data", "--versioned_cache", "--dev_only", "--num_workers", "0",
            "--gpu", args.gpu, "--emb_size", "64", "--epoch", str(args.epochs),
            "--eval_batch_size", "256", "--early_stop", "-1", "--random_seed", "0",
            "--main_metric", "NDCG@10", "--topk", "5,10,20", "--save_final_results", "0",
            *MODELS[model], *options]


def check_environment(rows):
    if len({(row["gpu"], row["runtime"]) for row in rows}) != 1:
        raise ValueError("The benchmark logs contain different GPU or software environments")


def verify_measurements(path, stage, parameters, args):
    expected = {(dataset, model) for dataset, configs in parameters.items() for model in configs}
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    observed = {(row["dataset"], row["model"]) for row in rows}
    if observed != expected or len(observed) != len(rows):
        raise ValueError(f"Incomplete or duplicate benchmark results: missing {sorted(expected - observed)}, "
                         f"unexpected {sorted(observed - expected)}")
    check_environment(rows)
    for row in rows:
        dataset, model = row["dataset"], row["model"]
        log = ROOT / "ReChorus/log" / stage / f"{model}-{dataset}-s0.txt"
        dev_result(log)
        actual = measurement(log, dataset, model, args.batch_size, args.epochs)
        if {key: str(value) for key, value in actual.items()} != row:
            raise ValueError(f"Benchmark measurements differ from {log}")
        command = benchmark_command(dataset, model, parameters[dataset][model], args)
        if json.loads(log.with_suffix(".args.json").read_text(encoding="utf-8")) != command:
            raise ValueError(f"Benchmark command differs from {log}")
    print(f"Verified {len(rows)} same-environment measurements in {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=DATASET_LABELS, required=True)
    parser.add_argument("--models", nargs="+", choices=BENCHMARK_MODELS, default=BENCHMARK_MODELS)
    parser.add_argument("--tag", required=True, type=safe_tag)
    parser.add_argument("--gpu", default=os.environ.get("CUDA_VISIBLE_DEVICES", "0"))
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--verify-only", action="store_true", help="Reproduce measurements from archived logs")
    args = parser.parse_args()
    if args.epochs < 2 or min(args.threads, args.batch_size) < 1 or not args.gpu.isdigit():
        parser.error("Provide one CUDA index, at least two epochs, and positive thread and batch sizes")
    models = tuple(dict.fromkeys(args.models))
    if len(models) != len(BENCHMARK_MODELS) and args.output is None:
        parser.error("Provide --output for a partial benchmark")

    folder = ROOT / "results/v2"
    parameters = {dataset: {model: frozen_parameters(folder, DATASET_LABELS[dataset], model) for model in models}
                  for dataset in args.datasets}
    stage = f"E8v2-{args.tag}"
    output = args.output or folder / f"efficiency_{args.tag}.csv"
    if args.verify_only:
        verify_measurements(output, stage, parameters, args)
        return

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    import torch

    if not torch.cuda.is_available():
        parser.error("The formal training benchmark requires CUDA")
    env = {**os.environ, "OMP_NUM_THREADS": str(args.threads), "MKL_NUM_THREADS": str(args.threads)}
    rows = []
    for dataset, configurations in parameters.items():
        for model, config in configurations.items():
            name = f"{model}-{dataset}-s0"
            command = [sys.executable, *benchmark_command(dataset, model, config, args)]
            log = run_training(stage, name, command, env, dev_only=True, require_checkpoint=True)
            rows.append(measurement(log, dataset, model, args.batch_size, args.epochs))
    check_environment(rows)
    write_results(output, rows)
    print(f"Wrote {len(rows)} same-environment benchmark rows to {output}")


if __name__ == "__main__":
    main()
