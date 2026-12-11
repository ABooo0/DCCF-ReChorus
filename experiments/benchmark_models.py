"""Compare training time and peak allocated memory on one GPU for E8-v2."""

import argparse
import json
import os
from pathlib import Path
import re
from statistics import median
import sys

from optimize_base import DATASET_LABELS
from run_main import MODELS, ROOT, model_options, run_training, safe_tag
from tune_dccf import write_results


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
    args = parser.parse_args()
    if args.epochs < 2 or min(args.threads, args.batch_size) < 1 or not args.gpu.isdigit():
        parser.error("Provide one CUDA index, at least two epochs, and positive thread and batch sizes")
    models = tuple(dict.fromkeys(args.models))
    if len(models) != len(BENCHMARK_MODELS) and args.output is None:
        parser.error("Provide --output for a partial benchmark")

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    import torch

    if not torch.cuda.is_available():
        parser.error("The formal training benchmark requires CUDA")
    env = {**os.environ, "OMP_NUM_THREADS": str(args.threads), "MKL_NUM_THREADS": str(args.threads)}
    folder = ROOT / "results/v2"
    parameters = {dataset: {model: frozen_parameters(folder, DATASET_LABELS[dataset], model) for model in models}
                  for dataset in args.datasets}
    stage = f"E8v2-{args.tag}"
    rows = []
    for dataset, configurations in parameters.items():
        for model, config in configurations.items():
            name = f"{model}-{dataset}-s0"
            options = model_options({**config, "batch_size": args.batch_size})
            command = [sys.executable, "main.py", "--model_name", model, "--dataset", dataset,
                       "--path", "../data", "--versioned_cache", "--dev_only", "--num_workers", "0",
                       "--gpu", args.gpu, "--emb_size", "64", "--epoch", str(args.epochs),
                       "--eval_batch_size", "256", "--early_stop", "-1", "--random_seed", "0",
                       "--main_metric", "NDCG@10", "--topk", "5,10,20", "--save_final_results", "0",
                       *MODELS[model], *options]
            log = run_training(stage, name, command, env, dev_only=True, require_checkpoint=True)
            rows.append(measurement(log, dataset, model, args.batch_size, args.epochs))
    if len({(row["gpu"], row["runtime"]) for row in rows}) != 1:
        raise ValueError("The benchmark logs contain different GPU or software environments")
    output = args.output or folder / f"efficiency_{args.tag}.csv"
    write_results(output, rows)
    print(f"Wrote {len(rows)} same-environment benchmark rows to {output}")


if __name__ == "__main__":
    main()
