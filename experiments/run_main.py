"""Run local checks or the E1 sampled-ranking comparison through ReChorus."""

import argparse
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "ReChorus" / "src"
MODELS = {
    "POP": ["--train", "0"],
    "BPRMF": ["--l2", "1e-6", "--batch_size", "256"],
    "LightGCN": ["--l2", "1e-8", "--n_layers", "3", "--batch_size", "2048"],
    "BUIR": ["--l2", "1e-6", "--batch_size", "256"],
    "DirectAU": ["--l2", "1e-5", "--gamma", "0.3", "--batch_size", "256"],
    "DCCF": ["--l2", "0", "--temp", "0.2", "--batch_size", "2048"],
    "TIDCCF": ["--l2", "0", "--temp", "0.2", "--batch_size", "2048"],
}

ABLATIONS = {
    "no-int": ("DCCF", ["--use_int", "0"]),
    "no-gaa": ("DCCF", ["--use_gaa", "0"]),
    "no-iaa": ("DCCF", ["--use_iaa", "0"]),
    "no-cl": ("DCCF", ["--ssl_reg", "0"]),
    "matched-capacity": ("DCCF", []),
    "time-only": ("TIDCCF", ["--proto_reg", "0", "--balance_reg", "0", "--intent_routing", "dot"]),
    "intent-only": ("TIDCCF", ["--time_mode", "none"]),
}

DCCF_PARAMS = {
    "temp": float,
    "ssl_reg": float,
    "emb_reg": float,
    "cen_reg": float,
    "n_intents": int,
    "n_layers": int,
}
TIDCCF_PARAMS = {
    "time_mode": str,
    "time_ref": str,
    "time_window": float,
    "beta": float,
    "proto_reg": float,
    "balance_reg": float,
    "intent_routing": str,
    "intent_temp": float,
}


def safe_tag(value):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,47}", value):
        raise argparse.ArgumentTypeError("Use 1–48 letters, digits, underscores or hyphens")
    return value


def model_options(values):
    return [word for name, value in values.items() for word in (f"--{name}", str(value))]


def validate_params(values, parser):
    choices = {"time_mode": ("none", "base", "aug", "both"), "time_ref": ("user", "global"),
               "intent_routing": ("dot", "cosine")}
    for name, value in values.items():
        flag = "--" + name.replace("_", "-")
        if isinstance(value, (int, float)) and not math.isfinite(value):
            parser.error(f"{flag} must be finite")
        if name in ("lr", "temp", "n_intents", "n_layers", "batch_size", "time_window", "intent_temp") and value <= 0:
            parser.error(f"{flag} must be positive")
        if name.endswith("_reg") and value < 0:
            parser.error(f"{flag} must be nonnegative")
        if name == "beta" and not 0 <= value <= 1:
            parser.error(f"{flag} must be in [0, 1]")
        if name in choices and value not in choices[name]:
            parser.error(f"{flag} must be one of {', '.join(choices[name])}")


@contextmanager
def run_lock(path):
    # The OS releases this lock if a process is interrupted. The file can remain.
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as handle:
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f"Another process is running {path.stem}") from exc
        yield


def run_training(stage, name, command, env, *, dev_only=False, require_checkpoint=False):
    log = ROOT / "ReChorus/log" / stage / f"{name}.txt"
    checkpoint = ROOT / "ReChorus/model" / stage / f"{name}.pt"
    with run_lock(log.with_suffix(".lock")):
        if "v2" in stage:
            manifest = log.with_suffix(".args.json")
            serialized = json.dumps(command[1:], ensure_ascii=False, indent=2) + "\n"
            if manifest.exists() and manifest.read_text(encoding="utf-8") != serialized:
                raise ValueError(f"{stage}/{name} already has a different configuration")
            if not manifest.exists():
                scratch = manifest.with_suffix(".tmp")
                scratch.write_text(serialized, encoding="utf-8")
                scratch.replace(manifest)
        if log.exists():
            lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
            metric = "Dev  After Training:" if dev_only else "Test After Training:"
            finished = lines and " END: " in lines[-1] and any(metric in line for line in lines)
            if finished and (not require_checkpoint or checkpoint.is_file()):
                print("Already completed", stage, name, flush=True)
                return log
            attempt = 1
            while log.with_suffix(f".attempt{attempt}.txt").exists():
                attempt += 1
            log.rename(log.with_suffix(f".attempt{attempt}.txt"))
        paths = ["--log_file", f"../log/{stage}/{name}.txt", "--model_path", f"../model/{stage}/{name}.pt"]
        print("Running", stage, name, flush=True)
        with log.with_suffix(".console").open("w", encoding="utf-8") as console:
            subprocess.run(command + paths, cwd=SRC, env=env, stdout=console,
                           stderr=subprocess.STDOUT, check=True)
    return log


def planned_runs(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", required=True,
                        choices=["Grocery_and_Gourmet_Food", "ML_1MTOPK",
                                 "Grocery_noise10", "Grocery_noise20", "Grocery_noise30"])
    parser.add_argument("--models", nargs="+", choices=MODELS, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--smoke", action="store_true", help="One epoch without prediction export")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--gpu", help="CUDA_VISIBLE_DEVICES override")
    parser.add_argument("--tag", type=safe_tag, help="Use a separate v2 run directory")
    parser.add_argument("--epochs", type=int, help="Override the model's maximum epochs")
    parser.add_argument("--dev-selection", choices=("sampled", "full"), default="sampled",
                        help="Use full-catalogue validation to select checkpoints for E2-v2")
    parser.add_argument("--ablation", choices=ABLATIONS)
    for name, kind in {"lr": float, "batch_size": int, **DCCF_PARAMS, **TIDCCF_PARAMS}.items():
        parser.add_argument("--" + name.replace("_", "-"), type=kind)
    args = parser.parse_args(argv)
    values = {
        name: getattr(args, name) for name in ("lr", "batch_size", *DCCF_PARAMS, *TIDCCF_PARAMS)
        if getattr(args, name) is not None
    }
    validate_params(values, parser)
    if args.threads < 1 or (args.epochs is not None and args.epochs < 1):
        parser.error("--threads and --epochs must be positive")
    if (set(values) - {"temp", "ssl_reg"} or args.epochs is not None) and not args.tag:
        parser.error("Use --tag for v2 overrides")
    if set(values) & DCCF_PARAMS.keys() and set(args.models) - {"DCCF", "TIDCCF"}:
        parser.error("DCCF parameters require --models DCCF or TIDCCF")
    if set(values) & TIDCCF_PARAMS.keys() and set(args.models) != {"TIDCCF"}:
        parser.error("Time and intent-routing parameters require --models TIDCCF")
    if args.dev_selection == "full" and (not args.tag or args.ablation or
                                         set(args.models) - {"DCCF", "TIDCCF"} or
                                         any(ds.startswith("Grocery_noise") for ds in args.datasets)):
        parser.error("Full-catalogue checkpoint selection requires a tagged clean-dataset DCCF/TIDCCF run")
    study = "E2" if args.dev_selection == "full" else "E1"
    overrides = []
    if args.ablation:
        applicable_model, overrides = ABLATIONS[args.ablation]
        if args.models != [applicable_model]:
            parser.error(f"--ablation {args.ablation} requires --models {applicable_model}")
        study = "E3" if applicable_model == "DCCF" and args.ablation != "matched-capacity" else "E4"
        if any(ds.startswith("Grocery_noise") for ds in args.datasets):
            parser.error("Run ablations on the clean datasets")
    label = ""
    if args.temp is not None or args.ssl_reg is not None:
        temp = values.setdefault("temp", 0.2)
        ssl = values.setdefault("ssl_reg", 0.1)
        label = f"-temp{temp:g}-ssl{ssl:g}"
    env = {**os.environ, "OMP_NUM_THREADS": str(args.threads), "MKL_NUM_THREADS": str(args.threads)}
    for dataset in args.datasets:
        stage = "E7" if dataset.startswith("Grocery_noise") else study
        if args.tag:
            stage += "v2"
        if args.ablation:
            stage += "-" + args.ablation
        if args.smoke:
            stage = "smoke" if stage == "E1" else f"smoke-{stage}"
        stage += f"-{args.tag}" if args.tag else label
        for model in args.models:
            for seed in (args.seeds[:1] if model == "POP" else args.seeds):
                name = f"{model}-{dataset}-s{seed}"
                epochs = args.epochs or (500 if model == "DirectAU" else 200)
                command = [sys.executable, "main.py", "--model_name", model, "--path", "../data", "--versioned_cache",
                           "--dataset", dataset, "--random_seed", str(seed), "--num_workers", "0",
                           "--topk", "5,10,20", "--metric", "HR,NDCG", "--main_metric", "NDCG@10",
                           "--early_stop", "10", "--epoch", str(1 if args.smoke else epochs),
                           "--save_final_results", str(int(not args.smoke))]
                if model != "POP":
                    command += ["--emb_size", "64", "--lr", "0.001"]
                if model == "TIDCCF" and not args.tag:
                    command += ["--intent_routing", "dot"]
                if args.gpu is not None:
                    command += ["--gpu", args.gpu]
                dev_only = bool(args.tag and args.smoke)
                if dev_only:
                    command.append("--dev_only")
                elif args.tag:
                    command.append("--test_final_only")
                if args.dev_selection == "full":
                    command.extend(("--dev_selection", "full"))
                command += MODELS[model] + model_options(values) + overrides
                yield stage, name, command, env, dev_only, bool(args.tag) and model != "POP"


def main():
    for stage, name, command, env, dev_only, require_checkpoint in planned_runs():
        run_training(stage, name, command, env, dev_only=dev_only, require_checkpoint=require_checkpoint)


if __name__ == "__main__":
    main()
