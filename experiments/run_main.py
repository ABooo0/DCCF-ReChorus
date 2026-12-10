"""Run local checks or the E1 sampled-ranking comparison through ReChorus."""

import argparse
import os
from pathlib import Path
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
    "time-only": ("TIDCCF", ["--proto_reg", "0", "--balance_reg", "0"]),
    "intent-only": ("TIDCCF", ["--time_mode", "none"]),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", required=True,
                        choices=["Grocery_and_Gourmet_Food", "ML_1MTOPK",
                                 "Grocery_noise10", "Grocery_noise20", "Grocery_noise30"])
    parser.add_argument("--models", nargs="+", choices=MODELS, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--smoke", action="store_true", help="One epoch without prediction export")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--ablation", choices=ABLATIONS)
    parser.add_argument("--temp", type=float, help="DCCF temperature selected on validation")
    parser.add_argument("--ssl-reg", type=float, help="DCCF contrastive loss weight selected on validation")
    args = parser.parse_args()
    study = "E1"
    overrides = []
    if args.ablation:
        applicable_model, overrides = ABLATIONS[args.ablation]
        if args.models != [applicable_model]:
            parser.error(f"--ablation {args.ablation} requires --models {applicable_model}")
        study = "E3" if applicable_model == "DCCF" else "E4"
        study += "-" + args.ablation
        if any(ds.startswith("Grocery_noise") for ds in args.datasets):
            parser.error("Run ablations on the clean datasets")
    chosen = []
    label = ""
    if args.temp is not None or args.ssl_reg is not None:
        if set(args.models) - {"DCCF", "TIDCCF"}:
            parser.error("Temperature and SSL weight apply only to DCCF and TIDCCF")
        temp = args.temp if args.temp is not None else 0.2
        ssl = args.ssl_reg if args.ssl_reg is not None else 0.1
        if temp <= 0 or ssl < 0:
            parser.error("Temperature must be positive and SSL weight nonnegative")
        chosen = ["--temp", str(temp), "--ssl_reg", str(ssl)]
        label = f"-temp{temp:g}-ssl{ssl:g}"
    env = {**os.environ, "OMP_NUM_THREADS": str(args.threads), "MKL_NUM_THREADS": str(args.threads)}
    for dataset in args.datasets:
        stage = "E7" if dataset.startswith("Grocery_noise") else study
        if args.smoke:
            stage = "smoke" if stage == "E1" else f"smoke-{stage}"
        stage += label
        for model in args.models:
            for seed in (args.seeds[:1] if model == "POP" else args.seeds):
                name = f"{model}-{dataset}-s{seed}"
                log = SRC / "../log" / stage / (name + ".txt")
                log.parent.mkdir(parents=True, exist_ok=True)
                if log.exists():
                    lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
                    if lines and " END: " in lines[-1] and any("Test After Training:" in s for s in lines):
                        print("Already completed", name, flush=True)
                        continue
                    # Preserve the preceding attempt when retrying an interrupted run.
                    n = 1
                    while log.with_suffix(f".attempt{n}.txt").exists():
                        n += 1
                    log.rename(log.with_suffix(f".attempt{n}.txt"))
                epochs = 500 if model == "DirectAU" else 200
                command = [sys.executable, "main.py", "--model_name", model, "--path", "../data", "--versioned_cache",
                           "--dataset", dataset, "--random_seed", str(seed), "--num_workers", "0",
                           "--topk", "5,10,20", "--metric", "HR,NDCG", "--main_metric", "NDCG@10",
                           "--early_stop", "10", "--epoch", str(1 if args.smoke else epochs),
                           "--save_final_results", str(int(not args.smoke)),
                           "--log_file", f"../log/{stage}/{name}.txt", "--model_path", f"../model/{stage}/{name}.pt"]
                if model != "POP":
                    command += ["--emb_size", "64", "--lr", "0.001"]
                print("Running", stage, name, flush=True)
                with log.with_suffix(".console").open("w", encoding="utf-8") as console:
                    subprocess.run(command + MODELS[model] + chosen + overrides, cwd=SRC, env=env,
                                   stdout=console, stderr=subprocess.STDOUT, check=True)


if __name__ == "__main__":
    main()
