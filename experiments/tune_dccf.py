"""Validation-only, single-seed sensitivity runs with a common epoch budget."""

import argparse
from pathlib import Path
import re
import subprocess
import sys

from run_main import SRC


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("Grocery_and_Gourmet_Food", "ML_1MTOPK"), required=True)
    parser.add_argument("--model", choices=("DCCF", "TIDCCF"), default="DCCF")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--temp", type=float, nargs="+", default=[0.2, 1.0])
    parser.add_argument("--ssl", type=float, nargs="+", default=[0.1, 0.01, 0.001])
    parser.add_argument("--intents", type=int, default=128)
    parser.add_argument("--time-window", type=float, default=10)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    for temp in args.temp:
        for ssl in args.ssl:
            name = (f"{args.model}-{args.dataset}-s{args.seed}-temp{temp:g}-ssl{ssl:g}"
                    f"-K{args.intents}-L{args.time_window:g}-epochs{args.epochs}")
            base = SRC / "../log/E5"
            base.mkdir(parents=True, exist_ok=True)
            log = base / (name + ".txt")
            if log.exists():
                text = log.read_text(encoding="utf-8", errors="replace")
                if text.strip() and " END: " in text.rstrip().splitlines()[-1]:
                    print("Already completed", name, flush=True)
                    continue
                n = 1
                while log.with_suffix(f".attempt{n}.txt").exists():
                    n += 1
                log.rename(log.with_suffix(f".attempt{n}.txt"))
            cmd = [sys.executable, "main.py", "--model_name", args.model, "--dataset", args.dataset,
                   "--path", "../data", "--versioned_cache", "--dev_only",
                   "--num_workers", "0", "--batch_size", "2048", "--emb_size", "64",
                   "--temp", str(temp), "--ssl_reg", str(ssl), "--n_intents", str(args.intents),
                   "--lr", "0.001", "--l2", "0", "--early_stop", "10", "--epoch", str(args.epochs),
                   "--random_seed", str(args.seed), "--main_metric", "NDCG@10", "--topk", "5,10,20",
                   "--save_final_results", "0", "--log_file", f"../log/E5/{name}.txt",
                   "--model_path", f"../model/E5/{name}.pt"]
            if args.model == "TIDCCF":
                cmd.extend(["--time_window", str(args.time_window)])
            print("Running", name, flush=True)
            with (base / (name + ".console")).open("w", encoding="utf-8") as console:
                subprocess.run(cmd, cwd=SRC, stdout=console, stderr=subprocess.STDOUT, check=True)
            final = re.search(r"Dev\s+After Training: \(([^)]+)\)", log.read_text(encoding="utf-8"))
            print(final[1], flush=True)


if __name__ == "__main__":
    main()
