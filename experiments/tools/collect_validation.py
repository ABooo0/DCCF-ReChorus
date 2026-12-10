"""Summarize only dev results for completed, equal-budget E5 candidates."""

import argparse
import csv
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]


def collect(dataset, epochs, seed, model):
    directory = ROOT / "ReChorus/log/E5"
    pattern = f"{model}-{dataset}-s{seed}-*-epochs{epochs}.txt"
    for path in sorted(directory.glob(pattern)):
        if ".attempt" in path.name:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        if not text.strip() or " END: " not in text.rstrip().splitlines()[-1]:
            continue
        if "Test After Training:" in text or "Test Before Training:" in text:
            raise ValueError(f"Expected validation-only log: {path}")
        params = dict(re.findall(r"^ (\w+)[ \t]+\|[ \t]*([^\r\n]*)", text, re.MULTILINE))
        result = re.search(r"Dev\s+After Training: \(([^)]+)\)", text)
        metrics = dict(s.split(":") for s in result[1].split(","))
        yield {"dataset": dataset, "model": model, "seed": seed, "epoch_limit": epochs,
               "best_epoch": int(re.search(r"Best Iter\(dev\)=\s*(\d+)", text)[1]),
               **{k: params[k].strip() for k in ("temp", "ssl_reg", "n_intents")},
               "time_window": params.get("time_window", "").strip(),
               "dev_NDCG@10": metrics["NDCG@10"], "dev_HR@10": metrics["HR@10"],
               "log": path.relative_to(ROOT).as_posix()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--model", default="DCCF")
    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--intents", type=int, help="Restrict the table to one prototype count")
    parser.add_argument("--temp", type=float, help="Restrict the table to one temperature")
    parser.add_argument("--ssl", type=float, help="Restrict the table to one contrastive weight")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    candidates = (r for r in collect(args.dataset, args.epochs, args.seed, args.model)
                  if (args.intents is None or int(r["n_intents"]) == args.intents)
                  and (args.temp is None or float(r["temp"]) == args.temp)
                  and (args.ssl is None or float(r["ssl_reg"]) == args.ssl))
    rows = sorted(candidates,
                  key=lambda r: -float(r["dev_NDCG@10"]))
    if not rows:
        raise SystemExit("No completed validation runs")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as dest:
        writer = csv.DictWriter(dest, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} completed candidates. Highest validation NDCG@10:", rows[0])
