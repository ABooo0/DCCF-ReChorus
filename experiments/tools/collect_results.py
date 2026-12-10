"""Collect completed sampled-ranking runs from ReChorus's native logs."""

import argparse
import csv
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]
METRICS = [f"{metric}@{k}" for k in (5, 10, 20) for metric in ("HR", "NDCG")]
V2_FORMAL_STAGE = re.compile(r"E[1-478]v2(?:-[A-Za-z0-9_-]+)?$")


def read_result(path):
    text = path.read_text(encoding="utf-8", errors="replace")
    if not text.strip() or " END: " not in text.rstrip().splitlines()[-1] or ".attempt" in path.name:
        return []
    model, dataset, seed = path.stem.rsplit("-", 2)
    if dataset == "Grocery":
        dataset = "Grocery_and_Gourmet_Food"
    best = re.search(r"Best Iter\(dev\)=\s*(\d+)", text)
    times = re.findall(r"Epoch\s+(\d+)\s+loss=[-+\d.eE]+\s+\[([\d.]+) s\]", text)
    device = re.search(r"Device: (\w+)", text)
    peak = re.search(r"Peak CUDA allocated during training and dev: ([\d.]+) MiB", text)
    params = dict(re.findall(r"^ (\w+)[ \t]+\|[ \t]*([^\r\n]*)", text, re.MULTILINE))
    rows = []
    for split, values in re.findall(r"(Dev|Test)\s+After Training: \(([^)]+)\)", text):
        scores = dict(s.split(":") for s in values.split(","))
        rows.append({"stage": path.parent.name, "model": model, "dataset": dataset,
                     "seed": int(seed[1:]), "split": split.lower(),
                     "device": device[1] if device else "", "epochs": len(times),
                     "peak_cuda_allocated_mib": peak[1] if peak else "",
                     **{k: params.get(k, "").strip() for k in
                        ("batch_size", "lr", "l2", "emb_size", "temp", "ssl_reg", "n_intents")},
                     "best_epoch": int(best[1]) if best else "",
                     "mean_train_seconds": f"{sum(float(t) for _, t in times)/len(times):.2f}" if times else "",
                     **{k: scores[k] for k in METRICS}, "log": path.relative_to(ROOT).as_posix()})
    if len(rows) != 2:
        raise ValueError(f"Expected final dev and test metrics in {path}")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", choices=("v1", "v2"), default="v1")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or ROOT / ("results/v2/local_runs.csv" if args.version == "v2" else "results/local_runs.csv")
    rows = []
    for stage in sorted((ROOT / "ReChorus/log").iterdir()):
        if args.version == "v2":
            include = V2_FORMAL_STAGE.fullmatch(stage.name)
        else:
            include = not re.match(r"(?:smoke-)?E[1-9]v2(?:-|$)", stage.name) and (
                stage.name in ("local", "smoke", "E1", "E7") or
                stage.name.startswith(("smoke-", "E1-", "E3-", "E4-", "E7-")))
        if include:
            for path in sorted(stage.glob("*.txt")):
                rows.extend(read_result(path))
    if not rows:
        raise SystemExit("No completed runs")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as dest:
        writer = csv.DictWriter(dest, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {len(rows)//2} completed runs to {output}")


if __name__ == "__main__":
    main()
